from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from typing import Any
from urllib.parse import urlsplit, urlunsplit

_clients: dict[tuple[str, str | None], Any] = {}
_encoders: dict[str, Any] = {}
_indexed_signatures: dict[tuple[int, str, str], str] = {}
_NAMESPACE = "business-operations-rag"
_BATCH_SIZE = 64
_lock = threading.RLock()


def _settings() -> tuple[str, str | None, str, str]:
    raw_url = os.getenv("QDRANT_URL", "localhost").strip()
    if not raw_url:
        raise RuntimeError("QDRANT_URL must be set when RAG_VECTOR_STORE=qdrant.")
    if "://" not in raw_url:
        raw_url = f"http://{raw_url}"
    parsed = urlsplit(raw_url)
    if parsed.port is None:
        parsed = parsed._replace(
            netloc=f"{parsed.netloc}:{os.getenv('QDRANT_PORT', '6333')}"
        )
    url = urlunsplit(parsed)
    api_key = os.getenv("QDRANT_API_KEY") or None
    collection = os.getenv("COLLECTION_NAME", "company_policies").strip()
    if not collection:
        raise RuntimeError("COLLECTION_NAME must not be empty.")
    model_name = os.getenv(
        "QDRANT_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    ).strip()
    if not model_name:
        raise RuntimeError("QDRANT_EMBEDDING_MODEL must not be empty.")
    return url, api_key, collection, model_name


def _get_client(url: str, api_key: str | None) -> Any:
    key = (url, api_key)
    with _lock:
        if key not in _clients:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise RuntimeError(
                    "Qdrant dependencies are optional. Install them with "
                    "'python -m pip install -r requirements-qdrant.txt'."
                ) from exc
            _clients[key] = QdrantClient(url=url, api_key=api_key, prefer_grpc=False)
        return _clients[key]


def _get_encoder(model_name: str) -> Any:
    with _lock:
        if model_name not in _encoders:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "Qdrant embedding dependencies are optional. Install them with "
                    "'python -m pip install -r requirements-qdrant.txt'."
                ) from exc
            _encoders[model_name] = SentenceTransformer(model_name)
        return _encoders[model_name]


def _corpus_signature(chunks: list[dict[str, str]]) -> str:
    content = json.dumps(
        [
            [chunk.get("source", ""), chunk.get("chunk_id", ""), chunk.get("text", "")]
            for chunk in chunks
        ],
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _ensure_collection(client: Any, collection: str, vector_size: int) -> None:
    from qdrant_client.models import Distance, VectorParams

    if not client.collection_exists(collection_name=collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        return

    existing = client.get_collection(collection_name=collection)
    vectors = existing.config.params.vectors
    if isinstance(vectors, dict):
        raise RuntimeError(
            f"Qdrant collection {collection!r} uses named vectors; "
            "the configured RAG backend requires one unnamed vector."
        )
    if getattr(vectors, "size", None) != vector_size:
        raise RuntimeError(
            f"Qdrant collection {collection!r} has an incompatible vector size. "
            f"Expected {vector_size}; recreate it or choose another collection."
        )


def _sync_collection_locked(
    client: Any,
    encoder: Any,
    collection: str,
    model_name: str,
    chunks: list[dict[str, str]],
) -> str:
    from qdrant_client.models import (
        FieldCondition,
        Filter,
        FilterSelector,
        MatchValue,
        PointStruct,
    )

    signature = _corpus_signature(chunks)
    cache_key = (id(client), collection, model_name)
    if _indexed_signatures.get(cache_key) == signature:
        return signature

    vector_size = int(encoder.get_sentence_embedding_dimension())
    _ensure_collection(client, collection, vector_size)
    texts = [str(chunk.get("text", "")) for chunk in chunks]
    vectors = encoder.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    points = [
        PointStruct(
            id=str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{_NAMESPACE}:{chunk.get('source', '')}:{chunk.get('chunk_id', index)}",
                )
            ),
            vector=vector.tolist(),
            payload={
                "source": chunk.get("source", ""),
                "chunk_id": str(chunk.get("chunk_id", index + 1)),
                "text": texts[index],
                "_rag_namespace": _NAMESPACE,
                "_rag_signature": signature,
            },
        )
        for index, (chunk, vector) in enumerate(zip(chunks, vectors))
    ]

    for start in range(0, len(points), _BATCH_SIZE):
        client.upsert(
            collection_name=collection,
            points=points[start : start + _BATCH_SIZE],
            wait=True,
        )

    client.delete(
        collection_name=collection,
        points_selector=FilterSelector(
            filter=Filter(
                must=[
                    FieldCondition(
                        key="_rag_namespace",
                        match=MatchValue(value=_NAMESPACE),
                    )
                ],
                must_not=[
                    FieldCondition(
                        key="_rag_signature",
                        match=MatchValue(value=signature),
                    )
                ],
            )
        ),
        wait=True,
    )
    _indexed_signatures[cache_key] = signature
    return signature


def _sync_collection(
    client: Any,
    encoder: Any,
    collection: str,
    model_name: str,
    chunks: list[dict[str, str]],
) -> str:
    with _lock:
        return _sync_collection_locked(
            client,
            encoder,
            collection,
            model_name,
            chunks,
        )


def search_qdrant_documents(
    chunks: list[dict[str, str]], query: str, limit: int = 5
) -> list[dict[str, Any]]:
    if not chunks or not query.strip() or limit < 1:
        return []

    from qdrant_client.models import FieldCondition, Filter, MatchValue

    from analytics import _search_documents_local

    url, api_key, collection, model_name = _settings()
    client = _get_client(url, api_key)
    encoder = _get_encoder(model_name)
    signature = _sync_collection(client, encoder, collection, model_name, chunks)
    query_vector = encoder.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    response = client.query_points(
        collection_name=collection,
        query=query_vector,
        query_filter=Filter(
            must=[
                FieldCondition(
                    key="_rag_namespace",
                    match=MatchValue(value=_NAMESPACE),
                ),
                FieldCondition(
                    key="_rag_signature",
                    match=MatchValue(value=signature),
                ),
            ]
        ),
        limit=min(max(limit * 4, limit), len(chunks)),
        with_payload=True,
    )

    lexical_matches = _search_documents_local(chunks, query, len(chunks))
    lexical_scores = {
        (match["citation"], match["text"]): float(match["score"])
        for match in lexical_matches
    }
    results: list[dict[str, Any]] = []
    for point in response.points:
        payload = point.payload or {}
        source = str(payload.get("source", ""))
        chunk_id = str(payload.get("chunk_id", ""))
        text = str(payload.get("text", ""))
        citation = f"{source} (chunk {chunk_id})"
        vector_score = max(0.0, min(1.0, float(point.score)))
        lexical_score = lexical_scores.get((citation, text), 0.0)
        results.append(
            {
                "citation": citation,
                "text": text,
                "score": 0.75 * vector_score + 0.25 * lexical_score,
            }
        )
    results.sort(key=lambda result: result["score"], reverse=True)
    return results[:limit]
