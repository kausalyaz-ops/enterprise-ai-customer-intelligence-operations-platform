import numpy as np
import pytest

qdrant_client = pytest.importorskip("qdrant_client")


def test_qdrant_indexes_chunks_and_returns_citations(monkeypatch):
    import qdrant_store

    client = qdrant_client.QdrantClient(":memory:")

    class FakeEncoder:
        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            single_text = isinstance(texts, str)
            items = [texts] if single_text else texts
            vectors = [
                [1.0, 0.0] if "password" in text.casefold() else [0.0, 1.0]
                for text in items
            ]
            return np.asarray(vectors[0] if single_text else vectors)

    monkeypatch.setenv("QDRANT_URL", "localhost")
    monkeypatch.setenv("QDRANT_PORT", "6333")
    monkeypatch.setenv("COLLECTION_NAME", "test_policy_chunks")
    monkeypatch.setenv("QDRANT_EMBEDDING_MODEL", "fake-test-encoder")
    monkeypatch.setattr(qdrant_store, "_get_client", lambda url, api_key: client)
    monkeypatch.setattr(qdrant_store, "_get_encoder", lambda model_name: FakeEncoder())

    try:
        chunks = [
            {
                "source": "guide.md",
                "chunk_id": "1",
                "text": "Reset your password in security settings.",
            },
            {
                "source": "payroll.md",
                "chunk_id": "1",
                "text": "Salary is paid monthly.",
            },
        ]
        results = qdrant_store.search_qdrant_documents(chunks, "password reset", 2)

        assert results[0]["citation"] == "guide.md (chunk 1)"
        assert results[0]["score"] > results[1]["score"]

        updated = [chunks[1]]
        qdrant_store.search_qdrant_documents(updated, "salary", 2)
        assert client.count("test_policy_chunks").count == 1
    finally:
        client.close()
