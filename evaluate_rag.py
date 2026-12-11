from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import statistics
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from analytics import chunk_document, mask_pii, read_document, search_documents
from business_agent import _contains_injection, format_cited_answer

ROOT = Path(__file__).resolve().parent
SUPPORTED_SUFFIXES = {".csv", ".docx", ".json", ".md", ".pdf", ".txt", ".xlsx"}


def _redact_for_provider(text: str) -> str:
    text = mask_pii(text)
    text = re.sub(r"\b\d{3}-\d{2}-\d{4}\b", "[SENSITIVE_NUMBER]", text)
    text = re.sub(r"\b\d{13,19}\b", "[SENSITIVE_NUMBER]", text)
    return text


def _load_documents(directory: Path) -> list[dict[str, str]]:
    if not directory.is_dir():
        raise ValueError(f"Document directory does not exist: {directory}")
    chunks: list[dict[str, str]] = []
    for path in sorted(
        file for file in directory.rglob("*")
        if file.is_file() and file.suffix.lower() in SUPPORTED_SUFFIXES
    ):
        relative_name = path.relative_to(directory).as_posix()
        text = read_document(relative_name, path.read_bytes())
        chunks.extend(chunk_document(relative_name, text))
    if not chunks:
        raise ValueError(f"No supported, readable documents found in {directory}.")
    return chunks


def _load_golden_set(path: Path) -> list[dict[str, str]]:
    try:
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                required = {"question", "ground_truth"}
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise ValueError(
                        "CSV golden set must contain question and ground_truth columns."
                    )
                samples = list(reader)
        else:
            samples = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        raise ValueError(f"Could not read golden question data: {exc}") from exc
    if not isinstance(samples, list) or not 20 <= len(samples) <= 30:
        raise ValueError("The reviewed golden set must contain 20 to 30 questions.")
    normalized: list[dict[str, str]] = []
    for index, sample in enumerate(samples, start=1):
        if not isinstance(sample, dict):
            raise ValueError(f"Golden question {index} must be a JSON object.")
        question = sample.get("question")
        ground_truth = sample.get("ground_truth", sample.get("reference_answer"))
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Golden question {index} needs a non-empty question.")
        if not isinstance(ground_truth, str) or not ground_truth.strip():
            raise ValueError(f"Golden question {index} needs a reviewed ground_truth.")
        if _contains_injection(question) or _contains_injection(ground_truth):
            raise ValueError(f"Golden question {index} contains blocked prompt-injection text.")
        normalized.append(
            {"question": question.strip(), "ground_truth": ground_truth.strip()}
        )
    return normalized


async def _evaluate(
    samples: list[dict[str, str]],
    chunks: list[dict[str, str]],
    model: str,
    api_key: str,
    base_url: str | None,
    limit: int,
) -> dict[str, Any]:
    try:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS is optional. Install it with: "
            "python -m pip install -r requirements-ragas.txt"
        ) from exc

    client_options: dict[str, str] = {"api_key": api_key}
    if base_url:
        client_options["base_url"] = base_url.rstrip("/")
    client = AsyncOpenAI(**client_options)
    scorer = Faithfulness(llm=llm_factory(model, client=client))
    results: list[dict[str, Any]] = []
    try:
        for sample in samples:
            matches = search_documents(chunks, sample["question"], limit)
            matches = [
                match
                for match in matches
                if not _contains_injection(str(match.get("text", "")))
            ]
            contexts = [
                _redact_for_provider(str(match["text"]))
                for match in matches
            ]
            response = _redact_for_provider(format_cited_answer(matches))
            if not contexts:
                results.append(
                    {
                        "question": _redact_for_provider(sample["question"]),
                        "ground_truth": _redact_for_provider(sample["ground_truth"]),
                        "response": response,
                        "citations": [],
                        "faithfulness": None,
                        "retrieval_hit": False,
                    }
                )
                continue
            score = await scorer.ascore(
                user_input=_redact_for_provider(sample["question"]),
                response=response,
                retrieved_contexts=contexts,
            )
            results.append(
                {
                    "question": _redact_for_provider(sample["question"]),
                    "ground_truth": _redact_for_provider(sample["ground_truth"]),
                    "response": response,
                    "citations": [
                        _redact_for_provider(str(match["citation"]))
                        for match in matches
                    ],
                    "faithfulness": float(score.value),
                    "retrieval_hit": True,
                }
            )
    finally:
        await client.close()

    scored = [item["faithfulness"] for item in results if item["faithfulness"] is not None]
    average = statistics.mean(scored) if scored else None
    misses = sum(not item["retrieval_hit"] for item in results)
    return {
        "metric": "RAGAS Faithfulness",
        "questions": len(results),
        "scored_questions": len(scored),
        "retrieval_misses": misses,
        "average_faithfulness": average,
        "target": 0.85,
        "acceptance_passed": average is not None and average > 0.85 and misses == 0,
        "model": model,
        "results": results,
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Evaluate local document retrieval with RAGAS faithfulness."
    )
    parser.add_argument(
        "--documents-dir",
        type=Path,
        default=ROOT / "data" / "documents" / "policies",
        help="Approved document corpus directory.",
    )
    parser.add_argument(
        "--golden-set",
        type=Path,
        default=ROOT / "evaluation" / "rag_golden.csv",
        help="Reviewed CSV (question,ground_truth) or JSON golden set.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "rag_evaluation.json",
    )
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.limit <= 10:
        parser.error("--limit must be between 1 and 10.")
    if os.getenv("RAGAS_ALLOW_PROVIDER_DATA", "").lower() != "true":
        raise SystemExit(
            "Set RAGAS_ALLOW_PROVIDER_DATA=true only after approving the corpus "
            "for transfer to the configured evaluation LLM."
        )
    model = os.getenv("RAGAS_LLM_MODEL") or os.getenv("LLM_MODEL", "")
    api_key = os.getenv("RAGAS_LLM_API_KEY") or os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("RAGAS_LLM_BASE_URL") or os.getenv("LLM_BASE_URL")
    if not model or not api_key:
        raise SystemExit(
            "Configure RAGAS_LLM_MODEL and RAGAS_LLM_API_KEY (or their LLM_* equivalents)."
        )

    samples = _load_golden_set(args.golden_set)
    chunks = _load_documents(args.documents_dir.resolve())
    report = asyncio.run(
        _evaluate(samples, chunks, model, api_key, base_url, args.limit)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    print(f"Detailed report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
