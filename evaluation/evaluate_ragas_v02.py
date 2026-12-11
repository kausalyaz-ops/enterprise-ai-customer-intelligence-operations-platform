from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analytics import search_documents
from business_agent import _contains_injection, format_cited_answer
from evaluate_rag import (
    _load_documents,
    _load_golden_set,
    _redact_for_provider,
)

EVALUATION_RESULTS_FILE = PROJECT_ROOT / "evaluation" / "evaluation_results.csv"
RAGAS_REPORT_FILE = PROJECT_ROOT / "evaluation" / "ragas_report.md"
RAGAS_DETAIL_FILE = PROJECT_ROOT / "evaluation" / "ragas_detailed_scores.csv"
DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents" / "policies"
DEFAULT_GOLDEN_SET = PROJECT_ROOT / "evaluation" / "rag_golden.csv"
RESULT_COLUMNS = ["question", "answer", "contexts", "ground_truth"]
METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
]


def prepare_evaluation_results(
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR,
    golden_set: Path = DEFAULT_GOLDEN_SET,
    output_file: Path = EVALUATION_RESULTS_FILE,
    limit: int = 5,
) -> pd.DataFrame:
    chunks = _load_documents(documents_dir)
    samples = _load_golden_set(golden_set)
    rows: list[dict[str, str]] = []
    for sample in samples:
        matches = search_documents(chunks, sample["question"], limit)
        safe_matches = [
            match
            for match in matches
            if not _contains_injection(str(match.get("text", "")))
        ]
        contexts = [
            _redact_for_provider(str(match["text"]))
            for match in safe_matches
        ]
        rows.append(
            {
                "question": _redact_for_provider(sample["question"]),
                "answer": _redact_for_provider(format_cited_answer(safe_matches)),
                "contexts": json.dumps(contexts, ensure_ascii=True),
                "ground_truth": _redact_for_provider(sample["ground_truth"]),
            }
        )

    frame = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_file, index=False, encoding="utf-8")
    return frame


def load_evaluation_results(path: Path = EVALUATION_RESULTS_FILE) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f"Could not read evaluation results CSV: {exc}") from exc
    missing_columns = set(RESULT_COLUMNS).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Evaluation results CSV is missing columns: "
            + ", ".join(sorted(missing_columns))
        )
    if not 20 <= len(frame) <= 30:
        raise ValueError("RAGAS evaluation requires 20 to 30 question rows.")

    normalized_rows: list[dict[str, Any]] = []
    for index, row in frame.iterrows():
        question, answer, ground_truth = (
            row["question"],
            row["answer"],
            row["ground_truth"],
        )
        if not all(isinstance(value, str) and value.strip() for value in (question, answer, ground_truth)):
            raise ValueError(f"Evaluation row {index + 1} has an empty text field.")
        if any(_contains_injection(value) for value in (question, answer, ground_truth)):
            raise ValueError(f"Evaluation row {index + 1} contains prompt-injection text.")
        try:
            contexts = json.loads(row["contexts"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Evaluation row {index + 1} has invalid JSON contexts.") from exc
        if not isinstance(contexts, list) or not all(isinstance(item, str) for item in contexts):
            raise ValueError(f"Evaluation row {index + 1} contexts must be a JSON string array.")
        if any(_contains_injection(context) for context in contexts):
            raise ValueError(f"Evaluation row {index + 1} contains prompt-injection context.")
        normalized_rows.append(
            {
                "question": _redact_for_provider(question.strip()),
                "answer": _redact_for_provider(answer.strip()),
                "contexts": [_redact_for_provider(context) for context in contexts],
                "ground_truth": _redact_for_provider(ground_truth.strip()),
            }
        )
    return pd.DataFrame(normalized_rows, columns=RESULT_COLUMNS)


def _first_provider_api_key() -> str | None:
    for name in ("RAGAS_LLM_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"):
        value = os.getenv(name, "").strip()
        if value and value.casefold() != "your_actual_api_key_here":
            return value
    return None


def _provider_config() -> tuple[str, str | None, str, str]:
    api_key = _first_provider_api_key()
    if not api_key:
        raise RuntimeError(
            "Configure RAGAS_LLM_API_KEY, LLM_API_KEY, or OPENAI_API_KEY "
            "in the local environment."
        )
    base_url = (
        os.getenv("RAGAS_LLM_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or None
    )
    model_name = (
        os.getenv("RAGAS_LLM_MODEL")
        or os.getenv("LLM_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "gpt-4o-mini"
    )
    embedding_name = (
        os.getenv("RAGAS_EMBEDDING_MODEL")
        or os.getenv("EMBEDDING_MODEL")
        or "text-embedding-3-small"
    )
    return api_key, base_url, model_name, embedding_name


def run_evaluation(frame: pd.DataFrame) -> dict[str, float]:
    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import evaluate
        from ragas.metrics import (
            AnswerRelevancy,
            ContextPrecision,
            ContextRecall,
            Faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS evaluation dependencies are optional. Install them with "
            "'python -m pip install -r requirements-ragas.txt'."
        ) from exc

    if os.getenv("RAGAS_ALLOW_PROVIDER_DATA", "").lower() != "true":
        raise RuntimeError(
            "Set RAGAS_ALLOW_PROVIDER_DATA=true only after approving transfer "
            "of the redacted evaluation data to the configured provider."
        )
    api_key, base_url, model_name, embedding_name = _provider_config()

    dataset = Dataset.from_pandas(frame[RESULT_COLUMNS], preserve_index=False)
    llm = ChatOpenAI(
        model=model_name,
        temperature=0,
        api_key=api_key,
        base_url=base_url,
    )
    embeddings = OpenAIEmbeddings(
        model=embedding_name,
        api_key=api_key,
        base_url=base_url,
    )
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall(),
        ],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=True,
    )
    result_frame = result.to_pandas()
    scores: dict[str, float] = {}
    for metric in METRIC_COLUMNS:
        if metric not in result_frame:
            raise RuntimeError(f"RAGAS result is missing the {metric!r} metric.")
        value = float(pd.to_numeric(result_frame[metric], errors="coerce").mean())
        if not math.isfinite(value):
            raise RuntimeError(f"RAGAS did not return a finite {metric} score.")
        scores[metric] = value
    scores["overall_score"] = sum(scores.values()) / len(METRIC_COLUMNS)

    RAGAS_DETAIL_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(RAGAS_DETAIL_FILE, index=False, encoding="utf-8")
    report = f"""# RAGAS Evaluation Report

## Evaluation Status

SUCCESS

## Dataset

Input file: `{EVALUATION_RESULTS_FILE}`

Total records: {len(frame)}

## Metrics

| Metric | Score |
|---|---:|
| Faithfulness | {scores["faithfulness"]:.4f} |
| Answer relevancy | {scores["answer_relevancy"]:.4f} |
| Context precision | {scores["context_precision"]:.4f} |
| Context recall | {scores["context_recall"]:.4f} |

## Overall score

{scores["overall_score"]:.4f}

The overall score is the project's unweighted mean of the four RAGAS metrics;
it is not a separate RAGAS metric.

Detailed scores: `{RAGAS_DETAIL_FILE}`
"""
    RAGAS_REPORT_FILE.write_text(report, encoding="utf-8")
    return scores


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Prepare and run the project's four-metric RAGAS evaluation."
    )
    parser.add_argument("--documents-dir", type=Path, default=DEFAULT_DOCUMENTS_DIR)
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET)
    parser.add_argument("--refresh-results", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.limit <= 10:
        parser.error("--limit must be between 1 and 10.")

    if args.refresh_results or not EVALUATION_RESULTS_FILE.exists():
        prepare_evaluation_results(
            args.documents_dir.resolve(),
            args.golden_set.resolve(),
            EVALUATION_RESULTS_FILE,
            args.limit,
        )
    if args.prepare_only:
        print(f"Prepared local evaluation data: {EVALUATION_RESULTS_FILE}")
        return

    frame = load_evaluation_results()
    try:
        scores = run_evaluation(frame)
    except RuntimeError as exc:
        raise SystemExit(f"RAGAS evaluation unavailable: {exc}") from exc
    print(json.dumps(scores, indent=2))
    print(f"Report: {RAGAS_REPORT_FILE}")
    print(f"Details: {RAGAS_DETAIL_FILE}")


if __name__ == "__main__":
    main()
