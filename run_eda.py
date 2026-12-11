from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from ingestion import DataCleaner, DataIngestor, ExploratoryAnalyzer, RestApiEnricher

ROOT = Path(__file__).resolve().parent
SCHEMAS: dict[str, dict[str, str]] = {
    "leads-100": {"Index": "integer"},
    "support-tickets-100": {"Index": "integer"},
    "demographics": {
        "Count": "integer",
        "Age": "integer",
        "Number of Dependents": "integer",
    },
    "location": {
        "Count": "integer",
        "Zip Code": "integer",
        "Latitude": "float",
        "Longitude": "float",
    },
    "population": {"ID": "integer", "Zip Code": "integer", "Population": "integer"},
    "services": {
        "Count": "integer",
        "Number of Referrals": "integer",
        "Tenure in Months": "integer",
        "Avg Monthly Long Distance Charges": "float",
        "Avg Monthly GB Download": "integer",
        "Monthly Charge": "float",
        "Total Charges": "float",
        "Total Refunds": "float",
        "Total Extra Data Charges": "integer",
        "Total Long Distance Charges": "float",
        "Total Revenue": "float",
    },
    "status": {
        "Count": "integer",
        "Satisfaction Score": "integer",
        "Churn Value": "integer",
        "Churn Score": "integer",
        "CLTV": "integer",
    },
}


def _dedupe_key(frame: pd.DataFrame) -> list[str] | None:
    for candidate in ("Customer ID", "Ticket ID", "Account Id", "Location ID", "Service ID", "Status ID"):
        if candidate in frame.columns:
            return [candidate]
    return None


def load_and_clean(
    input_dir: Path,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, object]]]:
    ingestor = DataIngestor()
    datasets = ingestor.load_directory(input_dir)
    archive_path = input_dir / "archive (1).zip"
    if archive_path.exists():
        archived = ingestor.load_archive(archive_path)
        duplicates = set(datasets).intersection(archived)
        if duplicates:
            raise ValueError(f"Duplicate dataset names: {', '.join(sorted(duplicates))}")
        datasets.update(archived)
    if not datasets:
        raise ValueError(f"No supported CSV, Excel, or JSON files found in {input_dir}.")

    cleaner = DataCleaner()
    cleaned: dict[str, pd.DataFrame] = {}
    reports: dict[str, dict[str, object]] = {}
    for name, frame in datasets.items():
        schema = SCHEMAS.get(name, {})
        protected = {
            column
            for column in frame.columns
            if column.casefold().endswith("id") or column.casefold() == "zip code"
        }
        cleaned[name] = cleaner.clean(
            frame,
            schema=schema,
            duplicate_subset=_dedupe_key(frame),
            protected_columns=protected,
        )
        reports[name] = dict(cleaner.last_report)
    return cleaned, reports


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Ingest, clean, join, and explore project datasets.")
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "eda")
    parser.add_argument(
        "--skip-enrichment",
        action="store_true",
        help="Do not call the optional REST enrichment endpoint, even if configured in .env.",
    )
    args = parser.parse_args()

    datasets, cleaning_reports = load_and_clean(args.input_dir.resolve())
    endpoint = os.getenv("ENRICHMENT_API_URL")
    if endpoint and not args.skip_enrichment:
        if "leads-100" not in datasets:
            raise ValueError("REST enrichment is configured, but leads-100 dataset is unavailable.")
        id_column = os.getenv("ENRICHMENT_ID_COLUMN", "Account Id")
        api_key = os.getenv("ENRICHMENT_API_KEY")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        enricher = RestApiEnricher(
            endpoint,
            id_param=os.getenv("ENRICHMENT_ID_PARAM", "lead_id"),
            timeout=float(os.getenv("ENRICHMENT_TIMEOUT_SECONDS", "10")),
            headers=headers,
        )
        datasets["leads-enriched"] = enricher.enrich(
            datasets["leads-100"],
            id_column=id_column,
        )
        cleaning_reports["leads-enriched"] = {
            "input_rows": int(len(datasets["leads-enriched"])),
            "output_rows": int(len(datasets["leads-enriched"])),
            "duplicates_removed": 0,
            "missing_before": {},
            "missing_after": {},
            "schema_applied": {},
        }
        print(f"REST enrichment completed for {len(datasets['leads-enriched'])} leads.")
    else:
        print("REST enrichment skipped; configure ENRICHMENT_API_URL to enable it.")

    report = ExploratoryAnalyzer(datasets).create_report(
        args.output_dir.resolve(),
        cleaning_reports=cleaning_reports,
    )
    print(f"Loaded {len(datasets)} datasets.")
    print(f"Joined customer rows: {report['customer_table_rows']}")
    print(f"Exported {len(report['visualizations'])} Matplotlib charts to {args.output_dir / 'charts'}")
    print(f"Summary report: {args.output_dir / 'exploratory_summary.md'}")


if __name__ == "__main__":
    main()
