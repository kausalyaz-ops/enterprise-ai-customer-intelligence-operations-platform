from __future__ import annotations

import argparse
from pathlib import Path

from analytics import load_datasets
from customer_modeling import save_customer_model_report

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune and compare customer churn, revenue, and segmentation models."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "customer_models",
    )
    parser.add_argument("--cv-splits", type=int, default=5)
    args = parser.parse_args()
    if args.cv_splits < 2:
        parser.error("--cv-splits must be at least 2.")
    datasets = load_datasets()
    report = save_customer_model_report(
        datasets,
        args.output_dir.resolve(),
        cv_splits=args.cv_splits,
    )
    print(f"Churn models compared: {', '.join(report['churn']['models'])}")
    print(f"Revenue models compared: {', '.join(report['revenue']['models'])}")
    print(
        "Highest silhouette score at k="
        f"{report['segmentation']['selected_cluster_count']}"
    )
    print(f"Model report: {args.output_dir.resolve() / 'customer_model_comparison.json'}")


if __name__ == "__main__":
    main()
