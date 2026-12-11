from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .core import merge_datasets


class ExploratoryAnalyzer:
    """Create joined-table summaries, numerical aggregations, and labelled charts."""

    def __init__(self, datasets: dict[str, pd.DataFrame]) -> None:
        self.datasets = datasets

    def create_report(
        self,
        output_dir: str | Path,
        *,
        cleaning_reports: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        required = {"services", "demographics", "status"}
        missing = required.difference(self.datasets)
        if missing:
            raise ValueError(f"EDA requires datasets: {', '.join(sorted(missing))}")
        output = Path(output_dir)
        charts_dir = output / "charts"
        charts_dir.mkdir(parents=True, exist_ok=True)

        services = self.datasets["services"]
        demographics = self.datasets["demographics"]
        status = self.datasets["status"]
        location = self.datasets.get("location")
        population = self.datasets.get("population")

        customer_inner = merge_datasets(
            services, demographics, on="Customer ID", how="inner"
        )
        customer_left = merge_datasets(
            customer_inner, status, on="Customer ID", how="left"
        )
        join_results: dict[str, dict[str, Any]] = {
            "services_demographics_inner": self._join_summary(
                services, demographics, customer_inner, "Customer ID", "inner"
            ),
            "customer_status_left": self._join_summary(
                customer_inner, status, customer_left, "Customer ID", "left"
            ),
        }
        if location is not None and population is not None:
            location_population_outer = merge_datasets(
                location, population, on="Zip Code", how="outer", indicator=True
            )
            join_results["location_population_outer"] = {
                "join_type": "outer",
                "left_rows": int(len(location)),
                "right_rows": int(len(population)),
                "result_rows": int(len(location_population_outer)),
                "matched_rows": int((location_population_outer["_merge"] == "both").sum()),
                "left_only_rows": int((location_population_outer["_merge"] == "left_only").sum()),
                "right_only_rows": int((location_population_outer["_merge"] == "right_only").sum()),
            }

        charts = self._create_charts(customer_left, charts_dir)
        numeric = customer_left.select_dtypes(include="number")
        numeric_summary = numeric.describe().round(3)
        aggregations = self._numeric_aggregations(customer_left)
        dataset_summary = {
            name: {
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "missing_values_before_cleaning": int(
                    sum((cleaning_reports or {}).get(name, {}).get("missing_before", {}).values())
                    or frame.isna().sum().sum()
                ),
                "missing_values_after_cleaning": int(frame.isna().sum().sum()),
                "duplicates_removed": int(
                    (cleaning_reports or {}).get(name, {}).get(
                        "duplicates_removed", frame.duplicated().sum()
                    )
                ),
            }
            for name, frame in self.datasets.items()
        }
        report: dict[str, Any] = {
            "dataset_summary": dataset_summary,
            "cleaning": cleaning_reports or {},
            "joins": join_results,
            "customer_table_rows": int(len(customer_left)),
            "numerical_summary": json.loads(numeric_summary.to_json()),
            "aggregations": aggregations,
            "visualizations": [
                {"file": f"charts/{path.name}", "title": title}
                for path, title in charts
            ],
        }
        self._write_json(output / "exploratory_summary.json", report)
        self._write_markdown(output / "exploratory_summary.md", report)
        numeric_summary.to_csv(output / "numerical_summary.csv", index_label="metric")
        return report

    @staticmethod
    def _join_summary(
        left: pd.DataFrame,
        right: pd.DataFrame,
        merged: pd.DataFrame,
        key: str,
        join_type: str,
    ) -> dict[str, Any]:
        left_keys = set(left[key].dropna().astype(str))
        right_keys = set(right[key].dropna().astype(str))
        return {
            "join_type": join_type,
            "left_rows": int(len(left)),
            "right_rows": int(len(right)),
            "result_rows": int(len(merged)),
            "matched_keys": int(len(left_keys.intersection(right_keys))),
            "left_only_keys": int(len(left_keys.difference(right_keys))),
            "right_only_keys": int(len(right_keys.difference(left_keys))),
        }

    @staticmethod
    def _numeric_aggregations(frame: pd.DataFrame) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if {"Contract", "Total Revenue"}.issubset(frame.columns):
            grouped = frame.groupby("Contract", dropna=False)["Total Revenue"].agg(
                ["count", "mean", "median", "sum"]
            )
            result["revenue_by_contract"] = json.loads(grouped.round(2).to_json())
        if {"Customer Status", "Monthly Charge", "Total Revenue"}.issubset(frame.columns):
            grouped = frame.groupby("Customer Status", dropna=False).agg(
                customers=("Customer ID", "count"),
                average_monthly_charge=("Monthly Charge", "mean"),
                average_total_revenue=("Total Revenue", "mean"),
            )
            result["charges_and_revenue_by_customer_status"] = json.loads(
                grouped.round(2).to_json()
            )
        if {"Churn Label", "Monthly Charge"}.issubset(frame.columns):
            grouped = frame.groupby("Churn Label", dropna=False)["Monthly Charge"].agg(
                ["count", "mean", "median"]
            )
            result["monthly_charge_by_churn"] = json.loads(grouped.round(2).to_json())
        if {"Tenure in Months", "Monthly Charge"}.issubset(frame.columns):
            grouped = frame.groupby("Tenure in Months")["Monthly Charge"].mean()
            result["average_monthly_charge_by_tenure"] = json.loads(
                grouped.round(2).to_json()
            )
        return result

    @staticmethod
    def _create_charts(
        frame: pd.DataFrame, charts_dir: Path
    ) -> list[tuple[Path, str]]:
        required = {
            "Tenure in Months",
            "Monthly Charge",
            "Total Revenue",
            "Churn Label",
            "Contract",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"EDA chart columns are missing: {', '.join(sorted(missing))}")

        charts: list[tuple[Path, str]] = []

        title = "Average Monthly Charge by Customer Tenure"
        path = charts_dir / "01_average_monthly_charge_by_tenure_line.png"
        grouped = frame.groupby("Tenure in Months")["Monthly Charge"].mean().sort_index()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(grouped.index, grouped.values, marker="o", linewidth=1.8, color="#2563eb")
        ax.set(title=title, xlabel="Customer tenure (months)", ylabel="Average monthly charge ($)")
        ax.grid(True, alpha=0.25)
        ExploratoryAnalyzer._save(fig, ax, path)
        charts.append((path, title))

        title = "Customer Count by Churn Status"
        path = charts_dir / "02_customer_count_by_churn_bar.png"
        counts = frame["Churn Label"].fillna("Unknown").value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(counts.index.astype(str), counts.values, color="#0f766e")
        ax.bar_label(bars, padding=3)
        ax.set(title=title, xlabel="Churn label", ylabel="Number of customers")
        ax.grid(axis="y", alpha=0.25)
        ExploratoryAnalyzer._save(fig, ax, path)
        charts.append((path, title))

        title = "Distribution of Customer Total Revenue"
        path = charts_dir / "03_total_revenue_distribution_histogram.png"
        values = pd.to_numeric(frame["Total Revenue"], errors="coerce").dropna()
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(values, bins=30, color="#7c3aed", edgecolor="white")
        ax.set(title=title, xlabel="Total revenue ($)", ylabel="Number of customers")
        ax.grid(axis="y", alpha=0.25)
        ExploratoryAnalyzer._save(fig, ax, path)
        charts.append((path, title))

        title = "Monthly Charge vs Total Revenue by Churn Status"
        path = charts_dir / "04_monthly_charge_vs_total_revenue_scatter.png"
        fig, ax = plt.subplots(figsize=(8, 5))
        for label, group in frame.groupby("Churn Label", dropna=False):
            ax.scatter(
                group["Monthly Charge"],
                group["Total Revenue"],
                alpha=0.5,
                s=18,
                label=str(label) if pd.notna(label) else "Unknown",
            )
        ax.set(title=title, xlabel="Monthly charge ($)", ylabel="Total revenue ($)")
        ax.legend(title="Churn status")
        ax.grid(alpha=0.25)
        ExploratoryAnalyzer._save(fig, ax, path)
        charts.append((path, title))

        title = "Total Revenue by Contract Type"
        path = charts_dir / "05_total_revenue_by_contract_boxplot.png"
        contracts = [
            group["Total Revenue"].dropna().to_numpy()
            for _, group in frame.groupby("Contract", dropna=False)
        ]
        labels = [
            str(contract) if pd.notna(contract) else "Unknown"
            for contract in frame.groupby("Contract", dropna=False).groups
        ]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.boxplot(contracts, tick_labels=labels, showfliers=False)
        ax.set(title=title, xlabel="Contract type", ylabel="Total revenue ($)")
        ax.grid(axis="y", alpha=0.25)
        ExploratoryAnalyzer._save(fig, ax, path)
        charts.append((path, title))
        return charts

    @staticmethod
    def _save(fig: Any, ax: Any, path: Path) -> None:
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

    @staticmethod
    def _write_markdown(path: Path, report: dict[str, Any]) -> None:
        lines = [
            "# Exploratory Data Analysis",
            "",
            "## Ingested datasets",
            "",
            "| Dataset | Rows | Columns | Missing before/after cleaning | Duplicates removed |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, summary in report["dataset_summary"].items():
            lines.append(
                f"| {name} | {summary['rows']} | {summary['columns']} | "
                f"{summary['missing_values_before_cleaning']} / "
                f"{summary['missing_values_after_cleaning']} | "
                f"{summary['duplicates_removed']} |"
            )
        lines.extend(["", "## Cleaning summary", ""])
        if report["cleaning"]:
            lines.extend(
                [
                    "| Dataset | Input rows | Output rows | Duplicates removed | Missing values after cleaning |",
                    "|---|---:|---:|---:|---:|",
                ]
            )
            for name, summary in report["cleaning"].items():
                missing_after = sum(summary["missing_after"].values())
                lines.append(
                    f"| {name} | {summary['input_rows']} | {summary['output_rows']} | "
                    f"{summary['duplicates_removed']} | {missing_after} |"
                )
        else:
            lines.append("No cleaning metadata was supplied.")
        lines.extend(["", "## Dataset joins", ""])
        for name, summary in report["joins"].items():
            lines.append(
                f"- **{name}**: {summary['left_rows']} + {summary['right_rows']} input rows; "
                f"{summary['result_rows']} joined rows."
            )
        lines.extend(["", "## Numerical aggregations", ""])
        for name, grouped in report["aggregations"].items():
            lines.extend([f"### {name.replace('_', ' ').title()}", "", "```json"])
            lines.append(json.dumps(grouped, indent=2, ensure_ascii=False))
            lines.extend(["```", ""])
        lines.extend(["## Visualizations", ""])
        for item in report["visualizations"]:
            lines.append(f"- **{item['title']}** — `{item['file']}`")
        lines.append("")
        path.write_text("\n".join(lines), encoding="utf-8")
