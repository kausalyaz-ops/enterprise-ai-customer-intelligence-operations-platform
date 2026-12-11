from __future__ import annotations

import json
import inspect
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from analytics import _model_features, customer_table


class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create date parts, stable log transforms, and known business interactions."""

    DATE_NAME = re.compile(r"(date|_at$|timestamp|datetime)", re.IGNORECASE)
    INTERACTIONS = (
        ("monthly charge", "tenure in months", "monthly_charge_x_tenure"),
        ("avg monthly gb download", "tenure in months", "download_x_tenure"),
        ("number of referrals", "tenure in months", "referrals_x_tenure"),
    )

    @staticmethod
    def _normalized(name: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", name.casefold()).strip()

    def fit(self, X: pd.DataFrame, y: Any = None) -> CustomerFeatureEngineer:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CustomerFeatureEngineer requires a pandas DataFrame.")
        if X.empty:
            raise ValueError("Cannot fit feature engineering on an empty dataset.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.date_columns_: list[str] = []
        self.date_reference_: dict[str, pd.Timestamp] = {}
        for column in X.columns:
            values = X[column]
            is_datetime = pd.api.types.is_datetime64_any_dtype(values)
            if not is_datetime and not self.DATE_NAME.search(str(column)):
                continue
            parsed = pd.to_datetime(values, errors="coerce")
            valid = parsed.dropna()
            if valid.empty:
                continue
            self.date_columns_.append(column)
            self.date_reference_[column] = valid.min()
        self.numeric_columns_ = [
            column
            for column in X.select_dtypes(include="number").columns
            if column not in self.date_columns_
        ]
        normalized = {self._normalized(column): column for column in X.columns}
        self.interaction_columns_ = [
            (normalized[left], normalized[right], output)
            for left, right, output in self.INTERACTIONS
            if left in normalized and right in normalized
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("CustomerFeatureEngineer must be fitted before transform.")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CustomerFeatureEngineer requires a pandas DataFrame.")
        missing = set(self.feature_names_in_).difference(X.columns)
        if missing:
            raise ValueError(f"Input is missing fitted feature columns: {', '.join(sorted(missing))}")
        transformed = X.loc[:, list(self.feature_names_in_)].copy()
        for column in self.date_columns_:
            parsed = pd.to_datetime(transformed[column], errors="coerce")
            transformed[f"{column}_year"] = parsed.dt.year
            transformed[f"{column}_month"] = parsed.dt.month
            transformed[f"{column}_day"] = parsed.dt.day
            transformed[f"{column}_days_from_train_start"] = (
                parsed - self.date_reference_[column]
            ).dt.total_seconds() / 86400
            transformed = transformed.drop(columns=column)
        for column in self.numeric_columns_:
            values = pd.to_numeric(transformed[column], errors="coerce")
            transformed[f"log1p_{column}"] = np.sign(values) * np.log1p(np.abs(values))
        for left, right, output in self.interaction_columns_:
            transformed[output] = (
                pd.to_numeric(transformed[left], errors="coerce")
                * pd.to_numeric(transformed[right], errors="coerce")
            )
        return transformed

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("CustomerFeatureEngineer must be fitted before requesting feature names.")
        probe = pd.DataFrame([{}], columns=list(self.feature_names_in_))
        return np.asarray(self.transform(probe).columns, dtype=object)


def build_customer_pipeline(estimator: Any) -> Pipeline:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, make_numeric_selector),
            ("categorical", categorical, make_categorical_selector),
        ],
        sparse_threshold=0,
    )
    return Pipeline(
        [
            ("feature_engineering", CustomerFeatureEngineer()),
            ("preprocessing", preprocessing),
            ("model", estimator),
        ]
    )


def make_numeric_selector(frame: pd.DataFrame) -> list[str]:
    return frame.select_dtypes(include=["number"]).columns.tolist()


def make_categorical_selector(frame: pd.DataFrame) -> list[str]:
    numeric = set(make_numeric_selector(frame))
    return [column for column in frame.columns if column not in numeric]


def _holdout_indices(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    classification: bool,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    stratify = target if classification else None
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def compare_churn_models(
    datasets: dict[str, pd.DataFrame],
    *,
    cv_splits: int = 5,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """Tune classifiers on the training partition and evaluate once on held-out customers."""
    table = customer_table(datasets)
    features = _model_features(table, "Churn Label")
    target = table["Churn Label"].astype("string").map({"No": 0, "Yes": 1})
    valid = target.notna()
    features, target = features.loc[valid], target.loc[valid].astype(int)
    if target.nunique() != 2:
        raise ValueError("Churn evaluation requires both No and Yes labels.")
    x_train, x_test, y_train, y_test = _holdout_indices(
        features,
        target,
        classification=True,
        test_size=test_size,
        random_state=random_state,
    )
    folds = min(cv_splits, int(y_train.value_counts().min()))
    if folds < 2:
        raise ValueError("Not enough minority-class rows for stratified cross-validation.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    from xgboost import XGBClassifier

    model_specs = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=random_state),
            (
                {"model__alpha": [0.1, 1.0, 10.0]}
                if "alpha" in inspect.signature(LogisticRegression).parameters
                else {"model__C": [0.1, 1.0, 10.0]}
            ),
        ),
        "decision_tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=random_state),
            {
                "model__max_depth": [4, 8, None],
                "model__min_samples_leaf": [5, 20],
            },
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=150,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=1,
            ),
            {
                "model__max_depth": [12, None],
                "model__min_samples_leaf": [3, 10],
            },
        ),
        "xgboost": (
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_estimators=120,
                n_jobs=1,
                random_state=random_state,
                verbosity=0,
            ),
            {
                "model__max_depth": [3, 5],
                "model__learning_rate": [0.05, 0.1],
            },
        ),
    }
    fitted: dict[str, Pipeline] = {}
    comparison: dict[str, Any] = {}
    for name, (estimator, params) in model_specs.items():
        search = GridSearchCV(
            build_customer_pipeline(estimator),
            param_grid=params,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(x_train, y_train)
        best = search.best_estimator_
        predictions = best.predict(x_test).astype(int)
        probabilities = best.predict_proba(x_test)[:, 1]
        comparison[name] = {
            "best_params": _json_safe(search.best_params_),
            "cv_f1": float(search.best_score_),
            "holdout_f1": float(f1_score(y_test, predictions, zero_division=0)),
            "holdout_roc_auc": float(roc_auc_score(y_test, probabilities)),
            "holdout_accuracy": float(accuracy_score(y_test, predictions)),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
            "confusion_matrix_labels": ["No churn", "Churn"],
            "engineered_date_columns": list(
                best.named_steps["feature_engineering"].date_columns_
            ),
        }
        fitted[name] = best
    report = {
        "target": "Churn Label",
        "positive_class": "Yes",
        "train_rows": int(len(x_train)),
        "holdout_rows": int(len(x_test)),
        "cv_splits": folds,
        "features": list(features.columns),
        "excluded_leakage_fields": [
            "Churn Value",
            "Churn Score",
            "Churn Reason",
            "Customer Status",
            "Satisfaction Score",
            "CLTV",
            "Total Revenue",
            "Total Charges",
        ],
        "date_fields_found": [
            column
            for column in features.columns
            if re.search(r"(date|_at$|timestamp|datetime)", str(column), re.IGNORECASE)
        ],
        "models": comparison,
    }
    return fitted, report


def compare_revenue_models(
    datasets: dict[str, pd.DataFrame],
    *,
    cv_splits: int = 5,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """Tune revenue regressors on training customers and retain a final untouched holdout."""
    table = customer_table(datasets)
    features = _model_features(table, "Total Revenue")
    target = pd.to_numeric(table["Total Revenue"], errors="coerce")
    valid = target.notna() & np.isfinite(target)
    features, target = features.loc[valid], target.loc[valid]
    if len(target) < 20:
        raise ValueError("At least 20 customer revenue labels are required.")
    x_train, x_test, y_train, y_test = _holdout_indices(
        features,
        target,
        classification=False,
        test_size=test_size,
        random_state=random_state,
    )
    folds = min(cv_splits, len(x_train))
    if folds < 2:
        raise ValueError("At least two training rows are required for cross-validation.")
    cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    model_specs = {
        "linear_regression": (LinearRegression(), {}),
        "ridge_regression": (Ridge(), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "lasso_regression": (
            Lasso(max_iter=10000, selection="cyclic"),
            {"model__alpha": [0.1, 1.0, 10.0]},
        ),
    }
    fitted: dict[str, Pipeline] = {}
    comparison: dict[str, Any] = {}
    for name, (estimator, params) in model_specs.items():
        search = GridSearchCV(
            build_customer_pipeline(estimator),
            param_grid=params,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(x_train, y_train)
        best = search.best_estimator_
        predictions = best.predict(x_test)
        comparison[name] = {
            "best_params": _json_safe(search.best_params_),
            "cv_mae": float(-search.best_score_),
            "holdout_mae": float(mean_absolute_error(y_test, predictions)),
            "holdout_rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
            "holdout_r2": float(r2_score(y_test, predictions)),
            "engineered_date_columns": list(
                best.named_steps["feature_engineering"].date_columns_
            ),
        }
        fitted[name] = best
    report = {
        "target": "snapshot Total Revenue (not future revenue)",
        "train_rows": int(len(x_train)),
        "holdout_rows": int(len(x_test)),
        "cv_splits": folds,
        "features": list(features.columns),
        "excluded_leakage_fields": [
            "Total Charges",
            "Total Refunds",
            "Total Extra Data Charges",
            "Total Long Distance Charges",
            "Total Revenue",
            "CLTV",
        ],
        "date_fields_found": [
            column
            for column in features.columns
            if re.search(r"(date|_at$|timestamp|datetime)", str(column), re.IGNORECASE)
        ],
        "models": comparison,
    }
    return fitted, report


def evaluate_customer_clusters(
    datasets: dict[str, pd.DataFrame],
    *,
    k_values: range | list[int] = range(2, 9),
    sample_size: int = 1500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return elbow inertia/silhouette metrics and a stable customer-to-cluster assignment."""
    table = customer_table(datasets)
    features = _model_features(table, "Total Revenue")
    if len(features) < 3:
        raise ValueError("At least three customers are required for clustering.")
    preprocess = build_customer_pipeline(KMeans(n_clusters=2, random_state=random_state))[
        "preprocessing"
    ]
    engineered = CustomerFeatureEngineer().fit_transform(features)
    transformed = preprocess.fit_transform(engineered)
    rows = []
    for clusters in k_values:
        if clusters < 2 or clusters >= len(features):
            raise ValueError(f"Cluster count must be between 2 and {len(features) - 1}.")
        model = KMeans(
            n_clusters=clusters,
            random_state=random_state,
            n_init=10,
            max_iter=200,
        )
        labels = model.fit_predict(transformed)
        score = silhouette_score(
            transformed,
            labels,
            sample_size=min(sample_size, len(features)),
            random_state=random_state,
        )
        rows.append(
            {
                "clusters": int(clusters),
                "inertia": float(model.inertia_),
                "silhouette_score": float(score),
            }
        )
    selected = max(rows, key=lambda row: row["silhouette_score"])["clusters"]
    model = KMeans(
        n_clusters=selected,
        random_state=random_state,
        n_init=10,
        max_iter=200,
    )
    labels = model.fit_predict(transformed)
    assignments = pd.DataFrame(
        {"Customer ID": table["Customer ID"].astype(str), "Segment": labels + 1}
    )
    return pd.DataFrame(rows), assignments


def save_customer_model_report(
    datasets: dict[str, pd.DataFrame],
    output_dir: str | Path,
    *,
    cv_splits: int = 5,
    cluster_values: range | list[int] = range(2, 9),
) -> dict[str, Any]:
    """Run all model comparisons and export metrics plus elbow/silhouette charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _, churn = compare_churn_models(datasets, cv_splits=cv_splits)
    _, revenue = compare_revenue_models(datasets, cv_splits=cv_splits)
    cluster_metrics, assignments = evaluate_customer_clusters(
        datasets, k_values=cluster_values
    )
    cluster_metrics.to_csv(output / "segmentation_metrics.csv", index=False)
    assignments.to_csv(output / "customer_segments.csv", index=False)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(cluster_metrics["clusters"], cluster_metrics["inertia"], marker="o")
    axis.set(title="K-Means Elbow Curve", xlabel="Number of clusters (k)", ylabel="Inertia")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "segmentation_elbow.png", dpi=150)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.plot(
        cluster_metrics["clusters"],
        cluster_metrics["silhouette_score"],
        marker="o",
        color="#0f766e",
    )
    axis.set(
        title="K-Means Silhouette Score by Cluster Count",
        xlabel="Number of clusters (k)",
        ylabel="Mean silhouette score",
    )
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "segmentation_silhouette.png", dpi=150)
    plt.close(fig)

    report = {
        "churn": churn,
        "revenue": revenue,
        "segmentation": {
            "metrics": json.loads(cluster_metrics.to_json(orient="records")),
            "selected_cluster_count": int(cluster_metrics.loc[
                cluster_metrics["silhouette_score"].idxmax(), "clusters"
            ]),
            "silhouette_sample_size": min(1500, len(assignments)),
            "customer_rows": int(len(assignments)),
        },
        "note": (
            "All imputation, scaling, date/interaction/log feature engineering, and "
            "categorical encoding are fit inside the training folds. Churn holdout is "
            "excluded from hyperparameter tuning. No actual date field exists in the "
            "provided customer tables; date-derived features are generated only if "
            "future input tables provide parseable date columns."
        ),
    }
    (output / "customer_model_comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"task": "churn", "model": name, **metrics}
            for name, metrics in churn["models"].items()
        ]
        + [
            {"task": "revenue", "model": name, **metrics}
            for name, metrics in revenue["models"].items()
        ]
    ).to_json(output / "customer_model_comparison_table.json", orient="records", indent=2)
    (output / "customer_model_comparison.md").write_text(
        _comparison_markdown(report),
        encoding="utf-8",
    )
    return report


def _comparison_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Customer Model Comparison",
        "",
        "All preprocessing and engineered features are fit only inside the training folds. "
        "The holdout partition is excluded from tuning.",
        "",
        "## Churn classification",
        "",
        "| Model | CV F1 | Holdout F1 | Holdout ROC-AUC | Confusion matrix (No/Yes) |",
        "|---|---:|---:|---:|---|",
    ]
    for name, metrics in report["churn"]["models"].items():
        lines.append(
            f"| {name} | {metrics['cv_f1']:.3f} | {metrics['holdout_f1']:.3f} | "
            f"{metrics['holdout_roc_auc']:.3f} | `{metrics['confusion_matrix']}` |"
        )
    lines.extend(
        [
            "",
            "## Snapshot revenue regression",
            "",
            "| Model | CV MAE | Holdout MAE | Holdout RMSE | Holdout R² |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, metrics in report["revenue"]["models"].items():
        lines.append(
            f"| {name} | {metrics['cv_mae']:.2f} | {metrics['holdout_mae']:.2f} | "
            f"{metrics['holdout_rmse']:.2f} | {metrics['holdout_r2']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## K-Means segmentation",
            "",
            f"Selected k by highest silhouette score: **{report['segmentation']['selected_cluster_count']}**.",
            f"Silhouette scores use a deterministic sample of "
            f"{report['segmentation']['silhouette_sample_size']} customers.",
            "",
            "| k | Inertia | Silhouette score |",
            "|---:|---:|---:|",
        ]
    )
    for metrics in report["segmentation"]["metrics"]:
        lines.append(
            f"| {metrics['clusters']} | {metrics['inertia']:.2f} | "
            f"{metrics['silhouette_score']:.3f} |"
        )
    lines.extend(["", report["note"], ""])
    return "\n".join(lines)
