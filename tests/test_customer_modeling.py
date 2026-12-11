import pandas as pd
from sklearn.linear_model import Ridge

from analytics import load_datasets
from customer_modeling import (
    CustomerFeatureEngineer,
    build_customer_pipeline,
    evaluate_customer_clusters,
)


def test_pipeline_fits_scaling_and_date_features_on_training_rows_only():
    training = pd.DataFrame(
        {
            "Monthly Charge": [10.0, 20.0, 30.0],
            "Tenure in Months": [1, 2, 3],
            "Contract": ["Monthly", "Yearly", "Monthly"],
            "Created Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        }
    )
    targets = [100.0, 200.0, 300.0]
    pipeline = build_customer_pipeline(Ridge(alpha=1.0))
    pipeline.fit(training, targets)

    feature_engineering = pipeline.named_steps["feature_engineering"]
    preprocessing = pipeline.named_steps["preprocessing"]
    numeric_columns = preprocessing.transformers_[0][2]
    monthly_charge_index = numeric_columns.index("Monthly Charge")
    scaler = preprocessing.named_transformers_["numeric"].named_steps["scaler"]
    transformed = feature_engineering.transform(
        pd.DataFrame(
            {
                "Monthly Charge": [10000.0],
                "Tenure in Months": [100],
                "Contract": ["Monthly"],
                "Created Date": ["2025-01-01"],
            }
        )
    )

    assert scaler.mean_[monthly_charge_index] == 20.0
    assert "log1p_Monthly Charge" in transformed.columns
    assert "monthly_charge_x_tenure" in transformed.columns
    assert "Created Date_year" in transformed.columns
    assert feature_engineering.date_reference_["Created Date"] == pd.Timestamp("2024-01-01")
    assert transformed["Created Date_days_from_train_start"].iloc[0] == 366


def test_customer_churn_features_exclude_outcome_proxies():
    datasets = load_datasets()
    engineer = CustomerFeatureEngineer()
    from analytics import _model_features, customer_table

    features = _model_features(customer_table(datasets), "Churn Label")
    engineered = engineer.fit_transform(features)

    assert not {
        "Churn Score",
        "Churn Reason",
        "Satisfaction Score",
        "Total Revenue",
    }.intersection(features.columns)
    assert "log1p_Tenure in Months" in engineered.columns
    assert "monthly_charge_x_tenure" in engineered.columns
    assert engineer.date_columns_ == []


def test_kmeans_evaluation_returns_elbow_silhouette_and_segments():
    metrics, assignments = evaluate_customer_clusters(
        load_datasets(),
        k_values=[2, 3],
        sample_size=250,
    )

    assert list(metrics.columns) == ["clusters", "inertia", "silhouette_score"]
    assert metrics["inertia"].notna().all()
    assert metrics["silhouette_score"].between(-1, 1).all()
    assert len(assignments) == 7043
    expected_k = int(
        metrics.loc[metrics["silhouette_score"].idxmax(), "clusters"]
    )
    assert assignments["Segment"].nunique() == expected_k
