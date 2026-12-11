import pandas as pd
import pytest

from analytics import (
    build_churn_model,
    build_revenue_model,
    build_ticket_model,
    chunk_document,
    load_datasets,
    mask_pii,
    predict_churn,
    predict_revenue,
    predict_ticket,
    read_document,
    segment_customers,
    search_documents,
    segment_leads,
)


def test_ticket_model_evaluates_holdout_then_predicts():
    rows = []
    for index in range(20):
        priority = "Urgent" if index % 2 else "Low"
        rows.append(
            {
                "Ticket Subject": f"{priority} request token{index}",
                "Ticket Text": f"This is a {priority.lower()} support request token{index}.",
                "Customer Plan": "Pro",
                "Priority Hint": priority,
            }
        )
    model, metrics = build_ticket_model(pd.DataFrame(rows))

    assert metrics["holdout_rows"] == 5
    assert 0 <= metrics["holdout_accuracy"] <= 1
    assert 0 <= metrics["holdout_majority_baseline"] <= 1
    result = predict_ticket(
        model,
        {"Ticket Subject": "Urgent request", "Ticket Text": "urgent help", "Customer Plan": "Pro"},
    )
    assert result["priority"] in {"Urgent", "Low"}
    assert 0 <= result["confidence"] <= 1


def test_lead_segmentation_requires_relevant_columns():
    leads = pd.DataFrame(
        {
            "Company": [f"Company{i}Token" for i in range(8)],
            "Notes": [f"specialtopic{i} clientservice" for i in range(8)],
        }
    )

    result = segment_leads(leads, clusters=3)

    assert set(result.columns) == {"Company", "Segment"}
    assert 1 <= result["Segment"].nunique() <= 3


def test_customer_models_use_holdout_and_exclude_target_leakage():
    datasets = load_datasets()
    churn_model, churn_metrics, _ = build_churn_model(datasets)
    revenue_model, revenue_metrics, _ = build_revenue_model(datasets)
    customer = datasets["services"].iloc[0].to_dict()

    churn_result = predict_churn(churn_model, customer)
    revenue_result = predict_revenue(revenue_model, customer)

    assert churn_metrics["holdout_rows"] > 0
    assert 0 <= churn_metrics["holdout_roc_auc"] <= 1
    assert not {"Churn Score", "Churn Reason", "Total Revenue"}.intersection(churn_model.feature_names_in_)
    assert revenue_metrics["holdout_rows"] > 0
    assert "Total Charges" not in revenue_model.feature_names_in_
    assert 0 <= churn_result["churn_probability"] <= 1
    assert revenue_result >= 0


def test_customer_segments_cover_each_customer():
    datasets = load_datasets()

    result = segment_customers(datasets, clusters=4)

    assert len(result) == len(datasets["services"])
    assert result["Customer ID"].is_unique
    assert result["Segment"].between(1, 4).all()


def test_supplied_customer_support_database_is_loaded_separately():
    datasets = load_datasets()

    assert len(datasets["customer_support_tickets"]) == 15
    assert {
        "Ticket_ID",
        "Customer_Name",
        "Category",
        "Priority",
        "Status",
        "Description",
    }.issubset(datasets["customer_support_tickets"].columns)


def test_documents_are_searchable_with_citations():
    chunks = chunk_document("guide.txt", "Reset an account password from the security settings page.")

    results = search_documents(chunks, "Where can I reset my password?")

    assert results
    assert results[0]["citation"] == "guide.txt (chunk 1)"
    assert search_documents(chunks, "the and") == []


def test_qdrant_backend_is_used_when_configured(monkeypatch):
    import qdrant_store

    expected = [{"citation": "guide.txt (chunk 1)", "text": "Password reset guide.", "score": 0.9}]
    monkeypatch.setenv("RAG_VECTOR_STORE", "qdrant")
    monkeypatch.setattr(qdrant_store, "search_qdrant_documents", lambda *args: expected)

    results = search_documents(
        [{"source": "guide.txt", "chunk_id": "1", "text": "Password reset guide."}],
        "reset password",
    )

    assert results == expected


def test_pii_is_masked_and_unsupported_documents_are_rejected():
    assert mask_pii("Contact user@example.com or 415-555-1212") == "Contact [EMAIL] or [PHONE]"
    with pytest.raises(ValueError, match="Unsupported document type"):
        read_document("archive.zip", b"not a document")
