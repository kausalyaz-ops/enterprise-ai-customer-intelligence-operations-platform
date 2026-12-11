import pandas as pd
import pytest

from analytics import load_datasets
from ticket_intelligence import (
    benchmark_ticket_models,
    classify_ticket_attributes,
    extract_ticket_entities,
    explore_embeddings,
    load_torch_checkpoint,
)


def test_ticket_tags_and_named_entities_return_reviewable_fields():
    tags = classify_ticket_attributes(
        "The invoice charge is wrong. Please refund $125.50 by January 12, 2026."
    )
    entities = extract_ticket_entities(
        "Dr. Maya Chen requested a refund of $125.50 on January 12, 2026."
    )

    assert tags["category"] == "billing"
    assert tags["intent"] == "billing_inquiry"
    assert tags["sentiment"] == "negative"
    assert tags["classification_sources"]["category"] == "keyword_rules"
    assert entities["names"] == ["Maya Chen"]
    assert entities["dates"] == ["January 12, 2026"]
    assert entities["monetary_amounts"] == ["$125.50"]


def test_baseline_and_torch_models_train_and_save_state_checkpoint(tmp_path):
    pytest.importorskip("torch")
    report = benchmark_ticket_models(
        load_datasets()["tickets"],
        epochs=2,
        batch_size=16,
        neural_checkpoint=tmp_path / "priority.pt",
    )

    assert report["train_rows"] + report["holdout_rows"] == 100
    assert set(report["models"]) == {
        "tfidf_logistic_regression",
        "custom_pytorch_embedding_mlp",
    }
    for model_report in report["models"].values():
        assert 0 <= model_report["macro_f1"] <= 1
        assert 0 <= model_report["macro_roc_auc_ovr"] <= 1
        assert len(model_report["confusion_matrix"]) == 4
    assert (tmp_path / "priority.pt").is_file()
    _, vocabulary, classes, max_length = load_torch_checkpoint(tmp_path / "priority.pt")
    assert len(vocabulary) > 2
    assert len(classes) == 4
    assert max_length > 0


def test_word2vec_and_optional_glove_coverage_are_reported(tmp_path):
    pytest.importorskip("torch")
    glove_path = tmp_path / "vectors.txt"
    glove_path.write_text(
        "3 2\nhello 0.1 0.2\nticket 0.3 0.4\ncustomer 0.5 0.6\n",
        encoding="utf-8",
    )

    report = explore_embeddings(
        ["hello ticket customer"],
        glove_path=glove_path,
        vector_size=8,
    )

    assert report["word2vec"]["algorithm"] == "Skip-gram with negative sampling"
    assert report["word2vec"]["training_pairs"] > 0
    assert report["glove"]["training_token_coverage"] == 1
