from __future__ import annotations

import json
import re
from collections import Counter
from itertools import chain, islice
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from analytics import extract_entities

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*", re.IGNORECASE)

CATEGORY_KEYWORDS = {
    "billing": {"invoice", "charge", "payment", "refund", "bill", "subscription"},
    "data_export": {"export", "download", "upload", "csv", "rows", "spreadsheet"},
    "integration": {"webhook", "api", "integration", "provider", "timeout", "enrichment"},
    "account_access": {"login", "password", "access", "account", "sign-in"},
    "product_feature": {"feature", "template", "prompts", "share", "workspace"},
    "technical_support": {"error", "failed", "broken", "bug", "crash", "not working"},
}
INTENT_KEYWORDS = {
    "billing_inquiry": {"invoice", "charge", "payment", "refund", "bill"},
    "data_export_help": {"export", "download", "upload", "csv", "rows"},
    "integration_troubleshooting": {"webhook", "api", "integration", "timeout", "failed"},
    "account_access_help": {"login", "password", "access", "sign-in"},
    "feature_request": {"feature", "template", "prompts", "share"},
    "cancellation_request": {"cancel", "cancellation", "terminate"},
}
NEGATIVE_TERMS = {
    "blocked",
    "broken",
    "charge",
    "delay",
    "failed",
    "issue",
    "problem",
    "stopped",
    "timeout",
    "urgent",
    "unable",
    "wrong",
}
POSITIVE_TERMS = {"appreciate", "excellent", "great", "helpful", "love", "thanks", "thankyou"}
NAME_STOPWORDS = {
    "our",
    "while",
    "please",
    "thank",
    "thanks",
    "hello",
    "after",
    "before",
    "the",
    "can",
    "could",
    "would",
    "this",
    "that",
    "your",
    "we",
    "i",
    "it",
    "my",
    "united",
    "kingdom",
    "united states",
    "new york",
    "san francisco",
    "north america",
    "europe",
    "france",
    "germany",
    "canada",
}
PERSON_TITLE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?)"
    r"(?:\s+([A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)?))?\b"
)
CAPITALIZED_PAIR = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z][a-z]{2,})\b")
DATE_PATTERN = re.compile(
    r"\b(?:"
    r"\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?"
    r")\b",
    re.IGNORECASE,
)
MONEY_PATTERN = re.compile(
    r"(?<![\w])(?:"
    r"[$€£]\s?\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?"
    r"|\b(?:USD|EUR|GBP)\s?\d+(?:,\d{3})*(?:\.\d{1,2})?"
    r"|\d+(?:,\d{3})*(?:\.\d{1,2})?\s?(?:USD|EUR|GBP|dollars?|euros?|pounds?)\b"
    r")",
    re.IGNORECASE,
)


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.casefold())


def _keyword_category(tokens: set[str], mapping: dict[str, set[str]], fallback: str) -> str:
    scores = {
        label: len(tokens.intersection(keywords))
        for label, keywords in mapping.items()
    }
    if not scores or max(scores.values()) == 0:
        return fallback
    return max(scores, key=scores.get)


def classify_ticket_attributes(text: str, priority: str | None = None) -> dict[str, Any]:
    """Assign available ticket tags; priority can be supplied by a trained classifier."""
    words = _tokens(text)
    token_set = set(words)
    category = _keyword_category(token_set, CATEGORY_KEYWORDS, "other")
    intent = _keyword_category(token_set, INTENT_KEYWORDS, "general_support")

    negative = len(token_set.intersection(NEGATIVE_TERMS))
    positive = len(token_set.intersection(POSITIVE_TERMS))
    sentiment = "negative" if negative > positive else "positive" if positive > negative else "neutral"

    question_or_request = bool(
        re.search(r"\b(?:how|where|can|could|would|please|is there|what)\b", text, re.I)
    )
    if token_set.intersection({"cancel", "cancellation", "terminate"}):
        intent = "cancellation_request"
    elif intent == "general_support" and token_set.intersection(
        {"error", "failed", "failure", "broken", "timeout", "problem"}
    ):
        intent = "troubleshooting"
    elif intent == "general_support" and question_or_request:
        intent = "how_to_or_information_request"

    return {
        "category": category,
        "priority": priority,
        "sentiment": sentiment,
        "intent": intent,
        "classification_sources": {
            "category": "keyword_rules",
            "priority": "supervised_model" if priority else "unavailable",
            "sentiment": "keyword_rules",
            "intent": "keyword_rules",
        },
        "labels_without_training_data": ["category", "sentiment", "intent"],
    }


def extract_ticket_entities(text: str) -> dict[str, list[str]]:
    """Extract names, dates, and monetary values; person names are heuristic candidates."""
    base = extract_entities(text)
    names: set[str] = set()
    for match in PERSON_TITLE.finditer(text):
        names.add(" ".join(part for part in match.groups() if part))
    for match in CAPITALIZED_PAIR.finditer(text):
        candidate = " ".join(match.groups())
        if candidate.casefold() not in NAME_STOPWORDS:
            names.add(candidate)
    base.update(
        {
            "names": sorted(names),
            "dates": sorted(set(DATE_PATTERN.findall(text))),
            "monetary_amounts": sorted(set(MONEY_PATTERN.findall(text))),
        }
    )
    return base


def _ticket_text(frame: pd.DataFrame) -> pd.Series:
    required = {"Ticket Subject", "Ticket Text", "Customer Plan", "Priority Hint"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Ticket dataset is missing columns: {', '.join(sorted(missing))}")
    return (
        frame["Ticket Subject"].fillna("").astype(str)
        + " "
        + frame["Ticket Text"].fillna("").astype(str)
        + " Plan: "
        + frame["Customer Plan"].fillna("").astype(str)
    )


def _classification_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    classes: list[str],
) -> dict[str, Any]:
    class_indices = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "macro_roc_auc_ovr": float(
            roc_auc_score(labels, probabilities, labels=class_indices, multi_class="ovr", average="macro")
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=class_indices
        ).tolist(),
        "confusion_matrix_labels": classes,
        "classification_report": classification_report(
            labels,
            predictions,
            labels=class_indices,
            target_names=classes,
            output_dict=True,
            zero_division=0,
        ),
    }


def benchmark_ticket_models(
    tickets: pd.DataFrame,
    *,
    epochs: int = 20,
    batch_size: int = 16,
    seed: int = 42,
    neural_checkpoint: str | Path | None = None,
    transformer_model: str | None = None,
    transformer_checkpoint: str | Path | None = None,
    glove_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compare TF-IDF and custom neural classifiers on the same stratified holdout."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is optional. Install it with: python -m pip install -r requirements-neural.txt"
        ) from exc

    data = tickets.dropna(subset=["Priority Hint"]).copy()
    if len(data) < 16 or data["Priority Hint"].nunique() < 2:
        raise ValueError("At least 16 labeled support tickets and 2 priority classes are required.")
    texts = _ticket_text(data).tolist()
    labels = data["Priority Hint"].astype(str).to_numpy()
    classes = sorted(set(labels))
    class_to_id = {label: index for index, label in enumerate(classes)}
    numeric_labels = np.asarray([class_to_id[label] for label in labels], dtype=np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        np.asarray(texts, dtype=object),
        numeric_labels,
        test_size=0.25,
        random_state=seed,
        stratify=numeric_labels,
    )
    x_neural_train, x_validation, y_neural_train, y_validation = train_test_split(
        x_train,
        y_train,
        test_size=0.2,
        random_state=seed,
        stratify=y_train,
    )

    baseline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=12000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    baseline.fit(x_train.tolist(), y_train)
    baseline_predictions = baseline.predict(x_test.tolist()).astype(int)
    baseline_probabilities = baseline.predict_proba(x_test.tolist())
    baseline_metrics = _classification_metrics(
        y_test,
        baseline_predictions,
        baseline_probabilities,
        classes,
    )

    vocabulary = build_vocabulary(x_neural_train.tolist())
    neural_model, neural_metrics, neural_state = train_torch_classifier(
        x_neural_train.tolist(),
        y_neural_train.tolist(),
        x_validation.tolist(),
        y_validation.tolist(),
        vocabulary=vocabulary,
        classes=classes,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        checkpoint_path=neural_checkpoint,
    )
    neural_predictions, neural_probabilities = predict_torch_classifier(
        neural_model,
        x_test.tolist(),
        vocabulary,
        batch_size=batch_size,
    )
    neural_metrics = _classification_metrics(
        y_test,
        neural_predictions,
        neural_probabilities,
        classes,
    ) | {
        "best_validation_macro_f1": neural_state["best_validation_macro_f1"],
        "epochs_trained": neural_state["epochs_trained"],
        "checkpoint": str(neural_checkpoint) if neural_checkpoint else None,
    }
    majority_id = int(np.bincount(y_test, minlength=len(classes)).argmax())
    majority_predictions = np.full_like(y_test, majority_id)

    result: dict[str, Any] = {
        "task": "supervised ticket priority classification",
        "label_source": "Priority Hint in support-tickets-100.csv",
        "rows": int(len(data)),
        "train_rows": int(len(x_train)),
        "validation_rows": int(len(x_validation)),
        "holdout_rows": int(len(x_test)),
        "classes": classes,
        "holdout_majority_baseline": {
            "class": classes[majority_id],
            "accuracy": float(accuracy_score(y_test, majority_predictions)),
            "macro_f1": float(
                f1_score(y_test, majority_predictions, average="macro", zero_division=0)
            ),
        },
        "models": {
            "tfidf_logistic_regression": baseline_metrics,
            "custom_pytorch_embedding_mlp": neural_metrics,
        },
        "attribute_classification": {
            "category": "keyword-rule estimates; no category labels in supplied data",
            "sentiment": "keyword-rule estimates; no sentiment labels in supplied data",
            "intent": "keyword-rule estimates; no intent labels in supplied data",
        },
        "entity_extraction": "regex-based candidates; person-name matches need human review",
        "usage_warning": (
            "Only 100 priority-labeled rows are supplied; results are exploratory and "
            "must not drive automatic ticket routing."
        ),
    }
    result["embeddings"] = explore_embeddings(
        x_train.tolist(),
        glove_path=glove_path,
    )

    if transformer_model:
        transformer_metrics = fine_tune_transformer(
            x_neural_train.tolist(),
            y_neural_train.tolist(),
            x_validation.tolist(),
            y_validation.tolist(),
            x_test.tolist(),
            y_test.tolist(),
            classes=classes,
            model_name=transformer_model,
            epochs=max(1, min(epochs, 4)),
            batch_size=min(batch_size, 8),
            seed=seed,
            checkpoint_path=transformer_checkpoint,
        )
        result["models"]["transformer"] = transformer_metrics
    return result


def build_vocabulary(
    texts: Sequence[str],
    *,
    max_tokens: int = 25000,
    min_frequency: int = 1,
) -> dict[str, int]:
    counts = Counter(token for text in texts for token in _tokens(text))
    vocabulary = {"<pad>": 0, "<unk>": 1}
    for token, count in counts.most_common(max_tokens - len(vocabulary)):
        if count >= min_frequency:
            vocabulary[token] = len(vocabulary)
    return vocabulary


def train_torch_classifier(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    validation_texts: Sequence[str],
    validation_labels: Sequence[int],
    *,
    vocabulary: dict[str, int],
    classes: Sequence[str],
    epochs: int = 20,
    batch_size: int = 16,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    max_length: int = 160,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is optional. Install it with: python -m pip install -r requirements-neural.txt"
        ) from exc
    if len(train_texts) == 0 or len(validation_texts) == 0:
        raise ValueError("Neural training and validation sets must both contain records.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    class TicketDataset(Dataset):
        def __init__(self, examples: Sequence[str], labels: Sequence[int]):
            self.examples = [
                encode_text(text, vocabulary, max_length)
                for text in examples
            ]
            self.labels = [int(label) for label in labels]

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, index: int):
            return (
                torch.tensor(self.examples[index], dtype=torch.long),
                torch.tensor(self.labels[index], dtype=torch.long),
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_embedding_classifier(
        torch,
        nn,
        vocabulary_size=len(vocabulary),
        class_count=len(classes),
    ).to(device)
    train_loader = DataLoader(
        TicketDataset(train_texts, train_labels),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        TicketDataset(validation_texts, validation_labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_f1 = 0.0
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    patience = 4
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for token_ids, labels_batch in train_loader:
            token_ids, labels_batch = token_ids.to(device), labels_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(token_ids), labels_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        validation_loss, validation_f1 = _evaluate_torch_validation(
            model, validation_loader, criterion, device
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_f1 = validation_f1
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise RuntimeError("Neural classifier did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    checkpoint = {
        "model_type": "TicketEmbeddingClassifier",
        "model_config": {
            "vocabulary_size": len(vocabulary),
            "class_count": len(classes),
            "max_length": max_length,
        },
        "vocabulary": vocabulary,
        "classes": list(classes),
        "model_state_dict": best_state,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
    }
    if checkpoint_path:
        target = Path(checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, target)
    return (
        model,
        {"best_validation_macro_f1": float(best_f1), "epochs_trained": best_epoch},
        {"device": str(device), "best_validation_macro_f1": float(best_f1), "epochs_trained": best_epoch},
    )


def _build_embedding_classifier(
    torch: Any,
    nn: Any,
    *,
    vocabulary_size: int,
    class_count: int,
) -> Any:
    class TicketEmbeddingClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocabulary_size, 96, padding_idx=0)
            self.dropout = nn.Dropout(0.35)
            self.hidden = nn.Linear(96, 64)
            self.output = nn.Linear(64, class_count)

        def forward(self, token_ids):
            embedded = self.embedding(token_ids)
            mask = token_ids.ne(0).unsqueeze(-1)
            pooled = (embedded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return self.output(self.dropout(torch.relu(self.hidden(self.dropout(pooled)))))

    return TicketEmbeddingClassifier()


def load_torch_checkpoint(
    path: str | Path,
    *,
    device: str | None = None,
) -> tuple[Any, dict[str, int], list[str], int]:
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Loading the checkpoint requires PyTorch.") from exc
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(path, map_location=target_device, weights_only=True)
    config = checkpoint["model_config"]
    model = _build_embedding_classifier(
        torch,
        nn,
        vocabulary_size=int(config["vocabulary_size"]),
        class_count=int(config["class_count"]),
    ).to(target_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint["vocabulary"], checkpoint["classes"], int(config["max_length"])


def _evaluate_torch_validation(model: Any, loader: Any, criterion: Any, device: Any) -> tuple[float, float]:
    import torch

    model.eval()
    losses, labels, predictions = [], [], []
    with torch.no_grad():
        for token_ids, batch_labels in loader:
            token_ids, batch_labels = token_ids.to(device), batch_labels.to(device)
            logits = model(token_ids)
            losses.append(float(criterion(logits, batch_labels).item()))
            labels.extend(batch_labels.cpu().numpy().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    return (
        float(np.mean(losses)),
        float(f1_score(labels, predictions, average="macro", zero_division=0)),
    )


def encode_text(text: str, vocabulary: dict[str, int], max_length: int) -> list[int]:
    tokens = _tokens(text)[:max_length]
    ids = [vocabulary.get(token, vocabulary["<unk>"]) for token in tokens]
    return ids + [vocabulary["<pad>"]] * (max_length - len(ids))


def predict_torch_classifier(
    model: Any,
    texts: Sequence[str],
    vocabulary: dict[str, int],
    *,
    batch_size: int = 16,
    max_length: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from torch.utils.data import DataLoader, Dataset

    class PredictionDataset(Dataset):
        def __init__(self):
            self.items = [encode_text(text, vocabulary, max_length) for text in texts]

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return torch.tensor(self.items[index], dtype=torch.long)

    device = next(model.parameters()).device
    loader = DataLoader(PredictionDataset(), batch_size=batch_size, shuffle=False, num_workers=0)
    predictions, probabilities = [], []
    model.eval()
    with torch.no_grad():
        for token_ids in loader:
            logits = model(token_ids.to(device))
            probabilities.extend(torch.softmax(logits, dim=1).cpu().numpy())
            predictions.extend(logits.argmax(dim=1).cpu().numpy())
    return np.asarray(predictions, dtype=np.int64), np.asarray(probabilities)


def fine_tune_transformer(
    train_texts: Sequence[str],
    train_labels: Sequence[int],
    validation_texts: Sequence[str],
    validation_labels: Sequence[int],
    test_texts: Sequence[str],
    test_labels: Sequence[int],
    *,
    classes: Sequence[str],
    model_name: str,
    epochs: int = 2,
    batch_size: int = 8,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
    max_length: int = 192,
) -> dict[str, Any]:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Transformer support is optional. Install it with: "
            "python -m pip install -r requirements-neural.txt"
        ) from exc

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(classes),
        id2label={index: label for index, label in enumerate(classes)},
        label2id={label: index for index, label in enumerate(classes)},
    )
    encoded_train = tokenizer(
        list(train_texts), truncation=True, padding="max_length", max_length=max_length
    )
    encoded_validation = tokenizer(
        list(validation_texts), truncation=True, padding="max_length", max_length=max_length
    )
    encoded_test = tokenizer(
        list(test_texts), truncation=True, padding="max_length", max_length=max_length
    )

    class EncodedDataset(Dataset):
        def __init__(self, encoded: dict[str, list[int]], labels: Sequence[int]):
            self.encoded = encoded
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {
                key: torch.tensor(value[index], dtype=torch.long)
                for key, value in self.encoded.items()
            }
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
            return item

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    train_loader = DataLoader(
        EncodedDataset(encoded_train, train_labels),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        EncodedDataset(encoded_validation, validation_labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        EncodedDataset(encoded_test, test_labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in validation_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                val_losses.append(float(model(**batch).loss.item()))
        mean_val_loss = float(np.mean(val_losses))
        if mean_val_loss < best_loss:
            best_loss, best_epoch = mean_val_loss, epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Transformer fine-tuning did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    labels, predictions, probabilities = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            true_labels = batch.pop("labels").numpy().tolist()
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**batch).logits
            labels.extend(true_labels)
            predictions.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            probabilities.extend(torch.softmax(logits, dim=1).cpu().numpy())
    result = _classification_metrics(
        np.asarray(labels),
        np.asarray(predictions),
        np.asarray(probabilities),
        list(classes),
    )
    result.update(
        {
            "model_name": model_name,
            "best_epoch": best_epoch,
            "best_validation_loss": best_loss,
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        }
    )
    if checkpoint_path:
        target = Path(checkpoint_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(target)
        tokenizer.save_pretrained(target)
    return result


def explore_embeddings(
    training_texts: Sequence[str],
    *,
    glove_path: str | Path | None = None,
    vector_size: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    try:
        import torch
        from torch import nn
    except ImportError:
        report["word2vec"] = {
            "available": False,
            "install": "python -m pip install -r requirements-neural.txt",
        }
    else:
        sentences = [tokens for text in training_texts if (tokens := _tokens(text))]
        counts = Counter(token for sentence in sentences for token in sentence)
        word_to_id = {word: index for index, word in enumerate(counts)}
        pairs = [
            (word_to_id[center], word_to_id[context])
            for sentence in sentences
            for center_index, center in enumerate(sentence)
            for context_index in range(
                max(0, center_index - 2),
                min(len(sentence), center_index + 3),
            )
            if context_index != center_index
            for context in [sentence[context_index]]
        ]
        if pairs:
            torch.manual_seed(seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            input_embeddings = nn.Embedding(len(word_to_id), vector_size).to(device)
            output_embeddings = nn.Embedding(len(word_to_id), vector_size).to(device)
            optimizer = torch.optim.AdamW(
                list(input_embeddings.parameters()) + list(output_embeddings.parameters()),
                lr=0.01,
            )
            positive_weights = torch.tensor(
                [counts[word] ** 0.75 for word in word_to_id],
                dtype=torch.float32,
                device=device,
            )
            positive_weights /= positive_weights.sum()
            pair_tensor = torch.tensor(pairs, dtype=torch.long)
            batch_size = 512
            for _ in range(5):
                order = torch.randperm(len(pair_tensor))
                for indices in order.split(batch_size):
                    batch = pair_tensor[indices].to(device)
                    centers, contexts = batch[:, 0], batch[:, 1]
                    negatives = torch.multinomial(
                        positive_weights,
                        num_samples=len(batch) * 5,
                        replacement=True,
                    ).view(len(batch), 5)
                    center_vectors = input_embeddings(centers)
                    positive_vectors = output_embeddings(contexts)
                    negative_vectors = output_embeddings(negatives)
                    positive_loss = torch.nn.functional.logsigmoid(
                        (center_vectors * positive_vectors).sum(dim=1)
                    )
                    negative_loss = torch.nn.functional.logsigmoid(
                        -(negative_vectors * center_vectors.unsqueeze(1)).sum(dim=2)
                    ).sum(dim=1)
                    loss = -(positive_loss + negative_loss).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
            report["word2vec"] = {
                "available": True,
                "training_sentences": len(sentences),
                "training_pairs": len(pairs),
                "vocabulary_size": len(word_to_id),
                "vector_size": vector_size,
                "algorithm": "Skip-gram with negative sampling",
                "note": "Exploratory vectors trained on training-fold tickets only.",
            }
        else:
            report["word2vec"] = {"available": False, "reason": "No tokenized training text."}

    if glove_path is None:
        report["glove"] = {"available": False, "reason": "No GloVe file was configured."}
    else:
        source = Path(glove_path)
        if not source.is_file():
            raise FileNotFoundError(f"GloVe vector file does not exist: {source}")
        tokens = {token for text in training_texts for token in _tokens(text)}
        vocabulary: set[str] = set()
        vector_size_found = 0
        with source.open("r", encoding="utf-8", errors="replace") as vector_file:
            first_line = vector_file.readline()
            first = first_line.split()
            first_is_header = len(first) == 2 and all(value.isdigit() for value in first)
            lines = vector_file if first_is_header else chain([first_line], vector_file)
            for line in islice(lines, 500000):
                parts = line.rstrip().split()
                if len(parts) < 3:
                    continue
                word = parts[0]
                if not vector_size_found:
                    vector_size_found = len(parts) - 1
                if word in tokens:
                    vocabulary.add(word)
        report["glove"] = {
            "available": True,
            "vector_size": vector_size_found,
            "training_token_coverage": float(len(vocabulary) / max(len(tokens), 1)),
            "matched_tokens": int(len(vocabulary)),
        }
    return report


def save_ticket_model_report(
    tickets: pd.DataFrame,
    output_dir: str | Path,
    **benchmark_options: Any,
) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    options = dict(benchmark_options)
    options.setdefault("neural_checkpoint", output / "priority_neural_checkpoint.pt")
    if options.get("transformer_model"):
        options.setdefault("transformer_checkpoint", output / "transformer_checkpoint")
    report = benchmark_ticket_models(tickets, **options)
    target = output / "ticket_model_benchmark.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
