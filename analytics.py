from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent
LEADS_PATH = ROOT / "leads-100.csv"
TICKETS_PATH = ROOT / "support-tickets-100.csv"
CUSTOMER_SUPPORT_TICKETS_PATH = ROOT / "customer-support-tickets.csv"
ARCHIVE_PATH = ROOT / "archive (1).zip"


def load_datasets() -> dict[str, pd.DataFrame]:
    datasets: dict[str, pd.DataFrame] = {}
    if LEADS_PATH.exists():
        datasets["leads"] = pd.read_csv(LEADS_PATH)
    if TICKETS_PATH.exists():
        datasets["tickets"] = pd.read_csv(TICKETS_PATH)
    if CUSTOMER_SUPPORT_TICKETS_PATH.exists():
        datasets["customer_support_tickets"] = pd.read_csv(CUSTOMER_SUPPORT_TICKETS_PATH)
    if ARCHIVE_PATH.exists():
        with zipfile.ZipFile(ARCHIVE_PATH) as archive:
            for name in archive.namelist():
                if name.lower().endswith(".xlsx"):
                    table = Path(name).stem.lower()
                    datasets[table] = pd.read_excel(
                        io.BytesIO(archive.read(name)), sheet_name=0
                    )
    return datasets


def build_ticket_model(tickets: pd.DataFrame) -> tuple[Pipeline, dict[str, Any]]:
    required = {"Ticket Subject", "Ticket Text", "Customer Plan", "Priority Hint"}
    missing = required.difference(tickets.columns)
    if missing:
        raise ValueError(f"Ticket dataset is missing columns: {', '.join(sorted(missing))}")
    data = tickets.dropna(subset=list(required)).copy()
    if len(data) < 8 or data["Priority Hint"].nunique() < 2:
        raise ValueError("At least 8 labeled tickets and 2 priority classes are required.")

    text = (
        data["Ticket Subject"].astype(str)
        + " "
        + data["Ticket Text"].astype(str)
        + " Plan: "
        + data["Customer Plan"].astype(str)
    )
    labels = data["Priority Hint"].astype(str)
    counts = labels.value_counts()
    stratify = labels if counts.min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        text, labels, test_size=0.25, random_state=42, stratify=stratify
    )
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=12000)),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "holdout_accuracy": float(accuracy_score(y_test, predictions)),
        "holdout_majority_baseline": float(y_test.value_counts(normalize=True).max()),
        "holdout_rows": int(len(y_test)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    model.fit(text, labels)
    return model, metrics


def predict_ticket(model: Pipeline, ticket: dict[str, Any]) -> dict[str, Any]:
    text = (
        f"{ticket.get('Ticket Subject', '')} "
        f"{ticket.get('Ticket Text', '')} "
        f"Plan: {ticket.get('Customer Plan', '')}"
    )
    probabilities = model.predict_proba([text])[0]
    classes = model.named_steps["classifier"].classes_
    order = probabilities.argsort()[::-1]
    return {
        "priority": str(classes[order[0]]),
        "confidence": float(probabilities[order[0]]),
        "alternatives": [
            {"priority": str(classes[i]), "confidence": float(probabilities[i])}
            for i in order[1:3]
        ],
    }


def segment_leads(leads: pd.DataFrame, clusters: int = 4) -> pd.DataFrame:
    required = {"Company", "Notes"}
    missing = required.difference(leads.columns)
    if missing:
        raise ValueError(f"Lead dataset is missing columns: {', '.join(sorted(missing))}")
    if len(leads) < clusters:
        raise ValueError("There are fewer leads than requested segments.")
    text = (
        leads["Company"].fillna("").astype(str)
        + " "
        + leads["Notes"].fillna("").astype(str)
    )
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    features = vectorizer.fit_transform(text)
    labels = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit_predict(features)
    result = leads[["Company"]].copy()
    result["Segment"] = labels + 1
    return result


def mask_pii(text: str) -> str:
    text = re.sub(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", "[EMAIL]", text, flags=re.I)
    return re.sub(r"(?<!\w)(?:\+?\d[\d().\s-]{7,}\d)(?!\w)", "[PHONE]", text)


def extract_entities(text: str) -> dict[str, list[str]]:
    emails = sorted(set(re.findall(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, re.I)))
    urls = sorted(set(re.findall(r"https?://[^\s,;]+", text, re.I)))
    amounts = sorted(set(re.findall(r"(?<!\w)(?:[$€£]\s?\d[\d,.]*|\d[\d,.]*\s?(?:USD|EUR|GBP))", text, re.I)))
    references = sorted(set(re.findall(r"\b(?:ticket|case|order|invoice)[\s:#-]*[A-Z0-9-]{4,}\b", text, re.I)))
    return {"emails": emails, "urls": urls, "amounts": amounts, "references": references}


def read_document(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".json"}:
        return content.decode("utf-8-sig", errors="replace")
    if suffix == ".csv":
        return pd.read_csv(io.BytesIO(content)).to_csv(index=False)
    if suffix == ".xlsx":
        return pd.read_excel(io.BytesIO(content)).to_csv(index=False)
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from docx import Document

        document = Document(io.BytesIO(content))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        tables = [
            " | ".join(cell.text for cell in row.cells)
            for table in document.tables
            for row in table.rows
        ]
        return "\n".join(paragraphs + tables)
    raise ValueError(f"Unsupported document type: {suffix or '(no extension)'}")


def chunk_document(filename: str, text: str, size: int = 900) -> list[dict[str, str]]:
    words = text.split()
    return [
        {
            "source": filename,
            "chunk_id": str(index + 1),
            "text": " ".join(words[start : start + size]),
        }
        for index, start in enumerate(range(0, len(words), size))
        if words[start : start + size]
    ]


def _search_documents_local(
    chunks: list[dict[str, str]], query: str, limit: int = 5
) -> list[dict[str, Any]]:
    if not chunks or not query.strip():
        return []
    documents = [chunk["text"] for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform(documents + [query])
        semantic = (matrix[-1] @ matrix[:-1].T).toarray()[0]
    except ValueError as exc:
        if "empty vocabulary" not in str(exc).lower():
            raise
        semantic = np.zeros(len(documents))
    terms = set(re.findall(r"\w+", query.lower())).difference(ENGLISH_STOP_WORDS)
    if not terms:
        return []
    lexical = np.asarray([
        len(terms.intersection(set(re.findall(r"\w+", document.lower()))))
        / max(len(terms), 1)
        for document in documents
    ])
    scores = 0.75 * semantic + 0.25 * lexical
    ranked = scores.argsort()[::-1][:limit]
    return [
        {
            "citation": f"{chunks[i]['source']} (chunk {chunks[i].get('chunk_id', str(i + 1))})",
            "text": chunks[i]["text"],
            "score": float(scores[i]),
        }
        for i in ranked
        if scores[i] > 0
    ]


def search_documents(
    chunks: list[dict[str, str]], query: str, limit: int = 5
) -> list[dict[str, Any]]:
    backend = os.getenv("RAG_VECTOR_STORE", "local").strip().casefold()
    if backend in {"local", "tfidf"}:
        return _search_documents_local(chunks, query, limit)
    if backend == "qdrant":
        from qdrant_store import search_qdrant_documents

        return search_qdrant_documents(chunks, query, limit)
    raise ValueError(f"Unsupported RAG_VECTOR_STORE backend: {backend!r}")


def customer_table(datasets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    required = {"services", "demographics", "status"}
    missing = required.difference(datasets)
    if missing:
        raise ValueError(f"Customer datasets are missing: {', '.join(sorted(missing))}")
    services = datasets["services"]
    demographics = datasets["demographics"]
    status = datasets["status"]
    for name, frame in (("services", services), ("demographics", demographics), ("status", status)):
        if "Customer ID" not in frame.columns:
            raise ValueError(f"{name} dataset is missing Customer ID.")
    table = services.drop(columns=["Count"], errors="ignore").merge(
        demographics.drop(columns=["Count"], errors="ignore"),
        on="Customer ID",
        how="left",
        validate="one_to_one",
    )
    status_columns = [
        column
        for column in ("Customer ID", "Churn Label", "Satisfaction Score")
        if column in status.columns
    ]
    return table.merge(
        status[status_columns],
        on="Customer ID",
        how="left",
        validate="one_to_one",
    )


def _preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
    categorical = [column for column in features.columns if column not in numeric]
    return ColumnTransformer(
        [
            ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def _model_features(table: pd.DataFrame, target: str) -> pd.DataFrame:
    excluded = {
        "Customer ID", "Service ID", "Status ID", "Count", "Quarter",
        "Churn Label", "Customer Status", "Churn Value", "Churn Score",
        "Churn Reason", "CLTV",
    }
    if target == "Churn Label":
        excluded.update(
            {
                "Total Charges", "Total Revenue", "Total Refunds",
                "Total Extra Data Charges", "Total Long Distance Charges",
                "Satisfaction Score",
            }
        )
    elif target == "Total Revenue":
        excluded.update(
            {
                "Total Charges", "Total Refunds", "Total Extra Data Charges",
                "Total Long Distance Charges", "Total Revenue",
            }
        )
    else:
        excluded.add(target)
    features = table.drop(columns=[column for column in excluded if column in table.columns])
    return features.loc[:, features.nunique(dropna=False) > 1]


def build_churn_model(
    datasets: dict[str, pd.DataFrame],
) -> tuple[Pipeline, dict[str, Any], list[str]]:
    table = customer_table(datasets)
    if "Churn Label" not in table.columns:
        raise ValueError("Status dataset must include Churn Label.")
    table = table.dropna(subset=["Churn Label"]).copy()
    labels = table["Churn Label"].astype(str)
    features = _model_features(table, "Churn Label")
    if len(table) < 20 or labels.nunique() != 2:
        raise ValueError("At least 20 customer rows and both churn labels are required.")
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = Pipeline(
        [
            ("preprocess", _preprocessor(features)),
            ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced")),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    positive_index = list(model.named_steps["classifier"].classes_).index("Yes")
    probabilities = model.predict_proba(x_test)[:, positive_index]
    metrics = {
        "holdout_rows": int(len(y_test)),
        "holdout_accuracy": float(accuracy_score(y_test, predictions)),
        "holdout_roc_auc": float(roc_auc_score((y_test == "Yes").astype(int), probabilities)),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "excluded_leakage_fields": [
            "Churn Value", "Churn Score", "Churn Reason", "Customer Status",
            "Satisfaction Score", "CLTV", "Total Revenue", "Total Charges",
            "Total Refunds", "Total Extra Data Charges", "Total Long Distance Charges",
        ],
    }
    model.fit(features, labels)
    return model, metrics, features.columns.tolist()


def predict_churn(model: Pipeline, row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    features = pd.DataFrame([row]).drop(
        columns=[
            "Customer ID", "Service ID", "Status ID", "Count", "Quarter",
            "Churn Label", "Customer Status", "Churn Value", "Churn Score",
            "Churn Reason", "CLTV", "Total Charges", "Total Revenue",
            "Total Refunds", "Total Extra Data Charges", "Total Long Distance Charges",
        ],
        errors="ignore",
    )
    expected = list(model.feature_names_in_)
    features = features.reindex(columns=expected)
    yes_index = list(model.named_steps["classifier"].classes_).index("Yes")
    probability = float(model.predict_proba(features)[0, yes_index])
    return {"churn_probability": probability, "risk_band": "High" if probability >= 0.66 else "Medium" if probability >= 0.33 else "Low"}


def build_revenue_model(
    datasets: dict[str, pd.DataFrame],
) -> tuple[Pipeline, dict[str, Any], list[str]]:
    table = customer_table(datasets).dropna(subset=["Total Revenue"]).copy()
    features = _model_features(table, "Total Revenue")
    target = pd.to_numeric(table["Total Revenue"], errors="coerce")
    valid = target.notna() & np.isfinite(target)
    features, target = features.loc[valid], target.loc[valid]
    if len(features) < 20:
        raise ValueError("At least 20 customer rows with Total Revenue are required.")
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42
    )
    model = Pipeline(
        [
            ("preprocess", _preprocessor(features)),
            ("regressor", RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=1)),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "holdout_rows": int(len(y_test)),
        "holdout_mae": float(mean_absolute_error(y_test, predictions)),
        "holdout_r2": float(r2_score(y_test, predictions)),
        "target": "snapshot Total Revenue (not future revenue)",
        "excluded_leakage_fields": [
            "Churn Label", "Customer Status", "Churn Value", "Churn Score",
            "Churn Reason", "CLTV", "Total Charges", "Total Refunds",
            "Total Extra Data Charges", "Total Long Distance Charges",
        ],
    }
    model.fit(features, target)
    return model, metrics, features.columns.tolist()


def predict_revenue(model: Pipeline, row: pd.Series | dict[str, Any]) -> float:
    features = pd.DataFrame([row]).drop(
        columns=[
            "Customer ID", "Service ID", "Status ID", "Count", "Quarter",
            "Churn Label", "Customer Status", "Churn Value", "Churn Score",
            "Churn Reason", "CLTV", "Total Charges", "Total Revenue",
            "Total Refunds", "Total Extra Data Charges", "Total Long Distance Charges",
        ],
        errors="ignore",
    )
    return float(model.predict(features.reindex(columns=list(model.feature_names_in_)))[0])


def segment_customers(datasets: dict[str, pd.DataFrame], clusters: int = 5) -> pd.DataFrame:
    table = customer_table(datasets)
    features = _model_features(table, "Total Revenue")
    if len(features) < clusters:
        raise ValueError("There are fewer customers than requested segments.")
    transformed = _preprocessor(features).fit_transform(features)
    labels = KMeans(n_clusters=clusters, random_state=42, n_init=10).fit_predict(transformed)
    return pd.DataFrame({"Customer ID": table["Customer ID"], "Segment": labels + 1})
