from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))

from business_agent import BusinessOpsAgent
from analytics import (
    build_churn_model,
    build_revenue_model,
    build_ticket_model,
    chunk_document,
    customer_table,
    extract_entities,
    load_datasets,
    predict_churn,
    predict_revenue,
    predict_ticket,
    read_document,
    search_documents,
    segment_customers,
    segment_leads,
)
from ingestion import ExploratoryAnalyzer
from customer_modeling import save_customer_model_report
from run_eda import load_and_clean
from ticket_intelligence import classify_ticket_attributes, extract_ticket_entities
from ticket_intelligence import save_ticket_model_report

st.set_page_config(page_title="Customer & Support Intelligence", page_icon="📊", layout="wide")
st.title("Customer & Support Intelligence")
st.caption("Local-first analytics, ticket triage, document search, and human-approved operations.")


@st.cache_resource
def get_business_ops_agent() -> BusinessOpsAgent:
    agent_data = load_datasets()
    try:
        agent_ticket_model, _ = build_ticket_model(agent_data["tickets"])
    except (KeyError, ValueError):
        agent_ticket_model = None
    return BusinessOpsAgent(agent_data, agent_ticket_model)


def _stream_answer(text: str):
    for token in text.split(" "):
        yield token + " "


@st.cache_resource
def train_customer_models():
    current_data = load_datasets()
    return (
        build_churn_model(current_data),
        build_revenue_model(current_data),
    )


data = load_datasets()

if not data:
    st.error("No supported datasets found. Keep the provided CSVs and Excel archive beside app.py.")
    st.stop()

tabs = st.tabs(
    [
        "Overview",
        "Data ingestion & EDA",
        "Customer models",
        "Ticket model",
        "Lead segments",
        "Document search",
        "Ops agent",
    ]
)

with tabs[0]:
    st.subheader("Available data")
    summary = pd.DataFrame(
        [{"Dataset": name, "Rows": len(frame), "Columns": len(frame.columns)} for name, frame in data.items()]
    )
    st.dataframe(summary, width="stretch", hide_index=True)
    if "tickets" in data:
        counts = data["tickets"]["Priority Hint"].value_counts().rename_axis("Priority").reset_index(name="Tickets")
        st.subheader("Support ticket priorities")
        st.bar_chart(counts.set_index("Priority"))
    if "leads" in data and "Company" in data["leads"]:
        st.metric("Leads", len(data["leads"]))
    st.info("Customer Status.xlsx and Services.xlsx provide churn labels and snapshot Total Revenue.")
    with st.expander("Preview a dataset"):
        selected = st.selectbox("Dataset", list(data))
        st.dataframe(data[selected].head(20), width="stretch", hide_index=True)

with tabs[1]:
    st.subheader("Data ingestion, cleaning & exploratory analytics")
    st.write(
        "Load project CSV, Excel/ZIP, and JSON datasets; clean missing values and duplicates; "
        "merge customer tables; export labelled Matplotlib charts and summary reports."
    )
    if st.button("Run ingestion and EDA", key="run-project-eda"):
        try:
            with st.spinner("Loading, cleaning, joining, and charting datasets..."):
                eda_datasets, cleaning_reports = load_and_clean(Path(__file__).resolve().parent)
                eda_output = Path(__file__).resolve().parent / "reports" / "eda"
                st.session_state.eda_report = ExploratoryAnalyzer(eda_datasets).create_report(
                    eda_output,
                    cleaning_reports=cleaning_reports,
                )
                st.session_state.eda_output = str(eda_output)
        except (ValueError, OSError) as exc:
            st.error(f"Could not complete ingestion and EDA: {exc}")
        else:
            st.success("EDA summary and visualizations exported successfully.")
    if st.session_state.get("eda_report"):
        eda_report = st.session_state.eda_report
        st.metric("Joined customer records", eda_report["customer_table_rows"])
        st.write("**Input datasets**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Dataset": name, **summary}
                    for name, summary in eda_report["dataset_summary"].items()
                ]
            ),
            width="stretch",
            hide_index=True,
        )
        st.write("**Dataset joins**")
        st.json(eda_report["joins"])
        st.write("**Numerical aggregations**")
        st.json(eda_report["aggregations"])
        for chart in eda_report["visualizations"]:
            st.image(
                str(Path(st.session_state.eda_output) / chart["file"]),
                caption=chart["title"],
                width="stretch",
            )
        report_path = Path(st.session_state.eda_output) / "exploratory_summary.md"
        st.download_button(
            "Download exploratory summary",
            data=report_path.read_text(encoding="utf-8"),
            file_name="exploratory_summary.md",
            mime="text/markdown",
        )

with tabs[2]:
    st.subheader("Customer churn and revenue")
    try:
        (churn_model, churn_metrics, _), (revenue_model, revenue_metrics, _) = train_customer_models()
        customer_data = customer_table(data)
    except ValueError as exc:
        st.error(f"Could not train customer models: {exc}")
    else:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Churn classifier")
            st.metric("Holdout ROC-AUC", f"{churn_metrics['holdout_roc_auc']:.3f}")
            st.metric("Holdout accuracy", f"{churn_metrics['holdout_accuracy']:.1%}")
            st.caption(
                f"Leakage-free stratified holdout ({churn_metrics['holdout_rows']} rows); "
                "Churn Score, reason, CLTV and revenue fields are excluded."
            )
        with right:
            st.markdown("#### Snapshot revenue estimator")
            st.metric("Holdout MAE", f"${revenue_metrics['holdout_mae']:,.2f}")
            st.metric("Holdout R²", f"{revenue_metrics['holdout_r2']:.3f}")
            st.caption(
                "Estimates the provided snapshot Total Revenue, not future revenue. "
                "Direct charge components are excluded from model features."
            )
        customer_ids = customer_data["Customer ID"].astype(str).tolist()
        selected_customer = st.selectbox("Customer ID", customer_ids, key="customer-model-id")
        row = customer_data.loc[
            customer_data["Customer ID"].astype(str) == selected_customer
        ].iloc[0]
        churn_prediction = predict_churn(churn_model, row)
        revenue_prediction = predict_revenue(revenue_model, row)
        left, right = st.columns(2)
        left.metric(
            "Estimated churn probability",
            f"{churn_prediction['churn_probability']:.1%}",
            churn_prediction["risk_band"] + " risk",
        )
        right.metric(
            "Estimated snapshot revenue",
            f"${revenue_prediction:,.2f}",
            f"actual ${row['Total Revenue']:,.2f}",
        )
        if st.button("Build customer segments"):
            customer_segments = segment_customers(data, clusters=5)
            st.dataframe(
                customer_segments["Segment"].value_counts().sort_index().rename("Customers"),
                width="stretch",
            )
        st.divider()
        st.markdown("#### Tuned model comparison and segmentation evaluation")
        if st.button("Tune churn/revenue models and evaluate clusters", key="run-customer-model-suite"):
            try:
                with st.spinner(
                    "Running training-only cross-validation and held-out evaluation..."
                ):
                    model_output = Path(__file__).resolve().parent / "reports" / "customer_models"
                    st.session_state.customer_model_report = save_customer_model_report(
                        data,
                        model_output,
                    )
                    st.session_state.customer_model_output = str(model_output)
            except (ValueError, ImportError, OSError) as exc:
                st.error(f"Could not complete the model comparison: {exc}")
        if st.session_state.get("customer_model_report"):
            model_report = st.session_state.customer_model_report
            churn_rows = [
                {"Model": name, **metrics}
                for name, metrics in model_report["churn"]["models"].items()
            ]
            revenue_rows = [
                {"Model": name, **metrics}
                for name, metrics in model_report["revenue"]["models"].items()
            ]
            st.markdown("##### Churn model holdout results")
            st.dataframe(
                pd.DataFrame(churn_rows)[
                    ["Model", "cv_f1", "holdout_f1", "holdout_roc_auc", "confusion_matrix"]
                ],
                width="stretch",
                hide_index=True,
            )
            st.markdown("##### Revenue model holdout results")
            st.dataframe(
                pd.DataFrame(revenue_rows)[
                    ["Model", "cv_mae", "holdout_mae", "holdout_rmse", "holdout_r2"]
                ],
                width="stretch",
                hide_index=True,
            )
            st.markdown("##### K-Means elbow and silhouette diagnostics")
            for chart_name in ("segmentation_elbow.png", "segmentation_silhouette.png"):
                st.image(
                    str(Path(st.session_state.customer_model_output) / chart_name),
                    caption=chart_name.replace("_", " ").replace(".png", "").title(),
                    width="stretch",
                )
            st.caption(
                "The source has no date column, so the pipeline records no date features; "
                "date features are generated automatically if a future dataset supplies parseable dates."
            )
            st.download_button(
                "Download model comparison JSON",
                data=(
                    Path(st.session_state.customer_model_output)
                    / "customer_model_comparison.json"
                ).read_text(encoding="utf-8"),
                file_name="customer_model_comparison.json",
                mime="application/json",
            )
            st.download_button(
                "Download model comparison summary",
                data=(
                    Path(st.session_state.customer_model_output)
                    / "customer_model_comparison.md"
                ).read_text(encoding="utf-8"),
                file_name="customer_model_comparison.md",
                mime="text/markdown",
            )

with tabs[3]:
    st.subheader("Support priority classification")
    if "tickets" not in data:
        st.warning("No support ticket dataset was found.")
    else:
        if st.button("Benchmark TF-IDF and PyTorch models", key="run-ticket-benchmark"):
            try:
                with st.spinner("Training baseline and neural models on the same holdout..."):
                    ticket_output = Path(__file__).resolve().parent / "reports" / "ticket_models"
                    st.session_state.ticket_benchmark = save_ticket_model_report(
                        data["tickets"],
                        ticket_output,
                    )
                    st.session_state.ticket_output = str(ticket_output)
            except (RuntimeError, ValueError, ImportError, OSError) as exc:
                st.error(f"Could not run ticket model benchmark: {exc}")
        if st.session_state.get("ticket_benchmark"):
            benchmark = st.session_state.ticket_benchmark
            st.warning(benchmark["usage_warning"])
            st.write("**Holdout majority-class baseline**")
            st.json(benchmark["holdout_majority_baseline"])
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Model": name,
                            "Accuracy": metrics["accuracy"],
                            "Macro-F1": metrics["macro_f1"],
                            "Macro ROC-AUC": metrics["macro_roc_auc_ovr"],
                            "Confusion matrix": metrics["confusion_matrix"],
                        }
                        for name, metrics in benchmark["models"].items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
            st.write("**Word2Vec/GloVe exploration**")
            st.json(benchmark["embeddings"])
            st.download_button(
                "Download ticket model benchmark",
                data=(
                    Path(st.session_state.ticket_output)
                    / "ticket_model_benchmark.json"
                ).read_text(encoding="utf-8"),
                file_name="ticket_model_benchmark.json",
                mime="application/json",
            )
        try:
            model, metrics = build_ticket_model(data["tickets"])
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.metric("Holdout accuracy", f"{metrics['holdout_accuracy']:.1%}")
            st.metric("Majority-class baseline", f"{metrics['holdout_majority_baseline']:.1%}")
            if metrics["holdout_accuracy"] < metrics["holdout_majority_baseline"]:
                st.warning(
                    "This ticket model is below the majority-class baseline on the holdout set. "
                    "Treat results as experimental and collect more reliable priority labels."
                )
            st.caption(
                f"Evaluated on {metrics['holdout_rows']} stratified holdout tickets. "
                "The model is refit on all rows only after holdout evaluation."
            )
            st.json(metrics["classification_report"])
            st.markdown("#### Classify a ticket")
            with st.form("ticket-classification"):
                plan = st.selectbox(
                    "Customer plan",
                    sorted(data["tickets"]["Customer Plan"].dropna().astype(str).unique()),
                )
                subject = st.text_input("Ticket subject")
                ticket_text = st.text_area("Ticket text")
                classify = st.form_submit_button("Predict priority")
            if classify:
                prediction = predict_ticket(
                    model,
                    {"Ticket Subject": subject, "Ticket Text": ticket_text, "Customer Plan": plan},
                )
                st.success(
                    f"Suggested priority: {prediction['priority']} "
                    f"(model confidence {prediction['confidence']:.0%})"
                )
                st.json(
                    {
                        **classify_ticket_attributes(
                            f"{subject}\n{ticket_text}",
                            priority=prediction["priority"],
                        ),
                        "entities": extract_ticket_entities(f"{subject}\n{ticket_text}"),
                    }
                )
                st.caption("Review the suggestion before acting; confidence is not a guarantee.")

with tabs[4]:
    st.subheader("Lead segmentation")
    if "leads" not in data:
        st.warning("No lead dataset was found.")
    else:
        try:
            segmented = segment_leads(data["leads"], clusters=4)
        except ValueError as exc:
            st.error(str(exc))
        else:
            counts = segmented["Segment"].value_counts().sort_index()
            st.bar_chart(counts)
            st.caption("Unsupervised segments use Company and Notes text; they are exploratory, not customer value scores.")
            st.dataframe(segmented, width="stretch", hide_index=True)

with tabs[5]:
    st.subheader("Upload documents for cited search")
    st.caption("Supported: PDF, DOCX, XLSX, CSV, TXT, MD, JSON. Per-file limit: 10 MB.")
    files = st.file_uploader(
        "Select documents",
        type=["pdf", "docx", "xlsx", "csv", "txt", "md", "json"],
        accept_multiple_files=True,
    )
    if "doc_chunks" not in st.session_state:
        st.session_state.doc_chunks = []
        st.session_state.doc_fingerprints = set()
    if files:
        for file in files:
            content = file.getvalue()
            if file.size > 10 * 1024 * 1024:
                st.error(f"{file.name}: file exceeds the 10 MB limit.")
                continue
            fingerprint = (file.name, hashlib.sha256(content).hexdigest())
            if fingerprint in st.session_state.doc_fingerprints:
                continue
            try:
                text = read_document(file.name, content)
                chunks = chunk_document(file.name, text)
            except (ValueError, UnicodeError, OSError, BadZipFile, pd.errors.ParserError, ImportError) as exc:
                st.error(f"{file.name}: {exc}")
                continue
            st.session_state.doc_chunks.extend(chunks)
            st.session_state.doc_fingerprints.add(fingerprint)
        st.success(f"{len(st.session_state.doc_chunks)} searchable chunks are loaded in this session.")
    if st.session_state.doc_chunks:
        query = st.text_input("Ask a question")
        if st.button("Search documents") and query.strip():
            matches = search_documents(st.session_state.doc_chunks, query, limit=5)
            st.session_state.last_matches = matches
            if not matches:
                st.info("No matching evidence found.")
            for item in matches:
                st.markdown(f"**[{item['citation']}]** · relevance {item['score']:.2f}")
                st.write(item["text"])
        if st.session_state.get("last_matches"):
            matches = st.session_state.last_matches
            st.markdown("#### Extracted entities from retrieved evidence")
            st.json(extract_entities("\n".join(item["text"] for item in matches)))
            st.caption(
                "Answers are evidence excerpts with source citations (not free-form LLM answers). "
                "PII is masked before optional LLM analysis in the API."
            )

with tabs[6]:
    st.subheader("Autonomous business operations agent")
    st.write(
        "A bounded tool-using agent for local sales/support data, document search, predictions, "
        "configured external enrichment, email drafts, CRM proposals, and summaries."
    )
    st.caption(
        "Write/send actions pause for human approval. Inputs and outputs are screened for PII "
        "and prompt injection; UI traces show action rationales, not hidden model reasoning."
    )
    if "agent_session_id" not in st.session_state:
        st.session_state.agent_session_id = uuid.uuid4().hex
    if "agent_chat_history" not in st.session_state:
        st.session_state.agent_chat_history = []

    for entry in st.session_state.agent_chat_history:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            if entry["role"] == "assistant" and entry.get("events"):
                with st.expander("Execution trace"):
                    for event in entry["events"]:
                        if event["type"] in {"thought", "action", "observation", "approval_required", "error"}:
                            st.write(event)

    if "tickets" in data:
        with st.expander("Analyze a supplied support ticket"):
            ticket_ids = data["tickets"]["Ticket ID"].astype(str).tolist()
            selected_ticket_id = st.selectbox("Ticket", ticket_ids, key="agent-ticket-selection")
            ticket_row = data["tickets"].loc[
                data["tickets"]["Ticket ID"].astype(str) == selected_ticket_id
            ].iloc[0]
            if st.button("Analyze selected ticket", key="agent-analyze-ticket"):
                st.session_state.agent_next_prompt = (
                    f"Classify ticket {selected_ticket_id}. "
                    f"Subject: {ticket_row['Ticket Subject']}. "
                    f"Text: {ticket_row['Ticket Text']}. "
                    f"Customer plan: {ticket_row['Customer Plan']}."
                )

    prompt = st.chat_input("Ask the operations agent to investigate or prepare an action")
    prompt = prompt or st.session_state.pop("agent_next_prompt", None)
    if prompt:
        st.session_state.agent_chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            trace_events: list[dict[str, Any]] = []
            answer = "The agent did not produce a response."
            agent = get_business_ops_agent()
            try:
                with st.status("Running bounded agent steps...", expanded=True) as progress:
                    for event in agent.run(
                        prompt,
                        st.session_state.agent_session_id,
                        st.session_state.get("doc_chunks", []),
                    ):
                        trace_events.append(event)
                        if event["type"] == "thought":
                            progress.write(f"Step {event['step']}: {event['text']}")
                        elif event["type"] == "action":
                            progress.write(f"Action: `{event['tool']}`")
                        elif event["type"] == "observation":
                            progress.write(f"Observation: {event['text'][:500]}")
                        elif event["type"] == "approval_required":
                            progress.write(f"Paused for approval: `{event['action_type']}`")
                        elif event["type"] == "error":
                            progress.write(f"Step stopped: {event['message']}")
                        elif event["type"] == "done":
                            answer = event["answer"]
                    progress.update(label="Agent run complete", state="complete")
            except (ValueError, OSError, RuntimeError) as exc:
                answer = f"Agent could not complete the request: {exc}"
                st.error(answer)
            st.write_stream(_stream_answer(answer))
        st.session_state.agent_chat_history.append(
            {"role": "assistant", "content": answer, "events": trace_events}
        )

    try:
        agent = get_business_ops_agent()
        pending_actions = agent.pending_actions(st.session_state.agent_session_id)
    except (OSError, RuntimeError) as exc:
        st.error(f"Could not load approval queue: {exc}")
        pending_actions = []
    if pending_actions:
        st.markdown("#### Pending human approvals")
        for pending in pending_actions:
            with st.container(border=True):
                st.write(f"**{pending['action_type']}** · `{pending['action_id']}`")
                st.json(pending["payload"])
                approve_col, reject_col = st.columns(2)
                if approve_col.button("Approve", key=f"agent-approve-{pending['action_id']}"):
                    try:
                        result = agent.resolve_action(pending["action_id"], approve=True)
                    except (KeyError, ValueError, OSError) as exc:
                        st.error(f"Could not approve action: {exc}")
                    else:
                        st.success(f"Approved mock action: {result['action_type']}")
                        st.rerun()
                if reject_col.button("Reject", key=f"agent-reject-{pending['action_id']}"):
                    try:
                        agent.resolve_action(pending["action_id"], approve=False)
                    except (KeyError, ValueError, OSError) as exc:
                        st.error(f"Could not reject action: {exc}")
                    else:
                        st.info("Action rejected; no mock write/send was performed.")
                        st.rerun()

with st.sidebar:
    st.header("API")
    st.code("uvicorn api:app --reload", language="powershell")
    st.caption("API routes require x-api-key. Configure API_KEY in .env before use.")
    st.caption("Current session is local; uploaded documents are not persisted by the UI.")
