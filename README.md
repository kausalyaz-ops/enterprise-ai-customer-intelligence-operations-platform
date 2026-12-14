# Enterprise AI Customer Intelligence & Operations Platform

A local-first customer intelligence and support operations project. This public
repository contains source code, tests, and setup documentation; it does not
include customer/resume datasets, policy documents, generated reports, databases,
archives, or model checkpoints.

The application can use these local input files when you provide approved copies:

- `leads-100.csv`, `support-tickets-100.csv`, and `customer-support-tickets.csv`
- `archive (1).zip` with the customer workbook inputs
- `Resume Metadata CSV.csv` for the resume metadata endpoints
- Policy documents under `data/documents/policies/` for policy retrieval

These files are intentionally ignored by Git. Do not add real customer, candidate,
or company-confidential information to a public repository. Without the optional
input datasets, dataset-backed analytics and resume metadata are unavailable;
document analysis can still process documents uploaded at runtime.

## What is included

- CSV/XLSX ingestion and dataset summaries.
- Object-oriented CSV, Excel, JSON, and ZIP ingestion in `ingestion/`, schema-aware cleaning, duplicate removal, missing-value handling, and inner/left/outer joins.
- Optional `.env`-configured REST enrichment with request timeouts and explicit HTTP/JSON error reporting.
- Repeatable EDA exports: five labeled Matplotlib charts, grouped numerical aggregations, and Markdown/JSON/CSV summary reports.
- Leakage-aware churn classification from the supplied status/service/demographic tables.
- Snapshot `Total Revenue` regression from operational customer features; direct charge components are excluded from predictors.
- Leakage-safe tuned model comparison: Logistic Regression, Decision Tree, Random Forest, and XGBoost for churn; Linear, Ridge, and Lasso regression for snapshot revenue; grouped K-Means elbow/silhouette diagnostics.
- Customer segmentation using joined service and demographic features.
- Leakage-aware ticket-priority classification: a stratified holdout is scored before refitting the final model on all labeled rows.
- Exploratory lead segmentation using the available company and notes text.
- PDF, DOCX, XLSX, CSV, TXT, MD, and JSON document upload, extraction, TF-IDF/keyword retrieval, optional Qdrant dense retrieval, and source citations.
- PII masking and entity extraction; optional OpenAI-compatible structured document analysis, with prompt-injection-resistant system instructions and configurable per-request token/cost budgets.
- A multi-tool support operations workflow (classify, search evidence, draft reply) that saves nothing until a person approves.
- A bounded ReAct business operations agent with JSON-schema tools, short-term conversation history, SQLite-backed vector memory/audit/approvals, streaming traces, and mock email/CRM actions gated by human approval.
- Optional PostgreSQL/pgvector storage for agent chat history and long-term vector memory, with SQLite fallback; approvals, audit records, and mock writes remain local SQLite.
- A streaming cited-RAG `/chat` endpoint and an optional RAGAS faithfulness evaluation harness that requires a reviewed 20–30 question set and explicit provider-transfer approval.
- FastAPI endpoints protected by `x-api-key`, with per-client rate limiting and optional external REST enrichment using a server-configured URL.
- Focused tests for model training/prediction, segmentation, retrieval citations, and PII masking.
- [Developer setup and technology roadmap](./DEVELOPMENT_SETUP.md) for Python environments, dependencies, VS Code/Pylance, Git/GitHub, Jupyter, ML/NLP, backend, RAG, and cross-platform terminal workflows. The guide labels current, optional, and not-yet-integrated tools.

On the supplied 100-ticket sample, the existing priority baseline holdout accuracy is 16% versus a 32% majority-class baseline. The UI flags this classifier as experimental; do not use its predictions for unsupervised ticket routing until better labels and validation data are available.

## Run on Windows

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
# Generate a project API key:
python -c "import secrets; print(secrets.token_urlsafe(32))"
# Paste the output as API_KEY=... in .env.
streamlit run app.py
```

In another terminal, with the virtual environment activated:

```powershell
uvicorn api:app --reload
```

The API health check is `GET http://127.0.0.1:8000/health`. All other routes require the `x-api-key` header. The API docs are available at `/docs` during local development.

Run tests with:

```powershell
pytest -q
```

Run the ingestion, cleaning, optional REST enrichment, and EDA pipeline directly:

```powershell
python run_eda.py
```

Generate a sample document corpus in `documents/docx/` and `documents/pdf/`:

```powershell
python generate_documents.py
```

These are synthetic boilerplate samples for local development and retrieval testing; they are not approved or authoritative company policies.

By default, the generated summary reports and five charts are saved under `reports/eda/`. The same workflow is available in the Streamlit **Data ingestion & EDA** tab. Supported input files in the input directory are CSV, XLSX/XLS, and JSON; Excel/CSV/JSON files inside `archive (1).zip` are loaded too.

To turn on external lead enrichment, set `ENRICHMENT_API_URL` and, if required, `ENRICHMENT_API_KEY` in `.env`. Configure `ENRICHMENT_ID_COLUMN`, `ENRICHMENT_ID_PARAM`, and `ENRICHMENT_TIMEOUT_SECONDS` for the provider's contract, then rerun the pipeline. Each request failure is reported; the pipeline does not silently substitute empty enrichment values. Use `python run_eda.py --skip-enrichment` to explicitly skip a configured provider.

Run the training-only CV/tuning, untouched holdout comparisons, and K-Means diagnostics:

```powershell
python run_customer_models.py
```

The customer-model comparison is also available from the **Customer models** Streamlit tab. It writes `customer_model_comparison.json`, per-customer segment assignments, CV/holdout tables, and elbow/silhouette plots under `reports/customer_models/`. Churn reports include F1, ROC-AUC, and a labelled confusion matrix; regression reports include MAE, RMSE, and R².

## Support ticket models

Install the optional neural-model dependencies and run the benchmark:

```powershell
python -m pip install -r requirements-neural.txt
python train_ticket_models.py
```

The script compares the same stratified holdout using TF-IDF + Logistic Regression and a custom PyTorch Embedding/MLP trained with `Dataset`/`DataLoader` loops. It writes a CPU-loadable `state_dict` checkpoint and macro-F1, macro ROC-AUC, majority baseline, and labelled confusion matrices to `reports/ticket_models/`. The Word2Vec exploration fits skip-gram vectors on the training partition only. To optionally fine-tune DistilBERT from a local model directory or model id, pass `--transformer-model distilbert-base-uncased`; optionally pass `--glove-path C:\path\to\glove.6B.100d.txt`. Model weights are loaded locally after download; ticket text is not sent to Hugging Face. Keep data local and use an approved source for any pretrained models.

The provided 100-ticket holdout is small: the latest four-epoch run scored macro-F1 0.156 for TF-IDF, 0.185 for the custom PyTorch model, and 0.121 for DistilBERT (25 holdout tickets); majority-class accuracy was 0.320. DistilBERT did **not** outperform TF-IDF. These preliminary results are not production quality; obtain more reviewed labels and evaluate on a representative, larger holdout before routing tickets automatically. See `reports/ticket_models/distilbert_evaluation.json` for the run's confusion matrices and ROC-AUC.

To re-run the benchmark on the supplied 100 labeled tickets with DistilBERT included:

```powershell
python train_ticket_models.py --epochs 4 --transformer-model distilbert-base-uncased
```

The script uses the same fixed stratified holdout for TF-IDF and DistilBERT. The pretrained weights are downloaded from Hugging Face when not cached; ticket text remains local. This small-sample holdout is exploratory, not a robust estimate of production performance.

The supplied tickets have labels only for **priority**. API/UI category, sentiment, and intent are therefore transparent keyword-rule estimates—not supervised model outputs. Entity extraction returns regex-based name candidates, dates, and monetary amounts; review person-name candidates manually. Collect human-reviewed labels for category, sentiment, and intent before training those targets, and gather more priority examples before using predictions for automated routing.

## API examples

```powershell
$headers = @{ "x-api-key" = "your-.env-key" }
Invoke-RestMethod http://127.0.0.1:8000/datasets -Headers $headers
Invoke-RestMethod http://127.0.0.1:8000/models/ticket-metrics -Headers $headers
Invoke-RestMethod http://127.0.0.1:8000/tickets/classify -Method Post -Headers $headers `
  -ContentType "application/json" -Body '{"subject":"Export blocked","text":"The export stopped.","plan":"Pro"}'
```

Upload documents to `POST /documents` as multipart form field `file`, then query `POST /documents/search` or `POST /documents/answer` with JSON such as `{"query":"refund policy","limit":5}`. The answer route returns retrieved evidence excerpts and citations rather than inventing unsupported facts. `POST /documents/analyze` returns local entity extraction by default. To enable LLM analysis, configure `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`; the provider must expose an OpenAI-compatible `/chat/completions` endpoint. Documents and extracted snippets are sent to that provider only when those settings are enabled. PII is masked first; provider output must be JSON with allowed citations and stays within configured token/cost limits.

Document retrieval defaults to local TF-IDF/keyword search. To enable Qdrant, install `requirements-qdrant.txt` and start a local Qdrant server, for example:

```powershell
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Set `RAG_VECTOR_STORE=qdrant` with `QDRANT_URL`, `QDRANT_PORT`, and `COLLECTION_NAME` in `.env`. The first search indexes the current document chunks using the local `sentence-transformers/all-MiniLM-L6-v2` model; vector search is combined with lexical relevance. Qdrant connectivity and collection/vector-size errors are reported explicitly. No document text is sent to an embedding API by this backend.

Customer-model routes include `GET /models/churn-metrics`, `GET /models/revenue-metrics`, `GET /customers/{customer_id}/churn`, `GET /customers/{customer_id}/revenue`, and `GET /customers/segments`.

The requested prediction aliases are available as `POST /predict/churn` with `{"customer_id":"..."}` and `POST /predict/ticket` with ticket `subject`, `text`, and optional `plan`. `POST /search` and `POST /analyze/document` alias the document search and analysis routes.

The ops workflow is `POST /ops/plan`, inspect the proposed reply, then explicitly call `POST /ops/approve/{approval_id}` to save it. Approval expires after 15 minutes and is single-use.

## Autonomous business operations agent

The **Ops agent** tab accepts free-form requests and streams bounded thought/action/observation events (the UI shows concise action rationales, not hidden model reasoning). It supports local sales/customer/ticket queries, hybrid document search, ticket NLP prediction, a server-configured external enrichment fetch, email drafting/sending, CRM updates, and summary reports. The agent stops after at most 15 steps. If `LLM_BASE_URL` and `LLM_API_KEY` are configured, an OpenAI-compatible tool-calling model plans actions; otherwise a local keyword router can run the relevant tools.

Email send and CRM update calls create persistent `pending_action` records. They do not execute until a person approves them in the UI or with `POST /agent/approvals/{action_id}` (alias `POST /agent/approve/{action_id}`) and `{"approved": true}`; approval only writes to the local mock email/CRM tables. Reject using `{"approved": false}`. The API exposes `POST /agent/chat` (alias `POST /agent/run`) as server-sent events, `POST /chat` as streaming cited-RAG answers, `GET /agent/approvals`, and `GET /agent/audit/{session_id}`; all require `x-api-key`. Set `ENRICHMENT_API_URL` only to a trusted server-side provider URL—clients cannot supply an arbitrary fetch URL.

By default, agent messages, vector memories, audit events, pending approvals, and mock operation records are stored in the ignored `business_agent.sqlite3` database (override with `AGENT_DB_PATH`). Set `DATABASE_URL` and install `requirements-postgres.txt` to store agent chat history and vector memories in PostgreSQL/pgvector instead. The database must allow the `vector` extension; if the optional driver or database is unavailable, configured PostgreSQL mode fails explicitly rather than silently falling back. Audit events, approvals, and mock CRM/email writes remain SQLite-backed. Input/output email, phone, sensitive-number, and known customer-name values are masked in model context, memory, audit traces, and displayed tool results. Prompt-injection-like requests and retrieved content are blocked. The LLM token/cost budgets use `AGENT_MAX_TOKENS_PER_RUN` and `AGENT_MAX_COST_USD_PER_RUN`; external fetches also reserve `AGENT_EXTERNAL_CALL_COST_USD` per call. Review `.env.example` and only send data to approved providers.

### Optional RAGAS evaluation

The 30-question CSV is saved at `evaluation/rag_golden.csv` with `question,ground_truth` columns. The 10 policy files supplied are under `data/documents/policies/`; gold answers are not treated as source documents. A local retrieval check finds no result for 2 questions, and a retrieval hit alone does not establish answer correctness. Add approved source documents for uncovered policies before interpreting the metrics.

The v02 script builds `evaluation/evaluation_results.csv` from the local corpus and golden set, then evaluates Faithfulness, Answer Relevancy, Context Precision, and Context Recall:

Configure the provider credentials locally using `.env.example`. The evaluation sends questions, generated answers, retrieved contexts, and ground truths to that provider. Set the transfer-approval flag only after confirming this data sharing is permitted.

```powershell
py -3.12 -m venv "$env:LOCALAPPDATA\venvs\ops-ragas-py312"
& "$env:LOCALAPPDATA\venvs\ops-ragas-py312\Scripts\python.exe" -m pip install -r requirements-ragas.txt
& "$env:LOCALAPPDATA\venvs\ops-ragas-py312\Scripts\python.exe" evaluation\evaluate_ragas_v02.py --prepare-only
# Only after approving transfer of the evaluation data to your configured provider:
$env:RAGAS_ALLOW_PROVIDER_DATA = "true"
& "$env:LOCALAPPDATA\venvs\ops-ragas-py312\Scripts\python.exe" evaluation\evaluate_ragas_v02.py
```

Use `--refresh-results --prepare-only` to rebuild `evaluation/evaluation_results.csv` after changing the policy corpus; the normal run preserves an existing results file.

Set `RAGAS_LLM_MODEL`, `RAGAS_LLM_API_KEY`, and optionally `RAGAS_LLM_BASE_URL` (or their `LLM_*` equivalents) in the local `.env`; `RAGAS_EMBEDDING_MODEL` defaults to `text-embedding-3-small`. The script masks common PII, blocks prompt-injection content, and writes `evaluation/ragas_report.md` plus per-question scores to `evaluation/ragas_detailed_scores.csv`. The reported overall score is the project's unweighted mean of the four metrics, not an official RAGAS metric. Provider transfer is blocked unless explicitly enabled. No score is reported until the run actually succeeds.

On Windows with Python 3.14, installing the optional RAGAS dependency set may require Microsoft C++ Build Tools because an upstream dependency may need compilation. That optional install did not complete in the current environment; the harness and input validation are tested, but an actual RAGAS scoring run is still unverified.

## System architecture, API surface, and acceptance targets

### Current architecture

- **UI and API:** Streamlit is the web UI. FastAPI exposes protected data, model, document, and agent routes; `GET /health` is public, while other routes use `x-api-key` and rate limiting.
- **Data and models:** CSV and archive tables load into local pandas DataFrames. Scikit-learn pipelines support customer churn/revenue models and ticket-priority classification; optional PyTorch/Transformers training is separate.
- **Retrieval and memory:** Uploaded document chunks are held in API process memory. Retrieval uses TF-IDF plus lexical overlap by default, or optional Qdrant dense-plus-lexical search when configured. Agent chat history and vector memories use SQLite by default, or optional PostgreSQL/pgvector when configured. Audit events, pending actions, and mock CRM/email writes remain local SQLite.
- **External providers:** LLM and enrichment calls are optional and use server-side configuration. Email and CRM operations are local mocks, not production integrations.

### Requested endpoint names compared with the current API

| Operation | Current route | Status and behavior |
|---|---|---|
| Service health | `GET /health` | Implemented; public status response. |
| Churn prediction | `POST /predict/churn` | Implemented; accepts a `customer_id` from the supplied customer dataset. |
| Ticket prediction | `POST /predict/ticket` | Implemented as an alias of protected `POST /tickets/classify`. |
| Structured document analysis | `POST /analyze/document` | Implemented as an alias of protected `POST /documents/analyze`; documents must first be uploaded. |
| Top-k document search | `POST /search` | Implemented as an alias of protected `POST /documents/search`; results include relevance scores and citations. Retrieval defaults to TF-IDF/lexical, with optional Qdrant dense retrieval. |
| Streaming cited RAG chat | `POST /chat` | Implemented as SSE over uploaded document chunks; citations and sanitized message history are returned/stored. |
| ReAct agent run | `POST /agent/run` | Implemented as an alias of protected SSE endpoint `POST /agent/chat`. |
| Approval resolution | `POST /agent/approve/{action_id}` | Implemented as an alias of protected `POST /agent/approvals/{action_id}` with `{"approved": true}` or `false`. |

PostgreSQL/pgvector is optional and requires a separately configured live database; its integration is not validated against a live server in the default test suite.

### Acceptance targets and current evidence

| Target | Current status |
|---|---|
| Leakage-free, cross-validated ML/DL pipelines | **Partial.** Customer churn/revenue tuning uses training-only preprocessing and cross-validation; ticket models use a stratified holdout. The deep-learning ticket benchmark is not cross-validated. |
| DistilBERT outperforms TF-IDF | **Not met.** The latest four-epoch run reports macro-F1 of 0.121 for DistilBERT versus 0.156 for TF-IDF on the same 25-ticket holdout. |
| RAGAS faithfulness above 0.85 on 20–30 golden questions | **Inputs partially supplied; score not measured.** 30 Q&A pairs and 10 policy documents are present, but document coverage is incomplete and the RAGAS package/provider are unavailable in this environment. |
| 100% human approval before write/send agent tools | **Met for current mock tools.** Send-email and CRM-update tools create pending actions; tests verify no mock write/send occurs before approval. There are no production write/send connectors. |
| Automated tests for protected API behavior | **Partial.** Protected aliases, cited chat, and representative approval flows have focused coverage; not every protected route is exhaustively tested. |

## Resume and evaluation analysis

The `Resume Metadata CSV.csv` file is a metadata index, not the resume corpus; its referenced PDF files are not included. `GET /resumes/metadata` returns aggregate counts and field names only. To analyze a document, configure `LLM_BASE_URL`, `LLM_API_KEY`, and optionally `RESUME_LLM_MODEL` in `.env`, then provide the actual resume or evaluation as extracted text or a PDF/TXT upload to `POST /resumes/analyze`. The protected multipart route also requires a job description and accepts optional `resume_id`, `temperature` (0–1), and `top_p` (greater than 0 through 1). The file upload limit is 10 MB; resume text and job descriptions are capped at 30,000 and 12,000 characters. For example:

```powershell
$headers = @{ "x-api-key" = "your-.env-key" }
Invoke-RestMethod http://127.0.0.1:8000/resumes/metadata -Headers $headers
curl.exe -X POST http://127.0.0.1:8000/resumes/analyze `
  -H "x-api-key: your-.env-key" `
  -F "job_description=Required: Python data pipelines" `
  -F "file=@C:\path\to\resume.pdf" `
  -F "temperature=0.1" -F "top_p=0.9"
```

The analyzer requests schema-shaped JSON using system instructions and few-shot examples, validates fields and score bounds, and checks quoted evidence against the supplied resume and job description. It redacts candidate names when detected, email, phone, and date of birth before provider transfer by default; `RESUME_LLM_ALLOW_PII=true` disables this protection and should only be used with an approved provider. The API reports provider usage, requires human review, and labels suitability scores advisory-only—not for automated employment decisions. Its rationale is a concise evidence-based summary, not private chain-of-thought. The metadata CSV may be referenced by `resume_id`, but it is not used as evidence for scoring.

Transformer attention projects input tokens into query, key, and value vectors; attention weights represent how strongly each token relates to other tokens, and the weighted values form contextual representations. Standard self-attention compute and memory grow approximately quadratically with sequence length. The analyzer estimates prompt tokens and rejects requests exceeding configured input/output token, context-window, or cost budgets rather than sending unbounded text. Tokenization is model-specific, so the estimate is approximate and should be configured conservatively. Generated claims may still be incomplete or hallucinated; schema validation and source-quote checks reduce, but do not eliminate, that risk. Review the original document and cited evidence before relying on any result.

## Data limitations

The ZIP contains 7,043 customer rows with churn labels and snapshot `Total Revenue`. Churn/revenue tuning holds out customers before all preprocessing and hyperparameter search; revenue is an estimate of the provided snapshot, not a future forecast. Outcome proxy columns (including Churn Score/Reason, Satisfaction Score, CLTV, and direct revenue components) are excluded from their respective target features. The customer source has no actual date field (only constant `Quarter=Q3`), so no date-derived predictors can be learned from the supplied records; date parts are engineered automatically when real date columns are present. The provided files do not include employee records, sales transactions, or the requested 50+ file internal document corpus. Document search accepts an uploaded corpus, but retrieval faithfulness has not been measured against a golden evaluation set because neither a document corpus nor golden questions were supplied. Add representative, permission-cleared documents and 20–30 labeled questions before treating RAG metrics as production evidence. The 100-row leads file is separate from the customer tables. REST enrichment is optional and requires a real provider URL and credentials; no external data is invented or fabricated.

The application keeps analysis local by default. Do not configure an external LLM/enrichment provider with sensitive data unless your organization has approved that transfer. Keep `.env` private; never commit real secrets.
