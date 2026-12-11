# Developer Setup & Technology Roadmap

This guide covers a practical development workflow and staged technology roadmap for this Python project. It includes Windows setup and equivalent Linux/macOS commands. The roadmap distinguishes technologies used by the project from optional or not-yet-integrated items.

## 1. Python and the project

Use Python 3.10 or newer. The source uses Python 3.10 type syntax. Check the interpreter that will run the project:

```powershell
python --version
```

The project uses Python modules and functions, type annotations, exceptions, and pandas DataFrames. Start with the existing code:

- `analytics.py` loads and analyzes the CSV and Excel data.
- `ingestion/` contains reusable modules for reading, cleaning, and merging data.
- `app.py` is the Streamlit UI; `api.py` defines the FastAPI service.
- `tests/` contains pytest regression tests.

Prefer running project commands from the workspace root, beside `app.py` and `requirements.txt`.

## 2. Create an isolated environment

A virtual environment keeps this project's packages separate from system Python and other projects.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

If PowerShell activation is unavailable, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### Conda alternative

Use either conda or `venv` for a project environment; avoid mixing package managers unnecessarily:

```bash
conda create -n customer-intelligence python=3.11
conda activate customer-intelligence
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` includes the project dependencies and pytest. Use `python -m pip` so pip targets the same interpreter as `python`. Pylance reads dependency declarations to help resolve imports, but installing packages into the selected environment is still a separate step.

## 3. Configure local environment variables

Copy the example file and edit the local copy:

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

Set a unique `API_KEY` before starting the API. Optional model and enrichment integrations are configured with the `LLM_*` and `ENRICHMENT_*` variables in `.env.example`. `DATABASE_URL` is optional and selects PostgreSQL/pgvector for agent chat history and vector memory; blank uses SQLite. Keep `.env` private; it is ignored by Git. Never put secrets in source code, notebooks, commits, or GitHub issues.

## 4. Run and test the project

Run the Streamlit app:

```powershell
streamlit run app.py
```

Run the FastAPI service in a second terminal:

```powershell
uvicorn api:app --reload
```

Run tests and common data workflows:

```powershell
python -m pytest -q
python run_eda.py
python run_customer_models.py
```

Use `python -m pytest` rather than running a test file as a Python script; pytest discovers and executes the test functions.

## 5. VS Code, Python, Pylance, and debugging

1. Open the project root folder in VS Code.
2. Install Microsoft's **Python** and **Pylance** extensions.
3. Use **Python: Select Interpreter** and choose this project's `.venv` (Windows: `.venv\Scripts\python.exe`; Linux/macOS: `.venv/bin/python`).
4. Open **View → Problems** to review Pylance diagnostics. If imports look unresolved, first check that Pylance is using the same interpreter where the requirements were installed.
5. Set a breakpoint by clicking beside a line number, then use **Run and Debug** to step through a script, inspect variables, and examine the call stack.

The terminal's activated environment does not automatically change the interpreter selected by the VS Code Python extension. The selected interpreter controls which installed packages and Python version Pylance analyzes. See the [VS Code Python environments guide](https://code.visualstudio.com/docs/python/environments), [Python debugging guide](https://code.visualstudio.com/docs/python/debugging), and [Pylance extension](https://marketplace.visualstudio.com/items?itemName=ms-python.vscode-pylance).

## 6. Optional Jupyter notebooks and `%timeit`

This project does not require Jupyter for its normal workflows. To experiment in a notebook, install Jupyter into the active environment and select the `.venv` kernel in VS Code or Jupyter:

```powershell
python -m pip install jupyter ipykernel
python -m jupyter lab
```

In a notebook, `%timeit` measures one expression over repeated runs:

```python
%timeit sum(range(1000))
```

Use `%%timeit` at the start of a cell to measure the whole cell. Benchmark representative data and compare equivalent work; notebook timings can vary with machine load and environment.

## 7. Git and GitHub workflow

If working in a Git checkout, create a focused branch, inspect changes, and run tests before committing:

```bash
git status
git switch -c docs/developer-setup
git diff --check
python -m pytest -q
git add DEVELOPMENT_SETUP.md README.md
git commit -m "docs: add developer setup guide"
```

Review `git diff` before staging. Confirm `.env`, credentials, local databases, model files, and generated reports are not included. Push the branch to your GitHub remote and open a pull request for review; do not upload private customer data or secrets.

## 8. Terminal command notes

Use the activated environment's Python for the same commands across platforms:

| Task | Windows PowerShell | Linux/macOS |
|---|---|---|
| Activate venv | `.\.venv\Scripts\Activate.ps1` | `source .venv/bin/activate` |
| Install dependencies | `python -m pip install -r requirements-dev.txt` | `python -m pip install -r requirements-dev.txt` |
| Run tests | `python -m pytest -q` | `python -m pytest -q` |
| Start UI | `streamlit run app.py` | `streamlit run app.py` |
| Start API | `uvicorn api:app --reload` | `uvicorn api:app --reload` |

If a command works in the terminal but imports fail in the editor, compare the terminal's `python -c "import sys; print(sys.executable)"` with the interpreter selected in VS Code, then select the correct environment and recheck diagnostics.

## 9. Staged data and ML roadmap

### Stage A — Python, environments, and tooling

Complete sections 1–8 first: Python modules and types, isolated environments, pip requirements, `.env` configuration, Git/GitHub, VS Code/Pylance/debugging, terminal workflows, and optional Jupyter timing with `%timeit`.

### Stage B — Data engineering and classical machine learning

**Already used in this project:**

- `json`, `httpx`, NumPy, pandas, and Matplotlib for data handling, provider calls, and reports. The project uses `httpx` rather than the `requests` package.
- Scikit-learn `Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, and `StandardScaler` for preprocessing.
- `LogisticRegression`, `LinearRegression`, `Ridge`, `Lasso`, decision trees, random forests, and `KMeans` for classification, regression, and segmentation.
- `GridSearchCV` and train/validation/holdout evaluation in `customer_modeling.py`; XGBoost classifiers are included in the model comparisons.

Explore these in `analytics.py`, `customer_modeling.py`, `ingestion/`, and `run_customer_models.py`. The project does **not** currently use `KNNImputer`, `MinMaxScaler`, `LabelEncoder`, `OrdinalEncoder`, or `RandomizedSearchCV`. Treat these as alternatives to learn and compare, not as installed or active project features. For practice, compare one preprocessing or search strategy on the same held-out split and report the metric change before adopting it.

### Stage C — Deep learning, NLP, and LLMs

**Already used or optionally explored:**

- The baseline ticket model uses TF-IDF and logistic regression.
- The optional `requirements-neural.txt` installs PyTorch and Transformers. The custom PyTorch classifier uses `nn.Module`, `Dataset`, `DataLoader`, and `AdamW`.
- The embedding exploration trains a small Word2Vec-style skip-gram model with negative sampling. A GloVe text file can optionally be read to measure training-token coverage; it is not downloaded by the project.
- A Hugging Face model can optionally be selected with `train_ticket_models.py --transformer-model ...`. The implementation uses `AutoTokenizer` and `AutoModelForSequenceClassification` with explicit training loops, not the Hugging Face `Trainer` API. Model downloads should use approved sources.
- Optional LLM requests use `httpx` against a server-configured OpenAI-compatible chat-completions endpoint. This project does not use `AsyncOpenAI`, Anthropic/Claude, Gemini, Llama provider SDKs, or `text-embedding-3-small`. Token estimates are approximate; `tiktoken` and `tenacity` are not current dependencies.

Try the neural benchmark only after the classical baseline and split strategy are understood:

```powershell
python -m pip install -r requirements-neural.txt
python train_ticket_models.py
```

The supplied ticket set is small and the README documents its weak holdout results. Treat the models as experiments, not automated decision-makers. The listed optimizers `SGD` and plain `Adam` are not currently used; the neural training code uses `AdamW`.

### Stage D — Backend, databases, RAG, and UI

**Already used or optionally integrated in this project:**

- FastAPI, Pydantic, `Depends`, `HTTPException`, `StreamingResponse`, and FastAPI `TestClient`, with pytest for regression tests.
- SQLite stores agent memory by default, audit events, pending approvals, and mock CRM/email actions. Optional PostgreSQL/pgvector stores agent chat history and long-term vector memory when `DATABASE_URL` is configured; audit/approval/mock records stay in SQLite. Sales/customer data queries currently read local pandas datasets; there is no production sales database.
- Document retrieval uses project-local chunking, TF-IDF similarity, and lexical overlap. Agent long-term memory uses fixed-width `HashingVectorizer` vectors persisted in SQLite or PostgreSQL/pgvector.
- `evaluation/evaluate_ragas_v02.py` is an optional four-metric RAGAS harness. The supplied 30-question set is in `evaluation/rag_golden.csv`, and policy documents are in `data/documents/policies/`. Add approved source material for policy questions not covered by those documents. Provider transfer is blocked unless `RAGAS_ALLOW_PROVIDER_DATA=true`.
- On Windows with Python 3.14, an upstream RAGAS dependency may need Microsoft C++ Build Tools; use a compatible Python environment or install the required compiler if optional dependency installation fails.
- Streamlit provides the frontend. The project does not currently have a React or custom HTML/JavaScript frontend.

The project does **not** currently use Qdrant, `sentence-transformers` (`all-MiniLM-L6-v2`), `RecursiveCharacterTextSplitter`, BM25, or cross-encoder reranking. These are possible future learning extensions, not current requirements. Before adding one, choose the storage/retrieval design, update dependency manifests deliberately, keep data local unless transfer is approved, and create a small labeled retrieval evaluation set.

The API currently has async route handlers but no explicit `asyncio` orchestration or configured CORS middleware. Add CORS only when a separate browser frontend needs cross-origin access, and restrict allowed origins to the intended UI.

### Suggested progression

1. Run the existing EDA and inspect the input schemas and cleaning reports.
2. Trace one customer model pipeline from feature selection through preprocessing, search, holdout metrics, and prediction.
3. Compare classical alternatives on a fixed holdout and add a focused regression test for any behavior change.
4. Run the optional ticket neural benchmark and compare its holdout results with the TF-IDF baseline.
5. Exercise the FastAPI routes and streaming agent with `TestClient`; verify that write/send operations remain approval-gated.
6. Add new vector stores, embedding models, rerankers, or UI frameworks only as explicit extensions with their own dependencies and evaluation.
