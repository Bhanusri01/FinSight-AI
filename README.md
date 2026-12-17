# FinSight AI

**Agentic Financial Research & Intelligence Platform**

FinSight AI is a local portfolio project for exploring how retrieval, guarded database queries, anomaly screening, and agent orchestration can support financial research. It uses reproducible synthetic ledger data and a public Reserve Bank of India (RBI) report. It is a research prototype, not a financial decision or fraud-detection product.

## Problem and approach

Financial questions often need evidence from more than one source: structured ledger records, public financial documents, or unusual transaction patterns. FinSight brings those sources behind a Streamlit interface, keeps SQL execution read-only, attaches document/page references to retrieved evidence, and marks anomaly output as a signal for review.

## Capabilities

- Eight Streamlit workspaces: Overview, AI Research Assistant, Document Research, SQL Analysis, Anomaly Detection, Agent Activity, Evaluation, and Knowledge Graph.
- Page-aware PDF ingestion, MiniLM embeddings, persisted Chroma search, and optional Gemini or OpenAI answer generation.
- Natural-language SQL generation followed by SQLGlot policy validation and bounded, read-only SQLite execution.
- A saved Isolation Forest pipeline with transaction explanations and an explicitly chronological holdout evaluation.
- A read-only financial knowledge graph mapping vendors to ledger categories, transaction groups, and payment states.
- Anomaly interpretability details showing observed baselines and score context without claiming causal feature attribution.
- LangGraph routing, specialist agents, evidence verification, failure reporting, and execution traces.
- Deterministic and mocked evaluation for retrieval, SQL execution, graph behavior, model diagnostics, and safety checks.

## Architecture

```mermaid
flowchart LR
    U[Streamlit workspaces] --> G[LangGraph router]
    G --> D[Document agent]
    G --> S[SQL agent]
    G --> M[Anomaly agent]
    U --> KG[Knowledge graph view]
    KG --> DB
    D --> R[RAG retriever and answer pipeline]
    R --> C[Chroma vector index]
    R --> L[Shared Gemini or OpenAI provider]
    S --> L
    S --> V[SQLGlot validation]
    V --> X[Read-only SQLite executor]
    X --> DB[(Synthetic financial database)]
    M --> ML[Saved Isolation Forest]
    DB --> ML
    ML --> IE[Observed feature evidence]
    D --> Q[Evidence verification]
    X --> Q
    ML --> Q
    Q --> A[Deterministic response formatter]
    A --> U
    PDF[Public RBI report] --> I[PDF extraction and page-aware chunking]
    I --> E[MiniLM embeddings]
    E --> C
    CSV[Synthetic CSV source data] --> DB
```

### Technology choices

| Technology | Role in this project |
|---|---|
| Python, Pandas, NumPy | Data generation, transformation, and analysis |
| SQLite, SQLAlchemy | Local relational store for synthetic financial records |
| SQLGlot | Parse and validate generated SQL before execution |
| Sentence Transformers (`all-MiniLM-L6-v2`) | Local text embeddings for document retrieval |
| ChromaDB | Persistent vector index for page-aware document chunks |
| Gemini / OpenAI SDKs | Optional LLM provider adapters for routing, RAG, and SQL generation |
| LangGraph | Conditional and parallel specialist-agent orchestration |
| Scikit-learn | Isolation Forest anomaly scoring and evaluation |
| Streamlit | Local interactive application |
| pytest | Deterministic regression and integration tests |

## Agent workflow

The router selects the document, SQL, and/or anomaly agent. Selected agents run as independent LangGraph nodes and their outputs are checked before the deterministic response formatter summarizes them. Missing provider credentials or provider failures retain deterministic routing and safe local behavior. The final response includes the component evidence and limitations; it does not synthesize database facts through a second LLM call.

## Research and data controls

### Document RAG

PDF text is extracted with page numbers, divided into overlapping page-level chunks, embedded locally, and searched in Chroma. Chunks retain their source name and page metadata. Retrieved text is treated as untrusted input. Generated answers are prompted to use retrieved excerpts and cite document/page references; deterministic checks reject invalid citations and unsupported numeric values. These checks do not prove that every nonnumeric sentence is entailed by a cited excerpt. Retrieval quality is limited and answer generation is not included in the reported retrieval metrics.

The included document is the RBI's **“The Reserve Bank’s Accounts for 2024–25”** chapter from its [official Annual Report page](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx?Id=1442). The public source PDF is included for a reproducible demo; the existing index contains 104 chunks from it. You can download the same chapter from RBI and save it as `research/documents/RBI_Annual_Report_2024-25_Accounts.pdf` before reindexing. The source chapter is approximately 422 KB.

### Guarded SQL

The Text-to-SQL component supplies the live SQLite schema to the selected provider. The result must pass SQLGlot validation, named-parameter checks, allowlisted table/column/function checks, and read-only SQLite authorization before bounded execution. SQL evaluation uses authored SQL with a mock provider; its scores describe the validator/executor path, not live model-generated SQL accuracy. Amounts from different transaction currencies must not be treated as one converted total.

### Anomaly screening

The Isolation Forest uses features derived from amount, vendor history, date, and transaction categories. The synthetic `is_anomaly` label is excluded from operational features. The labels represent injected high-amount examples only and do not represent confirmed fraud. On the chronological 2026 holdout, reported precision is **0.0149** and recall is **1.00**; the current threshold flags many normal transactions. Treat results as a broad screening signal requiring human review.

The anomaly page includes a local interpretability panel for selected flags. It shows the observed amount, vendor training median, amount-to-median ratio, robust vendor/global deviations, and saved model score context. These fields help reviewers inspect unusual records; they are not formal SHAP values, causal explanations, or calibrated risk probabilities.

### Financial knowledge graph

The Knowledge Graph workspace builds a read-only vendor-centered graph from SQLite relationships: vendor-to-category, vendor-to-transaction aggregates (kept separate by type, currency, and status), and vendor-to-payment-status aggregates. It displays observed counts and sums from existing records. It does not infer hidden relationships, causal links, or facts beyond the ledger.

### Synthetic financial dataset

The CSVs in `data/raw/` are generated synthetic data only:

| Dataset | Records | Purpose |
|---|---:|---|
| `vendors.csv` | 100 | Synthetic vendor descriptors and terms |
| `transactions.csv` | 10,000 | Synthetic inflow/outflow transactions, including 50 injected high-amount anomaly labels |
| `payments.csv` | 2,000 | Synthetic invoices and payment states |
| `cash_balances.csv` | 24 | Monthly balances from January 2025 through December 2026 |

No real company/client ledger data is required. Amounts are synthetic dataset units and are not suitable for actual financial reporting.

## Installation — Windows PowerShell

From the project root:

```powershell
if (-not (Test-Path .\venv)) { py -3.12 -m venv venv }
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

If the project environment already exists, reuse it instead of recreating it. If PowerShell blocks activation, use `.env\Scripts\python.exe` in place of `python`.

### Optional provider configuration

The application starts without an API key; local pages and database tools remain available. To enable generated answers, edit the ignored local `.env` file:

```dotenv
FINSIGHT_LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

To select OpenAI instead, set `FINSIGHT_LLM_PROVIDER=openai` and configure `OPENAI_API_KEY`; `OPENAI_MODEL` and `TEXT_TO_SQL_MODEL` are optional. Streamlit secrets are also supported. Configuration priority is process environment, Streamlit secrets, then `.env`. Never commit `.env` or print credential values. Gemini SDK retries are disabled; quota errors return without repeated attempts. Free-tier quotas vary by model and account, and this project does not enable billing.

### Prepare local data artifacts

The source CSVs and current demo artifacts are included: SQLite database, saved anomaly model and predictions, Chroma index, public RBI PDF, plots, and evaluation reports. If you intentionally remove or regenerate a local artifact, these commands rebuild the relevant pieces:

```powershell
python src/database/load_database.py
```

For the anomaly dashboard and graph's ML agent, build the saved model and predictions:

```powershell
python -m src.ml.anomaly_pipeline --no-plots
```

For document search, download the RBI accounts chapter from the official page linked above, create `research/documents/` if needed, save the expected filename there, and index it:

```powershell
New-Item -ItemType Directory -Force research/documents | Out-Null
python -m src.rag.ingest_documents
```

The embedding model may need to be downloaded once when indexing. Normal dashboard startup does not re-index documents or train the anomaly model.

## Run the application

```powershell
python -m streamlit run app.py
```

Example questions:

- “Show the top 5 vendors by payment amount.”
- “What does the RBI annual report say about expenditure?”
- “Find unusual transactions.”
- “Explain the cash position using ledger results and document evidence.”

## Evaluation and tests

The latest saved evaluation report records RAG Precision@5 **0.20**, Recall@5 **0.60**, and MRR **0.50** over six labeled questions. It is a retrieval evaluation, not answer-generation accuracy. The 11 SQL cases use mocked authored SQL; deterministic agent routing tests use five scenarios. The saved model's 2026 chronological holdout metrics and class imbalance are reported in the latest [evaluation report](experiments/evaluation/evaluation_20261217T031456266974Z.md). These results are not production certification.

Run tests with an isolated, project-local temporary directory (and remove only that unique directory afterward):

```powershell
$env:FINSIGHT_RUN_LIVE_LLM = '0'
$root = (Resolve-Path -LiteralPath '.').Path
$base = Join-Path $root ('.pytest-tmp-' + [guid]::NewGuid().ToString('N'))
$code = 1
try {
    & .\venv\Scripts\python.exe -m pytest -q --basetemp $base
    $code = $LASTEXITCODE
} finally {
    if (Test-Path -LiteralPath $base) {
        $path = (Resolve-Path -LiteralPath $base).Path
        if ($path.StartsWith($root.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
}
exit $code
```

Check installed dependency consistency with `python -m pip check`. Database validation is read-only:

```powershell
python src/database/validate_database.py
```

The offline evaluation runner writes a new timestamped report. To run it without network model lookup, set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OMP_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` first:

```powershell
python -m src.evaluation.run_evaluation --k 5
```

Live API checks are excluded from ordinary pytest runs. They require **both** `$env:FINSIGHT_RUN_LIVE_LLM='1'` and the explicit `--run-live-llm` option; they can consume provider quota and are not part of the mocked suite.

## Screenshots

- **Placeholder — Overview:** screenshot not yet captured.
- **Placeholder — AI Research Assistant:** screenshot not yet captured.
- **Placeholder — Document Research:** screenshot not yet captured.
- **Placeholder — SQL Analysis:** screenshot not yet captured.
- **Placeholder — Anomaly Detection:** screenshot not yet captured.
- **Placeholder — Agent Activity:** screenshot not yet captured.
- **Placeholder — Evaluation:** screenshot not yet captured.

The plots under `experiments/anomaly_detection/` are model-analysis charts, not UI screenshots.

## GitHub upload guide

Recommended source-controlled content:

- `app.py`, `src/`, and `tests/`
- `requirements.txt`, `.gitignore`, and `.env.example`
- This README and the component READMEs
- The four synthetic source CSVs under `data/raw/`
- Current SQLite database, saved anomaly model and predictions, Chroma index, public RBI PDF, anomaly plots, and evaluation reports

`.gitignore` excludes `.env`, Streamlit secrets, virtual environments, Python/pytest caches, and temporary test directories. Review the staged file list before future uploads; `.gitignore` does not remove files that were already committed.

## Limitations and next steps

- Only one small RBI document and a six-question retrieval relevance set are included; retrieval misses some labeled questions.
- The knowledge graph is a compact view of existing relational links, not a curated ontology or graph-reasoning system.
- Anomaly interpretability shows measured baselines and feature context; it is not a formal per-feature explanation of the Isolation Forest decision.
- Citation provenance and numeric checks do not establish full semantic entailment of every generated sentence.
- SQL evaluation checks mocked authored queries, not live LLM interpretation quality.
- The anomaly model has poor holdout precision and flags are not fraud determinations.
- No live Gemini/OpenAI performance or quota benchmark is included.
- A larger independently labeled document set, more realistic SQL semantic cases, and a separately validated anomaly threshold are needed before making stronger quality claims.
- This is a local portfolio prototype, not a production or regulated-decision system.
