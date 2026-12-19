# FinSight AI

**AP Payment Exception Investigation & Resolution**

FinSight AI helps an accounts-payable reviewer investigate a possible duplicate or unusual vendor payment: validate the payment snapshot, gather structured and document evidence, explain why a record needs attention, and record a human decision. It is a local research prototype using synthetic demonstration data, not a production financial control or fraud-detection product. Case Review is the only workspace exposed by the application; legacy workspace code and data remain in the repository but are not linked or routed.

See the [project report](PROJECT_REPORT.md) for the architecture, technical stack, model behavior, evaluation results, and limitations.

## Problem and approach

Finance teams need more than a list of unusual payments: they need reliable checks, payment history, supporting policy or invoice evidence, and an auditable human decision. Case Review is the product workflow. It combines deterministic duplicate rules, exploratory AP anomaly triage, semantic retrieval over case PDFs, optional case-scoped natural-language SQL and grounded LLM synthesis, and a human-reviewed case history. Legacy ledger/RBI modules and datasets are retained for existing evaluation artifacts but are not exposed as part of this workflow.

## Capabilities

- A focused React Case Review workspace for the complete AP exception investigation and human-resolution workflow.
- A local FastAPI bridge for AP imports, case management, evidence retrieval, and investigation orchestration.
- Case-specific semantic retrieval over attached PDFs, with local embeddings and source/page citations.
- Optional AP-scoped natural-language SQL, validated by SQLGlot and executed read-only against a temporary copy of the selected batch.
- Legacy financial research, anomaly, and graph modules remain in source control but are not exposed in the application.
- A 10,000-row synthetic AP demo CSV with three known exact duplicate groups, near-match controls, and 50 injected high-amount examples, plus a clearly synthetic AP review-policy PDF. Separate synthetic labels are kept out of the upload schema.
- Reviewer actionability and duplicate-verdict labels, with case resolution-time and reviewed-candidate precision metrics.
- A local review workflow that records assignments, comments and dispositions, and preserves an event history for each case.
- LangGraph orchestration, evidence verification, failure reporting, and execution traces.
- Evaluation code and historical reports retained in the repository; the application exposes only the AP workflow.

## Architecture

```mermaid
flowchart LR
    U[React Case Review] --> API[Local FastAPI bridge]
    API --> AP[AP snapshot import]
    AP --> R[Deterministic duplicate rules]
    AP --> C[Local AP case store]
    C --> G[AP investigation LangGraph]
    PDFCASE[Case invoice, contract, policy PDFs] --> E[Local extraction and MiniLM embeddings]
    E --> VEC[Case-scoped AP Chroma collection]
    G --> R
    G --> M[AP Isolation Forest triage]
    G --> S[Optional AP natural-language SQL]
    G --> V[Case-scoped semantic RAG]
    V --> VEC
    S --> T[Temporary DB: selected batch only]
    T --> Q[SQLGlot validation and read-only executor]
    G --> H[Evidence verification]
    M --> H
    Q --> H
    V --> H
    H --> L[Opt-in grounded LLM summary]
    L --> C
    C --> D[Human reviewer decision and audit history]
    D --> U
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
| React, TypeScript, Vite | Responsive local web interface |
| FastAPI, Uvicorn | Local HTTP bridge to existing Python services |
| Streamlit | Legacy entry point directing users to the AP Case Review application |
| pytest | Deterministic regression and integration tests |

## Agent workflow

The primary Case Review graph fans out to deterministic AP evidence, AP anomaly screening, guarded AP SQL, and case-document retrieval. It verifies those results before an optional LLM synthesis, then stores the report and execution trace for human review. **Live Gemini and OpenAI calls are supported** for case-scoped SQL generation and evidence-grounded summaries. They are optional: configure a provider and select the cloud-LLM option when running an investigation. Without that opt-in, the local checks and document retrieval still work. When enabled, the case question and selected evidence may be sent to the configured provider; SQL execution remains local and read-only. Legacy Financial Assistant code and its ledger/RBI data remain in the repository but are not part of the exposed product.

## Research and data controls

### Document RAG

PDF text is extracted with page numbers, divided into overlapping page-level chunks, embedded locally, and searched in Chroma. Chunks retain their source name and page metadata. Retrieval searches a wider candidate set, reranks using semantic similarity and exact-term overlap, lightly favors a report whose year matches the question, and avoids returning duplicate chunks from the same page. Retrieved text is treated as untrusted input. Generated answers are prompted to be concise, use retrieved excerpts, and cite document/page references; deterministic checks reject invalid citations and unsupported numeric values. These checks do not prove that every nonnumeric sentence is entailed by a cited excerpt. Retrieval quality is still limited, and answer generation is not included in the reported retrieval metrics.

The historical, non-AP retrieval benchmark used four RBI Annual Report chapters. They are not exposed in the application and are not AP case evidence. The GitHub project includes the previously committed 2024–25 Accounts chapter; additional RBI PDFs and the expanded local vector index used by later historical runs are not bundled in this AP-focused update. The evaluation report is retained as a historical result. AP case RAG uses a separate Chroma collection scoped to the selected case's attached invoice, contract, and policy PDFs. It retrieves local MiniLM embeddings with source and page references; the synthetic policy PDF in the demo is illustrative only, not a real company policy.

### Guarded SQL

The Text-to-SQL component supplies the live SQLite schema to the selected provider. The result must pass SQLGlot validation, named-parameter checks, allowlisted table/column/function checks, and read-only SQLite authorization before bounded execution. SQL evaluation uses authored SQL with a mock provider; its scores describe the validator/executor path, not live model-generated SQL accuracy. Amounts from different transaction currencies must not be treated as one converted total.

For AP cases, only the selected snapshot is copied to a temporary SQLite database containing the AP payments table. The existing guarded SQL pipeline generates, validates, and executes a read-only query against that temporary copy; it is removed after the query. Legacy general-finance SQL code and `data/finsight.db` are retained but are not routed from the application.

### Anomaly screening

The Isolation Forest uses features derived from amount, vendor history, date, and transaction categories. The synthetic `is_anomaly` label is excluded from operational features. The labels represent injected high-amount examples only and do not represent confirmed fraud. Its default 0.005 contamination matches the generator's 0.5% injection rate; on the chronological 2026 holdout this yielded precision **0.8846** and recall **0.92** (3 false positives and 2 missed injected cases). This threshold is specific to the synthetic benchmark and must be independently calibrated for other data. Treat results as a screening signal requiring human review.

The retained legacy anomaly-analysis module includes local interpretability details for selected flags. Those fields help inspect unusual records; they are not formal SHAP values, causal explanations, or calibrated risk probabilities. That module is not exposed in the current application.

Case Review also fits a separate Isolation Forest to an uploaded AP snapshot once it contains at least 20 rows. It scores that same snapshot with a fixed 5% contamination setting and exposes the highest-ranked flags as exploratory review signals. Because fitting and scoring use the same upload, this is a demo screen—not a held-out evaluation or a validated production model. The saved legacy model and benchmark metrics belong to the separate synthetic ledger; they are not reused as an AP model.

### Where each workflow gets its data

| Workflow | Data source | What an upload does |
|---|---|---|
| AP duplicate checks | The uploaded AP CSV in `data/finsight_cases.db` | Deterministic matching catches only paid rows equal on normalized vendor, invoice number, invoice date, amount, and currency. |
| AP anomaly screen | The same AP batch in `data/finsight_cases.db` | Fits and scores an Isolation Forest on the uploaded snapshot (minimum 20 rows); exploratory signal only, not validated or calibrated. |
| AP case RAG | Selectable text from PDFs attached to the selected case, embedded locally in a separate AP Chroma collection | Retrieves AP-specific evidence with filename/page citations and filters the vector search to that case's active attachments. |
| AP Text-to-SQL | A temporary SQLite copy of only the case's selected AP batch | Optional natural-language SQL is generated by the configured provider, validated, and run read-only; the temporary database is deleted afterward. |
| AP case LangGraph | The case evidence, AP batch, retrieved pages, and optional guarded SQL result | Coordinates deterministic checks, local anomaly scoring, semantic RAG, optional SQL/LLM synthesis, verification, and the persisted reviewer workflow. |
| Legacy finance research code | The separate synthetic ledger in `data/finsight.db` and RBI documents in `research/documents/` | Retained for reproducibility of existing artifacts; hidden from the current app and separate from AP uploads. |

The included AP CSV contains 10,000 synthetic rows across 200 vendors, with varied dates, payment statuses, currencies, and vendor-specific amount patterns. It includes three exact paid-invoice repeat groups, near-match controls that should not match the exact rule, and 50 injected high-amount examples for exploratory screening. `experiments/ap_demo/ap_payment_snapshot_ground_truth.csv` records those constructed examples separately; do not upload it as payment data. The accompanying policy PDF is also synthetic. These files make the workflow demonstrable; they are not evidence of real-world customer performance.

The AP CSV must use these headers: `payment_id,vendor_id,invoice_number,invoice_date,payment_date,amount,currency,payment_status`. Dates use `YYYY-MM-DD`; amounts must be positive with at most two decimal places; currency is a three-letter code; and status is `PAID`, `PENDING`, or `OVERDUE`. A paid record requires a payment date. Each file is a complete snapshot (maximum 2 MB and 10,000 rows), stored in `data/finsight_cases.db`; it does not overwrite the synthetic payment CSV or the financial SQLite database. Re-uploading byte-identical content reuses the saved import. The current duplicate view checks the most recent snapshot; earlier imports and cases are retained.

The duplicate detector is intentionally deterministic and conservative: it groups only `PAID` rows with the same normalized vendor ID, normalized invoice number, invoice date, amount, and currency. It labels these as possible duplicates, never confirmed fraud, and requires a person to review them. Near-match controls are intentionally not flagged by this exact-match rule.

Cases can include a reviewer actionability label (`actionable`, `not actionable`, or `needs more information`) and, for duplicate candidates, a separate verdict (`confirmed duplicate` or `legitimate payment`). Workflow metrics show case closure rate, average resolution time, actionability among decisive ratings, and candidate precision among reviewer-labeled candidates. Candidate precision uses only reviewed flagged cases; it is not a representative benchmark. Recall is deliberately shown as unavailable because payments the detector did not flag have not been independently labeled. Report-preparation time saved is not estimated without a manual baseline.

Invoice, contract, and policy PDFs can be attached to a case (maximum 5 MB and 100 pages). Selectable text is extracted locally and stored page-by-page in the case database; original PDF bytes are not retained, and scanned image-only PDFs need OCR before upload. AP RAG embeds and searches those excerpts locally and returns source/page citations. If a reviewer enables cloud analysis, the case question is sent for SQL generation and selected case facts, SQL results, and retrieved excerpts may be sent to the configured Gemini/OpenAI provider for summarization. SQL execution stays local and read-only. The LLM has no authority to make the reviewer decision, and its numeric claims and document citations are checked before use.

Download the [10,000-row AP demo CSV](web/public/samples/ap_payment_snapshot.csv) and the [synthetic AP review-policy PDF](web/public/samples/ap_payment_review_policy_demo.pdf) from Case Review. Attach the PDF to a created case to see AP-specific semantic retrieval. Regenerate the payment CSV and its separate synthetic labels with `python src/database/generate_ap_demo.py`.

The separate `data/finsight_cases.db` store keeps a snapshot of evidence and a case event history; creating the same anomaly or duplicate candidate's case again returns the existing case. A reason is required to resolve or dismiss a case. Cases are not fraud determinations. This local prototype has no user accounts, authentication, role permissions, shared assignments, or tenant isolation; the assignee is a review label, not an authenticated user. Do not expose it as a shared production service until an identity provider, authorization model, tenant boundaries, deployment, backup, and retention policies are designed. The existing financial database, predictions, and model artifacts are not modified by this workflow.

### Retained legacy knowledge graph code

The Knowledge Graph module builds a read-only vendor-centered graph from SQLite relationships. It is retained in the repository but has no route in the current application.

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

The AP workflow starts without an API key; local checks and case review remain available. To enable optional generated summaries and SQL, edit the ignored local `.env` file:

```dotenv
FINSIGHT_LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

To select OpenAI instead, set `FINSIGHT_LLM_PROVIDER=openai` and configure `OPENAI_API_KEY`; `OPENAI_MODEL` and `TEXT_TO_SQL_MODEL` are optional. Streamlit secrets are also supported. Configuration priority is process environment, Streamlit secrets, then `.env`. Never commit `.env` or print credential values. Gemini SDK retries are disabled; quota errors return without repeated attempts. Free-tier quotas vary by model and account, and this project does not enable billing.

After configuring a provider, open a case and select **Allow the configured cloud LLM to generate a read-only SQL query and summarize this case** before running the investigation to make live provider calls. The saved offline evaluation does not disable this feature; it simply runs without making provider requests.

### Prepare local data artifacts

The source CSVs and current demo artifacts are included: SQLite database, saved anomaly model and predictions, Chroma index, public RBI PDF, plots, and evaluation reports. If you intentionally remove or regenerate a local artifact, these commands rebuild the relevant pieces:

```powershell
python src/database/load_database.py
```

For the anomaly dashboard and graph's ML agent, build the saved model and predictions:

```powershell
python -m src.ml.anomaly_pipeline --no-plots
```

For document search, the previously committed 2024–25 Accounts chapter is under `research/documents/`. To reproduce the expanded historical four-chapter benchmark, download the other chapters from RBI's official annual-report pages, place them in `research/documents/`, and rebuild the local index:

```powershell
New-Item -ItemType Directory -Force research/documents | Out-Null
python -m src.rag.ingest_documents
```

The embedding model may need to be downloaded once when indexing. Normal dashboard startup does not re-index documents or train the anomaly model.

## Run the React application

Install Node.js 20.19+ (or 22.12+) and the frontend dependencies once:

```powershell
Set-Location .\web
npm ci
```

Start the backend in one terminal from the project root:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Start the React development server in a second terminal:

```powershell
Set-Location .\web
npm run dev
```

Open `http://127.0.0.1:5173`. Vite forwards `/api` requests to the local FastAPI process. Both services bind to loopback; the API is intended for local development, not direct public exposure. The API reads provider settings from the process environment, `.env`, or `.streamlit/secrets.toml`.

The legacy Streamlit entry point displays a notice directing users to the AP Case Review application. It does not expose the retired workspaces:

```powershell
python -m streamlit run app.py
```

Example AP case questions:

- “Has this vendor already been paid for this invoice?”
- “Which attached policy checks apply before approving this payment?”
- “What payment records support this case?”

## Evaluation and tests

The [latest evaluation report](experiments/evaluation/evaluation_20261219T065400915244Z.md) records retrieval quality over a small, manually labeled, multi-document question set; it is not answer-generation accuracy. SQL cases use mocked authored SQL and do not measure live model-generation accuracy. Deterministic agent routing tests cover a handful of scenarios. These results are not production certification.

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

- **Placeholder — AP Case Review:** screenshot not yet captured.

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

- The retained RBI retrieval benchmark is small (11 manually labeled questions across four report chapters); it is not the AP case RAG benchmark.
- The retained knowledge graph is a compact view of existing relational links, not a curated ontology or graph-reasoning system.
- Anomaly interpretability shows measured baselines and feature context; it is not a formal per-feature explanation of the Isolation Forest decision.
- Citation provenance and numeric checks do not establish full semantic entailment of every generated sentence.
- SQL evaluation checks mocked authored queries, not live LLM interpretation quality.
- The anomaly threshold is calibrated to the synthetic 0.5% injection rate; it is not validated for real transaction data, and flags are not fraud determinations.
- The latest evaluation was offline and made no Gemini/OpenAI requests, so it does not report live LLM accuracy, latency, or quota benchmarks. Live provider-backed SQL generation and case summaries are available in the app when configured and explicitly enabled.
- A larger independently labeled document set, more realistic SQL semantic cases, and a separately validated anomaly threshold are needed before making stronger quality claims.
- This is a local portfolio prototype, not a production or regulated-decision system.
