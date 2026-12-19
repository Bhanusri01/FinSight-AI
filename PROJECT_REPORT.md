# FinSight AI — Project Report

**Project:** Accounts-Payable Payment Exception Investigation and Resolution
**Report date:** 20 December 2026
**Project status:** Local research prototype; synthetic-data demonstration
**Primary user:** Accounts-payable reviewer

## 1. Executive summary

FinSight AI is a local accounts-payable (AP) case-review application. It helps a reviewer investigate a possible repeat payment or an unusual payment by assembling structured payment evidence, optional invoice or policy-document passages, and a review history in one case. It combines exact deterministic duplicate rules, exploratory Isolation Forest screening, case-scoped document retrieval, guarded natural-language-to-SQL, optional LLM synthesis, and LangGraph orchestration. A human reviewer remains responsible for the final disposition.

The application currently exposes **Case Review as its only workspace**. Older financial-research, RBI-document, and general-ledger modules and their artifacts remain in the repository, but are not part of this AP workflow.

This is a prototype, not a production financial control, fraud detector, or regulated decision system. Its AP data is synthetic, and its AP anomaly screen has no validated real-world precision or recall.

## 2. Problem and intended use

AP teams need to investigate payment exceptions with enough context to make a reviewable decision. A payment that looks unusual is not necessarily wrong, and an exact match is not automatically fraud: installments, corrections, or legitimate reissues can resemble exceptions.

The project is designed to:

1. Validate and import a payment snapshot without modifying the separate legacy financial database.
2. Reliably flag exact repeats among paid invoices using deterministic rules.
3. Rank unusual records for investigation without declaring them fraudulent.
4. Retrieve relevant evidence from PDFs attached to the case.
5. Answer optional questions about the selected payment snapshot using validated, read-only SQL.
6. Produce an evidence-oriented summary when a configured LLM is explicitly enabled.
7. Preserve the evidence, investigation output, and human reviewer’s resolution.

## 3. End-to-end workflow

### 3.1 Import and validate

The reviewer uploads a complete AP CSV snapshot. The accepted columns are:

`payment_id, vendor_id, invoice_number, invoice_date, payment_date, amount, currency, payment_status`

The importer validates the exact schema, unique payment IDs, ISO-formatted dates, positive two-decimal amounts, three-letter currencies, and payment statuses (`PAID`, `PENDING`, or `OVERDUE`). A paid record must include a payment date. A snapshot is limited to 2 MB and 10,000 data rows.

Imports are stored separately in `data/finsight_cases.db`. Identical file contents are idempotent; different uploads are retained as separate snapshots. The active duplicate view operates on the latest snapshot unless a specific batch is selected.

### 3.2 Deterministic duplicate check

The importer identifies possible duplicate groups among `PAID` rows only. It normalizes vendor IDs and invoice numbers, then requires an exact match on:

- normalized vendor ID;
- normalized invoice number;
- invoice date;
- amount; and
- currency.

Payment IDs and payment dates can differ. The rule is deliberately conservative: near matches are not classified as exact duplicates. The result is a **possible duplicate** for human review, not a confirmed fraud finding.

### 3.3 Exploratory anomaly screen

For snapshots with at least 20 rows, the AP anomaly service fits an Isolation Forest on features from that uploaded snapshot and scores those same rows. It returns a small ranked list of review signals. The result is explicitly described as exploratory; it is not a calibrated probability or a held-out performance estimate.

### 3.4 Case evidence and optional tools

The reviewer can open a duplicate or anomaly candidate as a case, attach selectable-text PDFs, and ask an investigation question. The case graph runs:

- deterministic AP evidence collection;
- AP anomaly screening, when a batch is linked;
- case-scoped retrieval from attached PDFs; and
- optional SQL generation and execution if cloud analysis is enabled.

Evidence verification records missing-document, insufficient-data, retrieval, and partial-execution warnings. The optional LLM then summarizes the supplied evidence; it does not make the decision. The generated investigation and execution trace are saved to the case.

### 3.5 Human resolution

The reviewer can assign and update a case, add comments, record whether a candidate was actionable, and record a duplicate verdict where relevant. Case events retain a local history. Dashboard workflow metrics are descriptive: candidate precision is based only on reviewed flagged cases, and recall is unavailable because unflagged payments have not been independently labeled.

## 4. Architecture and technical stack

```text
Reviewer
  |
React + TypeScript Case Review UI
  |
Local FastAPI API
  +-- AP CSV validation/import --> SQLite case store
  +-- Exact duplicate rules
  +-- AP Isolation Forest screen
  +-- Case PDFs --> local text extraction --> local embeddings / Chroma
  +-- Optional NL-to-SQL --> SQLGlot validation --> read-only SQLite copy
  +-- LangGraph evidence agents --> verification --> optional LLM summary
  |
Saved case report, trace, reviewer updates, and event history
```

| Layer | Technologies | Role |
|---|---|---|
| User interface | React 19, TypeScript, Vite, React Router, Recharts, Lucide | Single-workspace Case Review interface, uploads, review queue, evidence, and workflow status |
| API | Python, FastAPI, Uvicorn, Pydantic | Local HTTP endpoints for payment imports, cases, documents, investigations, and metrics |
| AP persistence | SQLite | Separate local AP snapshot, case, document-text, investigation, and event records |
| Data and features | Pandas, NumPy | Payment snapshot handling and numerical feature engineering |
| Anomaly screening | scikit-learn Isolation Forest | Unsupervised ranking of unusual records |
| Orchestration | LangGraph | Parallel evidence branches followed by verification, synthesis, and report assembly |
| Document processing | pypdf | Page-by-page extraction of selectable PDF text |
| Embeddings and retrieval | Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB | Local dense-vector retrieval with source, page, and document metadata |
| SQL safety | SQLGlot, SQLite read-only authorizer | Parse, validate, bound, and execute generated read-only queries |
| Optional language models | Google Gemini SDK, OpenAI SDK | Optional SQL generation and evidence-summary generation |
| Testing and lint | pytest, Oxlint, TypeScript compiler | Automated Python tests and frontend checks |

`SQLAlchemy`, Streamlit, and additional financial-data modules remain in the repository for the retained legacy work. They are not required for the currently exposed React AP workflow.

## 5. How the models and AI components work

### 5.1 AP deterministic duplicate rules

This is **not a trained model**. It compares normalized fields and applies the exact-match rule described above. This makes the duplicate result repeatable and explainable. Its limitation is intentional: it does not infer that two slightly different invoices are duplicates.

### 5.2 AP Isolation Forest

The AP screen uses the `IsolationForest` implementation in scikit-learn. Isolation Forest partitions feature values into random trees; records that are isolated with fewer splits receive a higher anomaly score. In this application:

- the minimum snapshot size is 20 rows;
- the AP wrapper uses 100 trees, `random_state=42`, and `contamination=0.05`;
- higher reported anomaly scores mean less typical records;
- results are sorted by model flag and anomaly score; and
- the screen exposes at most the top 10 findings.

The feature engineer derives numeric features such as amount and log amount, global and vendor-relative amount deviations, vendor transaction frequency, cyclical month and weekday, missingness indicators, and one-hot categorical fields. For AP, the transaction type is a constant AP-payment category; payment date is used when present, otherwise invoice date; vendor, amount, currency, and status are also supplied. Payment IDs are for traceability, not model input.

**Critical limitation:** fitting and scoring use the same uploaded snapshot. The 5% contamination value controls the model’s expected flagged fraction; it is not learned from AP reviewer outcomes. The model can surface unusual patterns, but its AP precision, recall, and fraud-detection performance have not been established.

The 10,000-row demo CSV has 50 constructed high-amount examples. Their synthetic labels are in [`experiments/ap_demo/ap_payment_snapshot_ground_truth.csv`](experiments/ap_demo/ap_payment_snapshot_ground_truth.csv), separate from the upload schema and not used by the running model. These labels describe examples created by the generator; they are not real fraud labels and have not yet been used to produce an AP holdout metric.

### 5.3 Separate legacy synthetic Isolation Forest benchmark

The repository also retains a **different** transaction model and evaluation, based on `data/raw/transactions.csv`. It is not the AP upload model and its metrics must not be presented as AP performance. That dataset has 10,000 synthetic rows and 50 injected high-amount anomaly labels (0.5% prevalence). The `is_anomaly` label and transaction IDs are excluded from model features.

The feature pipeline uses raw/log amount, global and vendor-robust deviations, vendor transaction frequency, cyclical dates, missingness, and one-hot transaction type, currency, and status. The saved model is version `isolation-forest-v2`, configured with 200 trees, `random_state=42`, and 0.005 contamination.

### 5.4 AP document RAG

AP Retrieval-Augmented Generation (RAG) uses only PDFs attached to the selected case. Selectable text is extracted page-by-page, normalized, and split into chunks of up to 800 characters with 120-character overlap. Chunks are embedded locally using `all-MiniLM-L6-v2` and stored in Chroma with the case/document ID, filename, and page number.

For a case query, retrieval combines the reviewer question with relevant payment identifiers, filters results to the case’s attached documents, searches a wider candidate set, applies a similarity and lexical-overlap ranking, removes repeated pages, and returns at most five cited passages. Document citations preserve filename and page provenance.

The generically retained RAG benchmark uses RBI Annual Report chapters; it is **not** the AP case corpus. The latest historical local evaluation used four chapters, but this AP-focused GitHub update does not add the extra third-party PDFs or expanded vector index; it retains the chapter already present in the repository and links users to the official RBI sources. AP retrieval quality has not yet been benchmarked with a manually labeled AP policy/invoice question set.

### 5.5 Natural-language-to-SQL

When enabled, the configured model receives the question and schema for the selected AP snapshot and returns SQL plus named parameters. For AP, the application copies only the selected batch into a temporary one-table SQLite database. SQL runs locally; the temporary database is removed after the query.

Before execution, SQLGlot and the SQL validator require a single `SELECT`, allowlisted tables/columns/functions, valid named parameters, and safe limits. Comments, writes, stacked statements, catalog access, CTEs, nested queries, set operations, and unsafe filter literals are rejected. Execution uses a read-only SQLite connection and authorizer, a five-second timeout, and a maximum of 500 returned rows. Validation reduces query risk; it does not guarantee that generated SQL expresses the user’s intent correctly.

### 5.6 LLM synthesis and grounding

Cloud generation is off by default and requires explicit opt-in for an investigation. Gemini is the default configured provider; OpenAI is also supported. Provider timeouts, bounded retries, sanitized errors, and usage/latency telemetry are implemented.

The synthesis prompt asks for a concise, evidence-based summary, distinguishes exact matches from model signals, prohibits fraud conclusions and reviewer decisions, and treats evidence as untrusted input. Deterministic checks reject citations not present in the retrieved passages and numeric claims not supported by the supplied evidence (allowing displayed numeric rounding). These checks do **not** establish that every nonnumeric sentence is entailed by the evidence.

If cloud analysis is enabled, the question and evidence supplied for synthesis—including selected payment facts, SQL results, and retrieved excerpts—may be sent to the configured provider. SQL execution and PDF extraction remain local. The reviewer remains responsible for the final decision.

### 5.7 LangGraph agent orchestration

The AP investigation graph starts four specialist branches: deterministic AP evidence, AP anomaly screening, guarded AP SQL, and case-document retrieval. They converge on evidence verification, then optional LLM synthesis, then investigation-report assembly. Each branch records status and duration; the graph can return a partial result when a component fails.

This is actual LangGraph orchestration, but the agents are bounded workflow nodes, not independently authorized decision-makers. SQL and LLM synthesis are skipped unless the reviewer opts into cloud analysis. The graph assembles evidence; it does not resolve the case.

## 6. Data included with the project

| Data | Contents | Use and limitations |
|---|---|---|
| [`web/public/samples/ap_payment_snapshot.csv`](web/public/samples/ap_payment_snapshot.csv) | 10,000 synthetic AP payments across 200 vendors | Uploadable demo snapshot; includes three exact duplicate groups, near-match controls, and 50 high-amount examples |
| [`experiments/ap_demo/ap_payment_snapshot_ground_truth.csv`](experiments/ap_demo/ap_payment_snapshot_ground_truth.csv) | Synthetic labels for constructed outliers, duplicate fixtures, and near-match controls | Separate metadata for future offline evaluation; not accepted as an AP upload and not used by the live AP screen |
| [`web/public/samples/ap_payment_review_policy_demo.pdf`](web/public/samples/ap_payment_review_policy_demo.pdf) | Synthetic AP review-policy PDF | Demonstrates attaching a document to a case and retrieving page-level evidence |
| `data/raw/transactions.csv` | 10,000 synthetic legacy transactions, including 50 injected labels | Separate legacy anomaly evaluation; not AP payment data |
| `research/documents/` | The previously committed 2024–25 RBI Accounts chapter | Legacy document retained; not AP case evidence. Additional chapters used in historical local evaluation are not bundled in this update. |

AP PDFs are limited to 5 MB and 100 pages. The application stores extracted page text and metadata locally, not the original PDF bytes. Scanned image-only PDFs need OCR before upload. The AP demo files do not represent real companies, policies, or transaction outcomes.

## 7. Evaluation results and what they mean

The latest saved offline evaluation is dated **19 December 2026**. It completed the five deterministic suites in 25.396 seconds and made **no live LLM calls**. The full artifacts are [`evaluation_20261219T065400915244Z.md`](experiments/evaluation/evaluation_20261219T065400915244Z.md) and its [JSON counterpart](experiments/evaluation/evaluation_20261219T065400915244Z.json).

| Component | Result | Interpretation |
|---|---|---|
| Legacy RAG retrieval | 11 questions over 477 chunks from four RBI chapters: Precision@5 **0.24**, Recall@5 **0.65**, MRR **0.79**, source-document accuracy **0.60**, page-citation correctness **1.00**; empty retrieval for the single out-of-corpus query **1.00** | Small, manually labeled retrieval-only benchmark. It does not evaluate answer correctness or AP RAG. |
| Text-to-SQL pipeline | 11 authored/mock cases: generation validity **1.00**, execution success **1.00**, result equality **1.00** | Measures the validation/execution pipeline with a mock provider, not live LLM SQL-generation accuracy. |
| Legacy saved Isolation Forest, in-sample | Precision **0.86**, recall **0.86**, F1 **0.86**, ROC-AUC **0.9998**, average precision **0.9677**; confusion matrix `[[9943, 7], [7, 43]]` | Descriptive results against injected labels on the same synthetic dataset used to fit the saved model; not an unbiased real-world estimate. |
| Separate chronological legacy ML diagnostic | 5,083 training rows / 4,917 later test rows; precision **0.8846**, recall **0.92**, F1 **0.9020**, ROC-AUC **0.9998**, average precision **0.9629**; confusion matrix `[[4889, 3], [2, 23]]` | Diagnostic refit using a time-based split, with 25 labeled positives in the test set. It is still synthetic and separate from the AP model; it did not replace the saved model. |
| LangGraph agent tests | Five deterministic scenarios: routing accuracy **1.00**, graph completion **1.00**, verification rate **1.00** | Tests actual graph nodes and state flow with component doubles; not live model-answer quality or production reliability. |
| Safety regression checks | Four of four unsafe SQL cases rejected before execution; fabricated citations and unsupported numbers rejected; no-context abstention and untrusted-prompt handling passed | Targeted regression checks only, not a security audit or production-safety certification. |
| Current AP anomaly screen | No AP precision/recall/F1 reported | The screen fits and scores the same uploaded AP snapshot. The new 10,000-row AP sample and its synthetic labels are not a held-out evaluation. |
| Live LLM answer quality | Not evaluated in the latest saved run | No live provider calls were made; no measured AP summary accuracy or live text-to-SQL accuracy is claimed. |

### Metric definitions and important qualifications

- **Precision@5** is the fraction of the five retrieved passages that are relevant, averaged over benchmark queries. A score of 0.24 is a retrieval metric, not “24% answer accuracy.”
- **Recall@5** is the fraction of manually expected relevant pages that appear among the first five results, averaged over queries. A score of 0.65 means the benchmark retrieved about 65% of its expected relevant pages on average; it does not mean 65% of user questions were answered correctly.
- **MRR** is the mean reciprocal rank of the first relevant result.
- **Precision** for anomaly detection is `TP / (TP + FP)`; **recall** is `TP / (TP + FN)`. Both depend on valid labels and an evaluation split that is separate from fitting.
- The legacy anomaly benchmark’s threshold diagnostics are also in-sample: at score quantiles 0.99, 0.995, and 0.999, respectively, precision/recall/F1 were `0.50/1.00/0.667`, `0.86/0.86/0.86`, and `1.00/0.20/0.333`. They show the threshold trade-off on that synthetic dataset, not a recommended AP threshold.
- Case-review dashboard metrics are based on recorded reviewer outcomes. Because only flagged cases can currently be adjudicated, candidate precision is not a representative benchmark and recall is unavailable.

### Change-specific software verification

After adding the 10,000-row AP sample, the focused AP payment and investigation tests passed (**16 passed**). Frontend lint and the TypeScript/Vite production build also passed. These checks verify software behavior and buildability; they are not model-performance metrics. The full project test suite was not run as part of this change.

## 8. Safety, privacy, and operational limits

- The application is intended for local demonstration. It has no user authentication, role-based access control, tenant isolation, or production backup/retention controls.
- The AP store is separate from the legacy finance database, and AP SQL uses a temporary copy of only the selected snapshot.
- Generated SQL is validated and read-only, with bounded output and execution time. These safeguards do not ensure semantic correctness.
- PDF text and embeddings are local. Optional cloud SQL/LLM analysis sends user-provided questions and selected evidence to the configured provider.
- Generated summaries are not fully verified for nonnumeric entailment and must be checked against source evidence.
- Anomaly signals are not fraud findings. Exact duplicate candidates can also be legitimate payments.
- Synthetic data and constructed labels do not establish effectiveness on real AP operations or regulated financial data.

## 9. Reproducing the demo and checks

From the project root, activate the existing virtual environment, then:

```powershell
.\venv\Scripts\python.exe src\database\generate_ap_demo.py
.\venv\Scripts\python.exe -m pytest tests\test_ap_payments.py tests\test_ap_investigation.py -q
```

Run the saved offline evaluation:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\venv\Scripts\python.exe -m src.evaluation.run_evaluation --k 5
```

Run frontend checks from `web/`:

```powershell
npm run lint
npm run build
```

Optional live-provider tests are separate, require explicit opt-in and credentials, may send requests to the configured provider, and are not represented by the offline evaluation metrics above.

## 10. Recommended next evaluation steps

1. Keep the synthetic 10,000-row file as a workflow and load demonstration, not as evidence of production model quality.
2. Build a reviewed, representative AP holdout dataset from appropriately authorized data; define anomaly labels with finance reviewers and distinguish duplicate, unusual amount, and other exception types.
3. Split by time and, where useful, vendor so related payment records do not leak across train and test. Compare the model with simple AP rules and report precision, recall, F1, PR-AUC, confusion matrices, and alert volume at a stated threshold.
4. Create an AP-specific RAG relevance set from policies, contracts, and invoices, with page-level expected evidence. Measure retrieval separately from generated-answer faithfulness and citation correctness.
5. Evaluate live SQL generation on unseen natural-language questions with independently checked query intent and returned results. Keep safety/validation rates separate from model accuracy.
6. Evaluate agent failure recovery, end-to-end latency, and optional live LLM summaries separately from deterministic component tests.
7. Before shared or production use, add authentication, authorization, tenant boundaries, deployment and backup controls, monitoring, retention rules, and a formal privacy/security review.

## 11. Suggested project description

> Built FinSight AI, a local AP exception-review prototype combining deterministic invoice duplicate checks, Isolation Forest anomaly triage, case-scoped PDF retrieval, guarded natural-language SQL, optional grounded LLM summaries, and LangGraph orchestration with human disposition and audit history. Evaluated the synthetic legacy retrieval, SQL, ML, agent, and safety components offline; explicitly separated those benchmark results from AP workflow performance, which remains unvalidated on real reviewed payment data.

## 12. Implementation and evaluation references

- [Project overview and current scope](README.md)
- [Case investigation graph](src/agents/case_investigator.py)
- [AP anomaly screening](src/ap_anomaly.py)
- [AP payment validation and duplicate rules](src/ap_payments.py)
- [AP snapshot-scoped SQL](src/ap_case_sql.py)
- [RAG retrieval](src/rag/retriever.py)
- [Text-to-SQL validation](src/text_to_sql/sql_validator.py)
- [Evaluation methodology and full results](src/evaluation/README.md)
- [Latest saved evaluation report](experiments/evaluation/evaluation_20261219T065400915244Z.md)
