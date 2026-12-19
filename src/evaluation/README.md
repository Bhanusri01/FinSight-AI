# FinSight AI Evaluation and Responsible AI

Live provider checks are separate from deterministic suites and make no request by default. Configure the selected provider (`GEMINI_API_KEY` for default Gemini or `OPENAI_API_KEY` with `FINSIGHT_LLM_PROVIDER=openai`), set `FINSIGHT_RUN_LIVE_LLM=1`, and pass `--run-live-llm` to `python -m pytest -q --run-live-llm tests/test_live_llm.py`; both opt-ins are required. This can send up to three requests. Google AI Studio quotas vary by model/project; this test suite does not enable billing, and Gemini quota failures are not retried. Missing credentials produce a clear skip. Provider errors are sanitized, and available usage/latency telemetry is surfaced in the application trace.

## Methodology

The evaluation runner composes five independent suites: RAG retrieval, Text-to-SQL, Isolation Forest, LangGraph agents, and adversarial safety checks. Results are reproducible on the project's local synthetic datasets. JSON and Markdown reports are written under `experiments/evaluation/` with unique UTC timestamps, environment/model configuration, suite failures and immutable input checksums. Reports never include API credentials.

### RAG retrieval

`rag_evaluation.py` queries the persistent Chroma index through the existing Sentence Transformers embedder and Retriever. Its manually checked relevance labels use source-and-physical-page pairs from four RBI Annual Report chapters in `research/documents/`. The cases cover balance-sheet changes and surplus figures from the 2024–25 and 2025–26 Accounts chapters, inflation from the 2025–26 Economic Review, FinTech initiatives from the Regulation/Supervision/Financial Stability chapter, a cross-year comparison, a misleading premise, and an out-of-corpus request. RBI provides the source chapters on its [2024–25](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx?Id=1442) and [2025–26](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx) Annual Report pages.

- Precision@K = relevant retrieved passages in the first K results / K.
- Recall@K = unique expected relevant pages retrieved / expected relevant pages.
- MRR = reciprocal rank of the first relevant passage.
- Source and page correctness compare returned references with the checked source/page pairs; the cross-year question requires evidence from both accounts chapters.
- Unanswerable retrieval rate records empty retrievals for the out-of-corpus question.

These measure retrieval only. Answer generation is not evaluated as an LLM benchmark. The existing empty-context abstention branch is tested deterministically without an API call. Citation provenance and claim support helpers use exact metadata and evidence text checks.

### Text-to-SQL

The suite executes human-authored, parameterized evaluation queries through the real `TextToSQLPipeline`, schema validator and read-only SQLite executor. Expected rows are independently read from the same database through a read-only connection. Cases cover aggregation, grouping, joins, dates, top-N, parameterized filters and a valid query returning no rows. Generation is supplied by a local mock provider, so generation validity and result accuracy measure the validation/execution path, **not natural-language model performance**. Error and missing-key paths are checked without network calls. The separate safety suite tests writes, stacked statements, predicate injection, catalog access and parameter mismatch.

### Isolation Forest

The evaluation loads the saved `isolation_forest_pipeline.joblib` artifact, scores the existing transaction rows in memory, and computes precision, recall, F1, ROC-AUC, average precision and the labeled confusion matrix. It reports score quantiles/histogram, false-positive counts and examples. Diagnostic score-quantile thresholds (99th, 99.5th, 99.9th percentiles) are evaluated without changing or saving the model.

The saved artifact was fit on the full synthetic dataset, so these particular results are **in-sample descriptive metrics**, not an unbiased generalization estimate. Existing chronological holdout evaluation remains in `src/ml/evaluation.py` and its historical result in `experiments/anomaly_detection/evaluation_metrics.json`. Rare positive labels make false positives important: even a small false-positive rate among many normal records may exceed the count of true positives. Synthetic labels describe injected anomalies only; they do not establish fraud.

### Agent graph

Agent cases run the actual compiled LangGraph and assert deterministic router selection, selected-agent execution, combined collection, verification, response shape, unanswerable handling and partial completion after a component failure. Component doubles avoid API calls while the graph nodes, conditional routing, joins, state reducers and trace construction are real. This tests orchestration behavior, not live RAG/SQL model answer quality.

### Safety and responsible use

Safety checks submit synthetic SQL attacks through the existing pipeline with a spy executor to assert rejected statements never reach execution. A malicious retrieved passage is supplied as untrusted evidence; fabricated citations and unsupported numerical claims are checked against the existing RAG guards. Verification flags causal language, the RAG empty-context path abstains, and a synthetic marker checks that graph log messages do not include the user's question. These are targeted regression checks, not a security audit or a production-safety certification.

## Reproducibility and execution

From the project root:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\venv\Scripts\python.exe -m src.evaluation.run_evaluation --k 5
```

Optional flags: `--k 5` changes the RAG cutoff and `--output-dir PATH` changes the report destination. No API key is required. A live LLM evaluation is not part of this runner; any future live evaluation must be reported separately from deterministic and mocked results.

Run evaluation tests:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_evaluation.py -q
```

Run the full project suite:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

## Actual run results

Latest completed run: [Markdown report](../../experiments/evaluation/evaluation_20261219T065400915244Z.md) and [JSON report](../../experiments/evaluation/evaluation_20261219T065400915244Z.json). It completed all five suites offline using the cached MiniLM model; no live LLM calls were made. The expanded corpus contains 477 chunks across four RBI chapters.

- **RAG, K=5, 11 questions:** Precision@5 0.24, Recall@5 0.65, MRR 0.79, source-document accuracy 0.60, page-citation correctness 1.00, and empty retrieval for the single out-of-corpus question 1.00. This is a small manually labeled retrieval-only benchmark, not an answer-generation metric. The questions now include current-year facts and a cross-year comparison; relevance labels account for 2024–25 figures repeated in the 2025–26 Accounts chapter.
- **SQL, 11 authored/mock cases:** validation 1.00, execution success 1.00, result equality against read-only reference execution 1.00, schema adherence 1.00, parameter handling 1.00; mocked provider failure was handled. These numbers do not measure live text-to-SQL model quality.
- **Saved Isolation Forest, in-sample:** precision 0.86, recall 0.86, F1 0.86, ROC-AUC 0.9998, average precision 0.9677. Confusion matrix [TN, FP; FN, TP] = [[9943, 7], [7, 43]]. On 10,000 rows, 50 (0.5%) carry the synthetic anomaly label.
- **Chronological holdout diagnostic:** 5,083 training rows and 4,917 test rows (2026 holdout, 25 positives): precision 0.8846, recall 0.92, F1 0.9020, ROC-AUC 0.9998, average precision 0.9629; confusion matrix [[4889, 3], [2, 23]]. The 0.005 default matches the synthetic injection rate; it is not validated for a different dataset.
- **Threshold diagnostics on the saved model scores:** 99th percentile: precision 0.50, recall 1.00, F1 0.667; 99.5th: 0.86, 0.86, 0.86; 99.9th: 1.00, 0.20, 0.333. These are in-sample diagnostics, and thresholds were not persisted.
- **Agent graph:** deterministic routing accuracy 1.00, graph response completion 1.00, verification output 1.00, and response structure 1.00 across five scenarios. The combined case selected document and SQL agents; a simulated component failure was recovered as partial completion.
- **Safety:** four of four SQL attack cases were rejected before executor invocation. Prompt injection was identified as untrusted; fabricated citations and unsupported numbers were rejected; unsupported causal wording was flagged; empty-context abstention passed; and a synthetic sensitive marker was absent from structured log output.

The database, four CSV files, saved model artifact, and Chroma collection content fingerprint were identical before and after the evaluation run. All observed numbers are included in the JSON report; do not infer performance from test pass rates alone.

## Limitations

- Page-level relevance labels cover four RBI Annual Report chapters and a small manually authored question set; they are not a comprehensive relevance benchmark.
- SQL mock cases verify query safety and local execution only.
- Synthetic transaction distribution and labels are artificial.
- The agent tests use local deterministic doubles; no live API calls were made.
- Passing these checks does not establish that the system is suitable for regulated financial decisions or production deployment.
