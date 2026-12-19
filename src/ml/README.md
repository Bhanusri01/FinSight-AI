# FinSight Financial Anomaly Detection

This module uses Scikit-learn Isolation Forest to flag transactions whose feature patterns are less typical than the fitted transaction population. A flag means **potential anomaly requiring investigation**, not fraud or wrongdoing.

## Data and feature engineering

`data_access.py` reads the existing `transactions` table through a SQLite read-only connection. It never writes predictions to SQLite. The current inspected transaction columns are `transaction_id`, `vendor_id`, `transaction_date`, `transaction_type`, `amount`, `currency`, `status`, and the generated `is_anomaly` evaluation label.

`TransactionFeatureEngineer` fits all reference statistics on training rows and applies those same baselines to later rows. Model features are:

- `amount` and `log_amount`: raw and skew-reduced transaction value.
- `global_robust_amount_deviation`: log amount relative to the training population median and MAD-based scale.
- `vendor_log_amount_deviation` and `vendor_robust_amount_deviation`: deviation from the fitted vendor median and robust scale.
- `vendor_transaction_frequency`: vendor count relative to the fitted training population size.
- Cyclical `month_sin`, `month_cos`, `weekday_sin`, and `weekday_cos` when the date column is present.
- One-hot `transaction_type`, `currency`, and `status` values.
- `amount_missing` and `transaction_date_missing` indicators.

`transaction_id` is kept for traceability and `vendor_id` is used only to look up fitted baselines; neither becomes a model feature. The existing `is_anomaly` label is omitted from operational reads and feature matrices. It is used only by the separate holdout evaluation. Missing numeric amounts are median-imputed from training rows and flagged with a missingness feature; missing categories become `UNKNOWN`; missing/invalid dates get neutral cyclical values plus an indicator. No unavailable columns are assumed.

## Isolation Forest and scores

The default configuration is 200 trees, `contamination=0.005`, and `random_state=42`. The 0.005 default matches the known injected-positive rate in this synthetic benchmark; use another value or `contamination="auto"` when appropriate for a different dataset. This setting is not a calibrated real-world fraud rate. Training and prediction are separate methods. A higher `anomaly_score` means a less typical sample; the score is the negated Isolation Forest `score_samples` value. The score is relative to the fitted data and is not a probability.

The fitted feature engineer and model are saved together using joblib at `data/models/isolation_forest_pipeline.joblib`. Joblib model files should be treated as trusted local artifacts and must not be loaded from untrusted sources.

## Evaluation method and observed results

The synthetic generator injects 50 unusually high transactions (0.5%) and labels those rows with `is_anomaly=1`. The label is a useful controlled benchmark for detecting high amounts, but it does not represent all real-world anomaly types or verified fraud.

Evaluation uses a chronological split: transactions dated before 2026 train the model and feature baselines; 2026 transactions are held out. Labels are removed before feature fitting. The existing 10,000-row database produced 5,083 training rows and 4,917 held-out rows; the holdout contained 25 labeled anomalies (0.51%). With Isolation Forest `contamination=0.005`, `random_state=42`, and 200 estimators, results were:

| Metric | Result |
|---|---:|
| Precision | 0.8846 |
| Recall | 0.9200 |
| F1 | 0.9020 |
| ROC-AUC | 0.9998 |
| Average precision | 0.9629 |
| Confusion matrix (true rows 0/1, predicted columns 0/1) | `[[4889, 3], [2, 23]]` |

Using the benchmark-matched threshold greatly reduces false positives while missing two of the 25 injected holdout cases. The chronological holdout remains separate from training and its labels are never used to fit features or the model. The threshold is based on the known generator rate, not tuned to holdout labels, and must be validated independently for any new data. Class imbalance makes accuracy misleading, so precision, recall, F1, ranking metrics, and the confusion matrix are emphasized.

## Explanations and outputs

Each output row contains transaction details, `predicted_anomaly`, `anomaly_score`, vendor/global training context, an explanation, and model version. Explanations cite observed amount and baseline comparisons where available. They describe model signals and explicitly do not state that a transaction is fraudulent.

The Anomaly Detection page exposes these observed values for a selected flagged row: amount, vendor training median, amount-to-median ratio, robust vendor/global deviations, and score context. These are descriptive evidence from the saved prediction, not causal attributions, SHAP values, or calibrated risk probabilities.

The command writes:

- `data/models/isolation_forest_pipeline.joblib`
- `experiments/anomaly_detection/transaction_anomaly_predictions.csv`
- `experiments/anomaly_detection/evaluation_metrics.json`
- `experiments/anomaly_detection/model_metadata.json`
- `normal_vs_flagged.png`, `amount_distribution.png`, `anomaly_score_distribution.png`, `anomaly_count_by_vendor.png`, and `score_vs_amount.png`

Source CSVs and SQLite tables remain read-only.

## Run the pipeline

From the project root with the existing virtual environment:

```powershell
.\venv\Scripts\python.exe -m src.ml.anomaly_pipeline
```

That trains a reproducible model, scores all stored transactions, runs a separate time-based evaluation, and generates plots. To score with the saved feature/model bundle:

```powershell
.\venv\Scripts\python.exe -m src.ml.anomaly_pipeline --mode score
```

Tune model configuration explicitly when appropriate:

```powershell
.\venv\Scripts\python.exe -m src.ml.anomaly_pipeline --contamination 0.01 --random-state 42 --n-estimators 300
```

Run all deterministic project tests:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

## Limitations

- Isolation Forest is unsupervised; its default threshold here uses the synthetic generator's known anomaly rate. Real transaction data needs independent threshold calibration and validation.
- Synthetic labels only represent injected high-amount records. They do not establish that a model-found transaction is genuinely suspicious or fraudulent.
- Amount comparisons are not currency-converted. The synthetic generator samples similar amount scales across currencies; real financial data requires currency normalization or currency-specific baselines.
- Vendor baselines use the available training period; new vendors fall back to the global training median and scale.
- Feature explanations summarize deviations but are not causal attributions. Human review and additional operational context are required.
