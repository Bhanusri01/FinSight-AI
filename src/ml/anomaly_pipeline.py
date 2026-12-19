"""Command-line and Python pipeline for scoring transaction anomalies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.database.load_database import DB_PATH
from src.ml.anomaly_detector import AnomalyDetector, Contamination, DEFAULT_CONTAMINATION
from src.ml.anomaly_explainer import explain_transaction
from src.ml.data_access import read_transactions
from src.ml.evaluation import evaluate_isolation_forest
from src.ml.feature_engineering import TransactionFeatureEngineer
from src.ml.visualization import create_visualizations

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "data" / "models" / "isolation_forest_pipeline.joblib"
OUTPUT_DIR = ROOT / "experiments" / "anomaly_detection"


def _contamination_value(value: str) -> Contamination:
    """Parse CLI contamination while preserving sklearn's unsupervised auto mode."""
    if value.lower() == "auto":
        return "auto"
    try:
        return float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("contamination must be 'auto' or a number in (0, 0.5].") from exc


def run_anomaly_pipeline(db_path: Path = DB_PATH, model_path: Path = MODEL_PATH,
                         output_dir: Path = OUTPUT_DIR, *, train: bool = True,
                         contamination: Contamination = DEFAULT_CONTAMINATION, random_state: int = 42,
                         n_estimators: int = 200, make_plots: bool = True,
                         evaluate: bool = True) -> dict:
    """Train or load a feature/model bundle, score data, explain flags, and save outputs."""
    transactions = read_transactions(db_path, include_labels=False)
    if transactions.empty:
        raise ValueError("No transaction rows are available for anomaly detection.")
    model_path, output_dir = Path(model_path), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if train:
        feature_engineer = TransactionFeatureEngineer()
        feature_set = feature_engineer.fit_transform(transactions)
        detector = AnomalyDetector(contamination, random_state, n_estimators).fit(feature_set.features)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"feature_engineer": feature_engineer, "detector": detector,
                     "configuration": detector.configuration}, model_path)
    else:
        if not model_path.is_file():
            raise FileNotFoundError(f"Saved anomaly model not found: {model_path}")
        bundle = joblib.load(model_path)
        feature_engineer = bundle["feature_engineer"]
        detector = bundle["detector"]
        feature_set = feature_engineer.transform(transactions)

    model_output = detector.predict(feature_set.features)
    result = feature_set.details.reset_index(drop=True).copy()
    model_output = model_output.reset_index(drop=True)
    context = feature_set.context.drop(columns=["transaction_id"]).reset_index(drop=True)
    result = pd.concat([result, model_output, context], axis=1)
    result["explanation"] = [
        explain_transaction(row, context_row, bool(row["predicted_anomaly"]))
        for row, context_row in zip(result.to_dict(orient="records"), context.to_dict(orient="records"))
    ]
    result["model_version"] = detector.model_version

    predictions_path = output_dir / "transaction_anomaly_predictions.csv"
    result.to_csv(predictions_path, index=False)
    metadata_path = output_dir / "model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(detector.configuration, stream, indent=2, sort_keys=True)

    metrics = None
    if evaluate:
        labeled_transactions = read_transactions(db_path, include_labels=True)
        if "is_anomaly" in labeled_transactions.columns:
            metrics = evaluate_isolation_forest(labeled_transactions, contamination, random_state, n_estimators)
            with (output_dir / "evaluation_metrics.json").open("w", encoding="utf-8") as stream:
                json.dump(metrics, stream, indent=2, sort_keys=True)

    plots = create_visualizations(result, output_dir) if make_plots else []
    return {
        "predictions": result,
        "metrics": metrics,
        "flagged_count": int(result.predicted_anomaly.sum()),
        "row_count": int(len(result)),
        "model_path": model_path,
        "predictions_path": predictions_path,
        "metadata_path": metadata_path,
        "visualization_paths": plots,
        "configuration": detector.configuration,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: fit-and-score by default or score using a saved model."""
    parser = argparse.ArgumentParser(description="Detect potential financial transaction anomalies.")
    parser.add_argument("--mode", choices=("train", "score"), default="train",
                        help="Train a reproducible model and score all rows, or load a saved model to score.")
    parser.add_argument("--contamination", type=_contamination_value, default=DEFAULT_CONTAMINATION,
                        help=f"Isolation Forest contamination ({DEFAULT_CONTAMINATION} by default, 'auto', or a value in (0, 0.5]).")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-evaluation", action="store_true")
    args = parser.parse_args(argv)
    try:
        outcome = run_anomaly_pipeline(
            model_path=args.model_path, output_dir=args.output_dir,
            train=args.mode == "train", contamination=args.contamination,
            random_state=args.random_state, n_estimators=args.n_estimators,
            make_plots=not args.no_plots, evaluate=not args.no_evaluation,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Anomaly detection could not run: {exc}")
        return 1
    print(f"Scored {outcome['row_count']:,} transactions; flagged {outcome['flagged_count']:,} potential anomalies.")
    print(f"Model: {outcome['model_path']}")
    print(f"Predictions: {outcome['predictions_path']}")
    if outcome["metrics"]:
        metrics = outcome["metrics"]
        print(f"Holdout precision={metrics['precision']:.3f}, recall={metrics['recall']:.3f}, "
              f"F1={metrics['f1']:.3f}, average_precision={metrics['average_precision']:.3f}")
    for path in outcome["visualization_paths"]:
        print(f"Plot: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
