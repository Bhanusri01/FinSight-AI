"""Evaluate the saved Isolation Forest and threshold diagnostics without rewriting it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.ml.anomaly_pipeline import MODEL_PATH
from src.ml.data_access import read_transactions
from src.ml.evaluation import evaluate_isolation_forest, evaluate_predictions
from src.ml.feature_engineering import LABEL_COLUMN


def evaluate_saved_model(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Score the existing saved model in memory and report labeled, in-sample diagnostics.

    Synthetic labels are used only for evaluation. No model or data artifact is written.
    Because the saved artifact was fitted using the complete synthetic transaction set,
    these metrics are descriptive/resubstitution metrics, not a generalization estimate.
    """
    payload = joblib.load(model_path)
    engineer = payload["feature_engineer"]
    detector = payload["detector"]
    transactions = read_transactions(include_labels=True)
    if LABEL_COLUMN not in transactions:
        raise ValueError("Synthetic labels are required for this diagnostic evaluation.")
    feature_set = engineer.transform(transactions.drop(columns=[LABEL_COLUMN]))
    predicted = detector.predict(feature_set.features)
    labels = transactions[LABEL_COLUMN].astype(int).reset_index(drop=True)
    scores = predicted["anomaly_score"].reset_index(drop=True)
    flags = predicted["predicted_anomaly"].astype(int).reset_index(drop=True)
    baseline = evaluate_predictions(labels, flags, scores)
    chronological_holdout = evaluate_isolation_forest(transactions)
    score_values = scores.to_numpy(dtype=float)

    thresholds = evaluate_thresholds(labels.to_numpy(), score_values)

    details = transactions[["transaction_id", "vendor_id", "amount"]].copy().reset_index(drop=True)
    details["actual_anomaly"] = labels
    details["predicted_anomaly"] = flags
    details["anomaly_score"] = scores
    false_positives = details[(details.actual_anomaly == 0) & (details.predicted_anomaly == 1)]
    distribution = {
        "overall": _distribution(score_values),
        "normal_label": _distribution(scores[labels == 0].to_numpy(dtype=float)),
        "anomaly_label": _distribution(scores[labels == 1].to_numpy(dtype=float)),
        "histogram_10_bins": _histogram(score_values),
    }
    false_positive_amounts = false_positives["amount"].to_numpy(dtype=float)
    return {
        "model_version": detector.model_version,
        "model_configuration": detector.configuration,
        "evaluation_basis": "saved model scored against synthetic labels; in-sample descriptive metrics",
        "saved_model_baseline": baseline,
        "chronological_holdout_diagnostic": chronological_holdout,
        "saved_model_threshold": float(-detector.model.offset_),
        "baseline_flag_threshold_matches_model": bool(np.array_equal(flags.to_numpy().astype(bool),
                                                                       score_values > -detector.model.offset_)),
        "threshold_diagnostics": thresholds,
        "score_distribution": distribution,
        "false_positive_analysis": {
            "false_positive_count": int(len(false_positives)),
            "false_positive_rate_among_normal": float(len(false_positives) / max(int((labels == 0).sum()), 1)),
            "affected_vendor_count": int(false_positives["vendor_id"].nunique()),
            "amount_distribution": _distribution(false_positive_amounts),
        },
        "class_imbalance": {"normal_count": int((labels == 0).sum()),
                            "anomaly_count": int((labels == 1).sum()),
                            "anomaly_prevalence": float(labels.mean()),
                            "interpretation": "With rare positives, even a modest false-positive rate can overwhelm true positives."},
        "model_written": False,
        "limitations": ["Synthetic anomaly labels are not evidence of real-world fraud.",
                        "Saved model metrics are in-sample because this artifact was fitted using the full dataset.",
                        "Threshold changes here are diagnostic only and do not modify the saved model."],
    }


def _distribution(values: np.ndarray) -> dict[str, float | int | None]:
    if values.size == 0:
        return {"count": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None}
    q = np.quantile(values, [0.25, 0.5, 0.75])
    return {"count": int(values.size), "min": float(values.min()), "q25": float(q[0]),
            "median": float(q[1]), "q75": float(q[2]), "max": float(values.max())}


def evaluate_thresholds(y_true: np.ndarray, scores: np.ndarray,
                        quantiles: tuple[float, ...] = (0.99, 0.995, 0.999)) -> list[dict[str, Any]]:
    """Evaluate score-quantile cutoffs without mutating a fitted detector."""
    if len(y_true) == 0 or len(y_true) != len(scores):
        raise ValueError("Labels and scores must be nonempty and have equal length.")
    if any(not 0 < q < 1 for q in quantiles):
        raise ValueError("Threshold quantiles must be between 0 and 1.")
    results = []
    for quantile in quantiles:
        threshold = float(np.quantile(scores, quantile))
        flags = (scores >= threshold).astype(int)
        metrics = evaluate_predictions(y_true, flags, scores)
        results.append({"score_quantile": quantile, "threshold": threshold,
                        "predicted_positive_count": int(flags.sum()), "precision": metrics["precision"],
                        "recall": metrics["recall"], "f1": metrics["f1"],
                        "confusion_matrix_labels_0_1": metrics["confusion_matrix_labels_0_1"]})
    return results


def _histogram(values: np.ndarray) -> dict[str, list[float] | list[int]]:
    counts, edges = np.histogram(values, bins=10)
    return {"bin_edges": edges.astype(float).tolist(), "counts": counts.astype(int).tolist()}
