"""Honest evaluation of unsupervised flags against held-out synthetic labels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.ml.anomaly_detector import AnomalyDetector, Contamination, DEFAULT_CONTAMINATION
from src.ml.feature_engineering import LABEL_COLUMN, TransactionFeatureEngineer


def evaluate_predictions(y_true: pd.Series | np.ndarray,
                         predicted_anomaly: pd.Series | np.ndarray,
                         anomaly_score: pd.Series | np.ndarray) -> dict[str, Any]:
    """Compute minority-class metrics; higher scores must mean more anomalous."""
    actual = np.asarray(y_true, dtype=int)
    predicted = np.asarray(predicted_anomaly, dtype=int)
    scores = np.asarray(anomaly_score, dtype=float)
    if actual.size == 0 or actual.shape != predicted.shape or actual.shape != scores.shape:
        raise ValueError("Actual labels, predictions, and scores must be nonempty and have matching lengths.")
    if not set(np.unique(actual)).issubset({0, 1}) or not set(np.unique(predicted)).issubset({0, 1}):
        raise ValueError("Evaluation labels must be binary values 0 and 1.")
    counts = {str(int(label)): int(count) for label, count in zip(*np.unique(actual, return_counts=True))}
    has_both_classes = len(np.unique(actual)) == 2
    return {
        "n_samples": int(len(actual)),
        "actual_class_counts": counts,
        "positive_prevalence": float(actual.mean()),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
        "roc_auc": float(roc_auc_score(actual, scores)) if has_both_classes else None,
        "average_precision": float(average_precision_score(actual, scores)) if has_both_classes else None,
        "class_imbalance_note": (
            "Anomaly labels are rare; accuracy can look high when a model predicts normal for most rows. "
            "Precision, recall, F1, average precision, and the confusion matrix are reported instead."
        ),
    }


def evaluate_isolation_forest(transactions: pd.DataFrame,
                              contamination: Contamination = DEFAULT_CONTAMINATION, random_state: int = 42,
                              n_estimators: int = 200) -> dict[str, Any]:
    """Fit on earlier rows and evaluate later rows; labels are excluded from fit/features."""
    if transactions.empty:
        raise ValueError("Cannot evaluate anomaly detection on an empty dataset.")
    if LABEL_COLUMN not in transactions.columns:
        raise ValueError("Existing is_anomaly labels are required for this evaluation only.")
    labels = pd.to_numeric(transactions[LABEL_COLUMN], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Evaluation labels must contain only 0 and 1 values.")

    if "transaction_date" in transactions.columns:
        dates = pd.to_datetime(transactions["transaction_date"], errors="coerce")
        valid_dates = dates.dropna()
    else:
        dates = pd.Series(pd.NaT, index=transactions.index)
        valid_dates = dates
    if len(valid_dates) and valid_dates.dt.year.nunique() > 1:
        years = sorted(valid_dates.dt.year.unique())
        cutoff = pd.Timestamp(year=int(years[1]), month=1, day=1)
    elif len(valid_dates) > 1:
        cutoff = valid_dates.quantile(0.8)
    else:
        raise ValueError("At least two time periods are needed for a leakage-aware evaluation split.")
    train_mask = dates < cutoff
    test_mask = dates >= cutoff
    if not train_mask.any() or not test_mask.any():
        raise ValueError("Time-based evaluation split produced an empty train or test partition.")

    train = transactions.loc[train_mask].drop(columns=[LABEL_COLUMN]).copy()
    test = transactions.loc[test_mask].drop(columns=[LABEL_COLUMN]).copy()
    engineer = TransactionFeatureEngineer().fit(train)
    train_features = engineer.transform(train).features
    test_set = engineer.transform(test)
    detector = AnomalyDetector(contamination, random_state, n_estimators).fit(train_features)
    predictions = detector.predict(test_set.features)
    result = evaluate_predictions(labels.loc[test_mask], predictions["predicted_anomaly"],
                                  predictions["anomaly_score"])
    result.update({
        "algorithm": "IsolationForest",
        "split_strategy": "chronological holdout; first available year(s) train, later year test",
        "split_cutoff": cutoff.isoformat(),
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "feature_count": len(engineer.feature_names),
        "label_used_for_fit_or_features": False,
        "model_configuration": detector.configuration,
    })
    return result
