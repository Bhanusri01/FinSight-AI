"""Deterministic tests for ML feature engineering, scoring, and evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.database.load_database import DB_PATH
from src.ml.anomaly_detector import AnomalyDetector
from src.ml.anomaly_explainer import anomaly_feature_evidence, explain_transaction
from src.ml.data_access import read_transactions
from src.ml.evaluation import evaluate_isolation_forest, evaluate_predictions
from src.ml.feature_engineering import TransactionFeatureEngineer
from src.ml.anomaly_pipeline import run_anomaly_pipeline
from src.ml.visualization import create_visualizations

ROOT = Path(__file__).resolve().parents[1]


def _snapshot_hashes() -> tuple[str, dict[Path, str]]:
    return (hashlib.sha256(DB_PATH.read_bytes()).hexdigest(),
            {path: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted((ROOT / "data" / "raw").glob("*.csv"))})


INITIAL_HASHES = _snapshot_hashes()


def sample_transactions() -> pd.DataFrame:
    """Small mixed dataset including missing values and labels for leakage checks."""
    return pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
        "vendor_id": ["V1", "V1", "V2", "V2", "V3", None],
        "transaction_date": ["2025-01-01", "2025-01-02", "2025-02-01", None, "2025-03-01", "2025-03-02"],
        "transaction_type": ["INFLOW", "OUTFLOW", "OUTFLOW", "INFLOW", None, "OUTFLOW"],
        "amount": [100.0, 120.0, 500.0, np.nan, 10_000.0, 90.0],
        "currency": ["INR", "INR", "USD", "USD", "EUR", None],
        "status": ["COMPLETED", "COMPLETED", "PENDING", "FAILED", "COMPLETED", None],
        "is_anomaly": [0, 0, 0, 0, 1, 0],
    })


def test_feature_generation_preserves_ids_and_excludes_evaluation_label() -> None:
    """Feature matrix is finite/numeric, traceable, and contains no label or IDs."""
    raw = sample_transactions()
    engineered = TransactionFeatureEngineer().fit_transform(raw)
    assert engineered.transaction_ids.tolist() == raw.transaction_id.tolist()
    assert "transaction_id" not in engineered.features
    assert "is_anomaly" not in engineered.features
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in engineered.features.dtypes)
    assert np.isfinite(engineered.features.to_numpy()).all()
    assert engineered.features.amount_missing.sum() == 1
    assert engineered.features.transaction_date_missing.sum() == 1
    assert "vendor_history_median_amount" in engineered.context
    assert "is_anomaly" not in engineered.details


def test_feature_transform_uses_training_baselines_for_unseen_vendors() -> None:
    """Held-out and unseen vendor rows use fit-only baselines without errors."""
    raw = sample_transactions()
    engineer = TransactionFeatureEngineer().fit(raw.iloc[:4].drop(columns="is_anomaly"))
    heldout = engineer.transform(raw.iloc[4:].drop(columns="is_anomaly"))
    assert heldout.transaction_ids.tolist() == ["T5", "T6"]
    assert np.isfinite(heldout.features.to_numpy()).all()
    assert heldout.features.vendor_transaction_frequency.iloc[0] == 0


def test_feature_engineering_rejects_empty_or_unusable_amount_data() -> None:
    """Empty data and all-invalid training amounts fail with clear ValueErrors."""
    engineer = TransactionFeatureEngineer()
    with pytest.raises(ValueError, match="empty"):
        engineer.fit(sample_transactions().iloc[:0])
    invalid = sample_transactions().assign(amount=np.nan)
    with pytest.raises(ValueError, match="valid numeric"):
        engineer.fit(invalid)


def test_isolation_forest_training_scoring_and_reproducibility(tmp_path: Path) -> None:
    """Fixed random state yields matching scores, flags, and saved/loaded predictions."""
    features = TransactionFeatureEngineer().fit_transform(sample_transactions()).features
    first = AnomalyDetector(contamination=0.2, random_state=17, n_estimators=80).fit(features)
    second = AnomalyDetector(contamination=0.2, random_state=17, n_estimators=80).fit(features)
    first_result, second_result = first.predict(features), second.predict(features)
    pd.testing.assert_frame_equal(first_result, second_result)
    assert set(first_result.columns) == {"predicted_anomaly", "anomaly_score"}
    assert np.isfinite(first_result.anomaly_score).all()
    path = first.save(tmp_path / "models" / "forest.joblib")
    restored = AnomalyDetector.load(path)
    pd.testing.assert_frame_equal(first_result, restored.predict(features))


def test_detector_rejects_label_ids_invalid_and_empty_inputs() -> None:
    """Labels/IDs cannot become features; empty and nonfinite inputs are handled."""
    with pytest.raises(ValueError, match="empty"):
        AnomalyDetector().fit(pd.DataFrame())
    with pytest.raises(ValueError, match="label"):
        AnomalyDetector().fit(pd.DataFrame({"is_anomaly": [0, 1], "x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="identifiers"):
        AnomalyDetector().fit(pd.DataFrame({"transaction_id": ["a", "b"], "x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="missing or infinite"):
        AnomalyDetector().fit(pd.DataFrame({"x": [1.0, np.nan]}))
    features = TransactionFeatureEngineer().fit_transform(sample_transactions()).features
    detector = AnomalyDetector().fit(features)
    empty = detector.predict(features.iloc[:0])
    assert empty.empty and list(empty.columns) == ["predicted_anomaly", "anomaly_score"]


def test_evaluation_metrics_calculate_minority_class_performance() -> None:
    """Precision, recall, F1, confusion matrix and ranking metrics are numeric."""
    metrics = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.7, 0.4, 0.9])
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["confusion_matrix_labels_0_1"] == [[1, 1], [1, 1]]
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert metrics["average_precision"] is not None
    assert "rare" in metrics["class_imbalance_note"]


def test_temporal_model_evaluation_never_uses_labels_for_features() -> None:
    """Chronological holdout evaluates later labels while fitting only earlier rows."""
    rows = []
    for year in (2025, 2026):
        for index in range(20):
            rows.append({
                "transaction_id": f"{year}-{index}", "vendor_id": f"V{index % 4}",
                "transaction_date": f"{year}-02-{index + 1:02d}",
                "transaction_type": "OUTFLOW", "amount": 50_000.0 if year == 2026 and index < 2 else 100.0 + index,
                "currency": "INR", "status": "COMPLETED",
                "is_anomaly": int(year == 2026 and index < 2),
            })
    metrics = evaluate_isolation_forest(pd.DataFrame(rows), n_estimators=30)
    assert metrics["train_rows"] == 20 and metrics["test_rows"] == 20
    assert metrics["label_used_for_fit_or_features"] is False
    assert metrics["actual_class_counts"]["1"] == 2
    assert metrics["roc_auc"] is not None


def test_default_contamination_reduces_holdout_false_positives() -> None:
    """Benchmark-matched contamination greatly reduces false alarms while retaining recall."""
    labeled = read_transactions(include_labels=True)
    calibrated = evaluate_isolation_forest(labeled)
    automatic = evaluate_isolation_forest(labeled, contamination="auto")
    calibrated_matrix = calibrated["confusion_matrix_labels_0_1"]
    automatic_matrix = automatic["confusion_matrix_labels_0_1"]
    assert calibrated["precision"] >= 0.85
    assert calibrated["recall"] >= 0.9
    assert calibrated_matrix[0][1] <= 5
    assert calibrated_matrix[0][1] < automatic_matrix[0][1] / 100


def test_visualizations_save_all_expected_figures(tmp_path: Path) -> None:
    """Visualization function writes the requested five PNGs to a separate output folder."""
    predictions = pd.DataFrame({
        "transaction_id": ["T1", "T2", "T3"], "vendor_id": ["V1", "V1", "V2"],
        "amount": [100.0, 9000.0, 300.0], "anomaly_score": [0.1, 0.9, 0.2],
        "predicted_anomaly": [False, True, False],
    })
    images = create_visualizations(predictions, tmp_path / "visualizations")
    assert len(images) == 5 and all(path.is_file() for path in images)


def test_anomaly_explanation_uses_actual_comparisons_and_cautious_language() -> None:
    """Flags are explained as potential anomalies with vendor historical context."""
    message = explain_transaction(
        {"amount": 900.0, "currency": "INR"},
        {"vendor_history_median_amount": 100.0, "vendor_history_transaction_count": 12,
         "vendor_robust_amount_deviation": 4.0, "global_robust_amount_deviation": 0.5},
        True,
    )
    assert "Potential anomaly" in message
    assert "9.0×" in message
    assert "training-period median" in message
    assert "not a finding of fraud" in message
    assert "did not flag" in explain_transaction({}, {}, False)


def test_anomaly_interpretability_returns_observed_context_not_attribution() -> None:
    evidence = anomaly_feature_evidence({
        "transaction_id": "T-SYN-1", "predicted_anomaly": True, "anomaly_score": 0.68,
        "amount": 300.0, "currency": "INR", "vendor_history_median_amount": 100.0,
        "overall_training_median_amount": 125.0, "vendor_history_transaction_count": 9,
        "vendor_robust_amount_deviation": 3.5, "global_robust_amount_deviation": 2.1,
        "transaction_type": "OUTFLOW", "status": "COMPLETED",
    })
    assert evidence["amount_multiple_of_vendor_median"] == 3.0
    assert evidence["vendor_robust_amount_deviation"] == 3.5
    assert evidence["score_is_probability"] is False
    assert evidence["potential_anomaly"] is True


def test_database_access_omits_label_unless_requested() -> None:
    """Read-only data access keeps evaluation labels opt-in."""
    operational = read_transactions(include_labels=False)
    labeled = read_transactions(include_labels=True)
    assert len(operational) == 10_000
    assert "is_anomaly" not in operational
    assert labeled.is_anomaly.sum() == 50


def test_end_to_end_pipeline_saves_outputs_without_touching_database(tmp_path: Path) -> None:
    """Training and saved-model scoring preserve IDs and reproducibly save results."""
    model = tmp_path / "models" / "forest.joblib"
    output_dir = tmp_path / "reports"
    trained = run_anomaly_pipeline(model_path=model, output_dir=output_dir, train=True,
                                   contamination="auto", random_state=42, n_estimators=80,
                                   make_plots=False, evaluate=False)
    scored = run_anomaly_pipeline(model_path=model, output_dir=output_dir, train=False,
                                  make_plots=False, evaluate=False)
    assert trained["row_count"] == 10_000
    assert trained["predictions"].transaction_id.nunique() == 10_000
    assert "is_anomaly" not in trained["predictions"].columns
    pd.testing.assert_series_equal(trained["predictions"].anomaly_score,
                                   scored["predictions"].anomaly_score, check_names=False)
    assert trained["predictions_path"].is_file() and model.is_file()
    after = _snapshot_hashes()
    assert after == INITIAL_HASHES
