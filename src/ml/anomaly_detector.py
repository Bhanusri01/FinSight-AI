"""Reproducible Isolation Forest training, scoring, and joblib persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

Contamination = float | Literal["auto"]
DEFAULT_CONTAMINATION = 0.005
MODEL_VERSION = "isolation-forest-v2"


class AnomalyDetector:
    """Isolation Forest wrapper with explicit validation and stable score meaning."""

    def __init__(self, contamination: Contamination = DEFAULT_CONTAMINATION, random_state: int = 42,
                 n_estimators: int = 200) -> None:
        if contamination != "auto":
            if isinstance(contamination, bool) or not isinstance(contamination, (int, float)):
                raise ValueError("contamination must be 'auto' or a number in (0, 0.5].")
            if not 0 < float(contamination) <= 0.5:
                raise ValueError("contamination must be 'auto' or a number in (0, 0.5].")
        if n_estimators < 1:
            raise ValueError("n_estimators must be positive.")
        self.contamination = contamination
        self.random_state = int(random_state)
        self.n_estimators = int(n_estimators)
        self.model = IsolationForest(contamination=contamination, random_state=self.random_state,
                                     n_estimators=self.n_estimators, n_jobs=1)
        self.is_fitted = False
        self.feature_columns_: tuple[str, ...] = ()
        self.model_version = MODEL_VERSION

    @staticmethod
    def _validate_features(features: pd.DataFrame) -> np.ndarray:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("Model features must be provided as a pandas DataFrame.")
        if "is_anomaly" in features.columns:
            raise ValueError("The existing anomaly label must not be used as a model feature.")
        if "transaction_id" in features.columns:
            raise ValueError("Transaction identifiers are for traceability, not model features.")
        if features.empty or features.shape[1] == 0:
            raise ValueError("Cannot process an empty dataset or feature matrix.")
        try:
            matrix = features.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("All model features must be numerical.") from exc
        if not np.isfinite(matrix).all():
            raise ValueError("Model features must not contain missing or infinite values.")
        return matrix

    def fit(self, features: pd.DataFrame) -> "AnomalyDetector":
        """Train Isolation Forest on feature values only (never labels or IDs)."""
        matrix = self._validate_features(features)
        if len(matrix) < 2:
            raise ValueError("At least two transactions are required to train Isolation Forest.")
        self.model.fit(matrix)
        self.feature_columns_ = tuple(str(column) for column in features.columns)
        self.is_fitted = True
        return self

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return binary flags and scores; larger anomaly_score means less typical."""
        if not self.is_fitted:
            raise ValueError("Train or load the anomaly detector before calling predict().")
        if tuple(str(column) for column in features.columns) != self.feature_columns_:
            raise ValueError("Prediction feature columns do not match the trained model.")
        matrix = self._validate_features(features) if not features.empty else np.empty((0, len(self.feature_columns_)))
        if len(matrix) == 0:
            return pd.DataFrame({"predicted_anomaly": pd.Series(dtype=bool),
                                 "anomaly_score": pd.Series(dtype=float)}, index=features.index)
        predicted = self.model.predict(matrix) == -1
        # score_samples is lower for unusual points; negate it to make higher = more unusual.
        scores = -self.model.score_samples(matrix)
        return pd.DataFrame({"predicted_anomaly": predicted.astype(bool),
                             "anomaly_score": scores.astype(float)}, index=features.index)

    @property
    def configuration(self) -> dict:
        """Report fitted model configuration and version."""
        return {"model_version": self.model_version, "algorithm": "IsolationForest",
                "contamination": self.contamination, "random_state": self.random_state,
                "n_estimators": self.n_estimators, "feature_count": len(self.feature_columns_),
                "feature_columns": list(self.feature_columns_)}

    def save(self, path: Path) -> Path:
        """Persist the fitted sklearn estimator and configuration using joblib."""
        if not self.is_fitted:
            raise ValueError("Cannot save an untrained anomaly detector.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "configuration": self.configuration}, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "AnomalyDetector":
        """Restore a previously saved detector from a trusted local artifact."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Anomaly model artifact was not found: {path}")
        payload = joblib.load(path)
        config = payload["configuration"]
        detector = cls(config["contamination"], config["random_state"], config["n_estimators"])
        detector.model = payload["model"]
        detector.feature_columns_ = tuple(config["feature_columns"])
        detector.model_version = config["model_version"]
        detector.is_fitted = True
        return detector
