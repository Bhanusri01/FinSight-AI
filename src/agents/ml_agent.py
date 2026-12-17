"""Adapter for saved Isolation Forest scoring without per-question retraining."""

from __future__ import annotations

from typing import Any, Callable

import pandas as pd

from src.ml.anomaly_pipeline import MODEL_PATH, OUTPUT_DIR, run_anomaly_pipeline


class AnomalyInvestigationAgent:
    """Score transactions with the persisted model and return potential anomalies."""

    def __init__(self, scorer: Callable[..., dict] = run_anomaly_pipeline,
                 model_path=MODEL_PATH, output_dir=OUTPUT_DIR, limit: int = 20) -> None:
        self.scorer = scorer
        self.model_path = model_path
        self.output_dir = output_dir
        self.limit = limit

    def run(self, question: str) -> dict[str, Any]:
        """Load and score with the persisted pipeline; explicitly avoid retraining."""
        result = self.scorer(model_path=self.model_path, output_dir=self.output_dir,
                             train=False, make_plots=False, evaluate=False)
        predictions: pd.DataFrame = result["predictions"]
        flagged = predictions.loc[predictions["predicted_anomaly"].astype(bool)].copy()
        flagged = flagged.sort_values("anomaly_score", ascending=False).head(self.limit)
        records = flagged.to_dict(orient="records")
        for record in records:
            record["interpretation"] = "Potential anomaly flagged by the Isolation Forest; this is not confirmed fraud."
        return {"row_count": int(result["row_count"]), "flagged_count": int(result["flagged_count"]),
                "model_path": str(result["model_path"]), "model_version": result["configuration"].get("model_version"),
                "findings": records, "question": question,
                "caveat": "Model flags indicate unusual patterns and are not evidence of fraud."}
