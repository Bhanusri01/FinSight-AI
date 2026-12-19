"""Batch-scoped AP anomaly triage for uploaded payment snapshots."""

from __future__ import annotations

import pandas as pd

from src.ap_payments import get_ap_payment_batch
from src.case_management import CASE_DB_PATH
from src.ml.anomaly_detector import AnomalyDetector
from src.ml.feature_engineering import TransactionFeatureEngineer

AP_MODEL_VERSION = "ap-isolation-forest-v1"
MINIMUM_AP_ROWS = 20
AP_CONTAMINATION = 0.05


def score_ap_payment_batch(
    batch_id: str,
    db_path: str = str(CASE_DB_PATH),
    *,
    minimum_rows: int = MINIMUM_AP_ROWS,
) -> dict:
    """Fit an unsupervised AP screening model to one snapshot and rank its rows.

    The uploaded snapshot is both the reference population and scoring input. This
    supports a transparent demo workflow, not a held-out performance claim.
    """
    batch_data = get_ap_payment_batch(batch_id, db_path)
    if batch_data is None:
        raise ValueError("AP payment batch was not found.")

    payments = batch_data["payments"]
    row_count = len(payments)
    base = {
        "status": "insufficient_data",
        "batch_id": batch_id,
        "row_count": row_count,
        "flagged_count": 0,
        "model_version": AP_MODEL_VERSION,
        "contamination": AP_CONTAMINATION,
        "findings": [],
        "related_findings": [],
        "caveat": (
            "This Isolation Forest is fit and scored on the same uploaded snapshot. "
            "Its scores are exploratory review signals, not calibrated risk probabilities "
            "or evidence of fraud."
        ),
    }
    if row_count < minimum_rows:
        return base

    frame = pd.DataFrame(payments)
    transactions = pd.DataFrame({
        "transaction_id": frame["payment_id"].astype(str),
        "vendor_id": frame["vendor_id"].astype(str),
        "transaction_date": frame["payment_date"].fillna(frame["invoice_date"]),
        "transaction_type": "AP_PAYMENT",
        "amount": pd.to_numeric(frame["amount"], errors="raise"),
        "currency": frame["currency"].astype(str),
        "status": frame["payment_status"].astype(str),
    })
    feature_engineer = TransactionFeatureEngineer()
    feature_set = feature_engineer.fit_transform(transactions)
    detector = AnomalyDetector(
        contamination=AP_CONTAMINATION,
        random_state=42,
        n_estimators=100,
    ).fit(feature_set.features)
    predictions = detector.predict(feature_set.features)
    scored = pd.concat(
        [
            feature_set.details.reset_index(drop=True),
            predictions.reset_index(drop=True),
            feature_set.context.drop(columns=["transaction_id"]).reset_index(drop=True),
        ],
        axis=1,
    )
    scored = scored.sort_values(
        ["predicted_anomaly", "anomaly_score"],
        ascending=[False, False],
        kind="stable",
    )

    findings = []
    for row in scored.loc[scored["predicted_anomaly"]].head(10).to_dict(orient="records"):
        findings.append({
            "payment_id": str(row["transaction_id"]),
            "vendor_id": str(row["vendor_id"]),
            "invoice_number": str(frame.loc[
                frame["payment_id"].astype(str) == str(row["transaction_id"]),
                "invoice_number",
            ].iloc[0]),
            "amount": float(row["amount"]),
            "currency": str(row["currency"]),
            "payment_status": str(row["status"]),
            "anomaly_score": float(row["anomaly_score"]),
            "vendor_history_median_amount": float(row["vendor_history_median_amount"]),
            "vendor_history_payment_count": int(row["vendor_history_transaction_count"]),
            "explanation": (
                "The Isolation Forest ranked this payment as less typical than the "
                "other rows in this uploaded snapshot. Review the source record."
            ),
        })

    return {
        **base,
        "status": "scored",
        "flagged_count": int(predictions["predicted_anomaly"].sum()),
        "findings": findings,
    }


def related_ap_anomaly_findings(
    result: dict,
    payment_ids: set[str],
) -> list[dict]:
    """Select model signals that refer to the case's payment records."""
    return [
        finding for finding in result.get("findings", [])
        if finding.get("payment_id") in payment_ids
    ]
