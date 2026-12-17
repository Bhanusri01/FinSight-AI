"""Read transaction records from the existing SQLite database without writes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly
from src.ml.feature_engineering import LABEL_COLUMN


def read_transactions(db_path: Path = DB_PATH, *, include_labels: bool = False) -> pd.DataFrame:
    """Read transactions in stable ID order; labels are opt-in for evaluation only."""
    connection = connect_readonly(db_path)
    try:
        data = pd.read_sql_query('SELECT * FROM "transactions" ORDER BY "transaction_id"', connection)
    finally:
        connection.close()
    if not include_labels and LABEL_COLUMN in data.columns:
        data = data.drop(columns=[LABEL_COLUMN])
    return data


def get_flagged_transactions(predictions: pd.DataFrame, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Retrieve source transaction details for flagged prediction identifiers."""
    if "transaction_id" not in predictions or "predicted_anomaly" not in predictions:
        raise ValueError("Predictions must include transaction_id and predicted_anomaly columns.")
    flagged_ids = predictions.loc[predictions.predicted_anomaly.astype(bool), "transaction_id"]
    records = read_transactions(db_path, include_labels=False)
    return records.loc[records.transaction_id.isin(flagged_ids)].copy().reset_index(drop=True)
