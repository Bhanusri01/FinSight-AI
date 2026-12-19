"""Run guarded natural-language SQL against only the active AP snapshot."""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

from src.ap_payments import get_ap_payment_batch
from src.case_management import CASE_DB_PATH
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline


def run_ap_case_sql(
    question: str,
    batch_id: str,
    db_path: str | Path = CASE_DB_PATH,
) -> dict:
    """Copy one batch to a temporary one-table SQLite DB and query it read-only."""
    batch_data = get_ap_payment_batch(batch_id, db_path)
    if batch_data is None:
        raise ValueError("AP payment batch was not found.")
    if not question.strip():
        raise ValueError("Enter a question about this AP case.")

    with tempfile.TemporaryDirectory(prefix="finsight-ap-case-") as directory:
        query_db = Path(directory) / "ap_snapshot.sqlite"
        connection = sqlite3.connect(query_db)
        try:
            connection.execute(
                """CREATE TABLE ap_payment_records (
                    payment_id TEXT NOT NULL PRIMARY KEY,
                    vendor_id TEXT NOT NULL,
                    invoice_number TEXT NOT NULL,
                    invoice_date TEXT NOT NULL,
                    payment_date TEXT,
                    amount NUMERIC NOT NULL,
                    currency TEXT NOT NULL,
                    payment_status TEXT NOT NULL
                )"""
            )
            connection.executemany(
                """INSERT INTO ap_payment_records
                   (payment_id, vendor_id, invoice_number, invoice_date, payment_date,
                    amount, currency, payment_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        payment["payment_id"],
                        payment["vendor_id"],
                        payment["invoice_number"],
                        payment["invoice_date"],
                        payment["payment_date"],
                        payment["amount"],
                        payment["currency"],
                        payment["payment_status"],
                    )
                    for payment in batch_data["payments"]
                ],
            )
            connection.commit()
        finally:
            connection.close()

        result = TextToSQLPipeline(db_path=query_db).ask(question)

    return {
        **result,
        "scope": {
            "filename": batch_data["batch"]["filename"],
            "row_count": batch_data["batch"]["row_count"],
        },
        "scope_note": (
            "The guarded read-only query ran against a temporary database containing "
            "only this AP snapshot; the temporary database is removed after the query."
        ),
    }
