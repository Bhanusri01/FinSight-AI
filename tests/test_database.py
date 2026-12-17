"""Temporary-database tests for loading and querying synthetic finance data."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from src.database.load_database import create_database_engine, load_database
from src.database.query_engine import (
    monthly_cash_flow,
    monthly_closing_cash_balances,
    overdue_payment_analysis,
    top_vendors_by_payment_amount,
    top_vendors_by_transaction_volume,
    total_inflows_and_outflows,
    unusual_transactions,
)
from src.database.validate_database import validate_database

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "raw"


def test_database_creation_loading_and_duplicate_prevention(tmp_path: Path) -> None:
    """All CSV rows load once and a repeated load inserts no duplicates."""
    db_path = tmp_path / "first.db"
    first = load_database(SOURCE_DIR, db_path)
    second = load_database(SOURCE_DIR, db_path)
    assert first == {"vendors": 100, "transactions": 10_000, "payments": 2_000, "cash_balances": 24}
    assert second == {"vendors": 0, "transactions": 0, "payments": 0, "cash_balances": 0}
    checks = validate_database(db_path, SOURCE_DIR)
    assert checks and all(ok for _, ok, _ in checks)


def test_parameterized_query_results(tmp_path: Path) -> None:
    """Query functions return valid, bounded, and expected result sets."""
    db_path = tmp_path / "queries.db"
    load_database(SOURCE_DIR, db_path)
    totals = total_inflows_and_outflows(db_path=db_path)
    assert {row["transaction_type"] for row in totals} == {"INFLOW", "OUTFLOW"}
    assert monthly_cash_flow(db_path=db_path)
    assert len(top_vendors_by_transaction_volume(5, db_path=db_path)) == 5
    assert len(top_vendors_by_payment_amount(5, db_path=db_path)) == 5
    assert all(row["days_overdue"] > 0 for row in overdue_payment_analysis(db_path=db_path))
    assert len(unusual_transactions(db_path=db_path)) == 50
    assert len(monthly_closing_cash_balances(db_path=db_path)) == 24


def test_foreign_keys_reject_invalid_vendor(tmp_path: Path) -> None:
    """SQLite foreign-key enforcement rejects references to unknown vendors."""
    db_path = tmp_path / "foreign.db"
    load_database(SOURCE_DIR, db_path)
    engine = create_database_engine(db_path)
    try:
        try:
            with engine.begin() as connection:
                connection.execute(text("INSERT INTO vendors VALUES ('VNEW', 'Synthetic', 'India', 'Technology', 30)"))
                connection.execute(text("INSERT INTO transactions VALUES ('TBAD', 'UNKNOWN', '2025-01-01', 'OUTFLOW', 12.34, 'INR', 'COMPLETED', 0)"))
        except Exception:
            pass
        else:
            raise AssertionError("Invalid vendor foreign key was accepted")
    finally:
        engine.dispose()


def test_validator_detects_wrong_record_count(tmp_path: Path) -> None:
    """Database validation reports mismatched CSV/database row counts."""
    db_path = tmp_path / "validation.db"
    load_database(SOURCE_DIR, db_path)
    altered = tmp_path / "csv"
    shutil.copytree(SOURCE_DIR, altered)
    transactions = pd.read_csv(altered / "transactions.csv").iloc[:-1]
    transactions.to_csv(altered / "transactions.csv", index=False)
    checks = dict((name, ok) for name, ok, _ in validate_database(db_path, altered))
    assert not checks["transactions record count"]
