"""Tests for synthetic financial data generation and validation."""

from pathlib import Path

import pandas as pd

from src.database.generate_data import generate_all
from src.database.validate_data import validate_data


def test_generated_datasets_have_expected_counts_and_relationships(tmp_path: Path) -> None:
    """Generated tables have specified sizes and valid vendor references."""
    data = generate_all(tmp_path)
    assert {name: len(frame) for name, frame in data.items()} == {
        "vendors": 100, "transactions": 10_000, "payments": 2_000, "cash_balances": 24,
    }
    vendor_ids = set(data["vendors"].vendor_id)
    assert set(data["transactions"].vendor_id) <= vendor_ids
    assert set(data["payments"].vendor_id) <= vendor_ids
    assert data["transactions"].is_anomaly.sum() == 50


def test_validator_accepts_generated_files_and_detects_invalid_foreign_key(tmp_path: Path) -> None:
    """Validation passes generated data and fails on a broken vendor reference."""
    generate_all(tmp_path)
    assert all(passed for _, passed, _ in validate_data(tmp_path))
    transactions = pd.read_csv(tmp_path / "transactions.csv")
    transactions.loc[0, "vendor_id"] = "UNKNOWN"
    transactions.to_csv(tmp_path / "transactions.csv", index=False)
    checks = dict((name, passed) for name, passed, _ in validate_data(tmp_path))
    assert not checks["transaction vendor references"]


def test_cash_balances_are_continuous_and_reconcile(tmp_path: Path) -> None:
    """Cash balances reconcile and each month rolls forward exactly."""
    cash = generate_all(tmp_path)["cash_balances"]
    assert (cash.opening_balance + cash.total_inflows - cash.total_outflows).round(2).equals(cash.closing_balance)
    assert cash.opening_balance.iloc[1:].reset_index(drop=True).equals(cash.closing_balance.iloc[:-1].reset_index(drop=True))
