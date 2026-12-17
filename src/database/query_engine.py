"""Parameterized, reusable SQL queries for FinSight financial data."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.database.load_database import DB_PATH, create_database_engine


def _run(sql: str, params: dict[str, Any] | None = None, *, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Execute a fixed parameterized SELECT and return mapping rows."""
    engine = create_database_engine(db_path)
    try:
        with engine.connect() as connection:
            return [dict(row) for row in connection.execute(text(sql), params or {}).mappings().all()]
    finally:
        engine.dispose()


def total_inflows_and_outflows(start_date: date | None = None, end_date: date | None = None,
                               *, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return inflow and outflow sums grouped by currency for an optional date range."""
    return _run("""SELECT currency, transaction_type, SUM(amount) AS total_amount, COUNT(*) AS transaction_count
                  FROM transactions WHERE status = 'COMPLETED'
                  AND (:start_date IS NULL OR transaction_date >= :start_date)
                  AND (:end_date IS NULL OR transaction_date <= :end_date)
                  GROUP BY currency, transaction_type ORDER BY currency, transaction_type""",
                {"start_date": start_date.isoformat() if start_date else None,
                 "end_date": end_date.isoformat() if end_date else None}, db_path=db_path)


def monthly_cash_flow(*, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return monthly inflows, outflows, and net cash flow from transactions, grouped by currency."""
    return _run("""SELECT strftime('%Y-%m', transaction_date) AS month, currency,
                  SUM(CASE WHEN transaction_type = 'INFLOW' THEN amount ELSE 0 END) AS total_inflows,
                  SUM(CASE WHEN transaction_type = 'OUTFLOW' THEN amount ELSE 0 END) AS total_outflows,
                  SUM(CASE WHEN transaction_type = 'INFLOW' THEN amount ELSE -amount END) AS net_cash_flow
                  FROM transactions WHERE status = 'COMPLETED'
                  GROUP BY strftime('%Y-%m', transaction_date), currency ORDER BY month, currency""",
                db_path=db_path)


def top_vendors_by_transaction_volume(limit: int = 10, *, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return vendors ranked by number of transactions."""
    return _run("""SELECT v.vendor_id, v.vendor_name, COUNT(t.transaction_id) AS transaction_count
                  FROM vendors AS v JOIN transactions AS t ON t.vendor_id = v.vendor_id
                  GROUP BY v.vendor_id, v.vendor_name ORDER BY transaction_count DESC, v.vendor_id LIMIT :limit""",
                {"limit": limit}, db_path=db_path)


def top_vendors_by_payment_amount(limit: int = 10, *, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return vendors ranked by total payment amount."""
    return _run("""SELECT v.vendor_id, v.vendor_name, SUM(p.amount) AS total_payment_amount
                  FROM vendors AS v JOIN payments AS p ON p.vendor_id = v.vendor_id
                  GROUP BY v.vendor_id, v.vendor_name ORDER BY total_payment_amount DESC, v.vendor_id LIMIT :limit""",
                {"limit": limit}, db_path=db_path)


def overdue_payment_analysis(as_of_date: date | None = None, *, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return unpaid payments due on or before a parameterized analysis date."""
    return _run("""SELECT p.payment_id, p.vendor_id, v.vendor_name, p.invoice_date, p.due_date,
                  p.amount, p.payment_status, CAST(julianday(:as_of_date) - julianday(p.due_date) AS INTEGER) AS days_overdue
                  FROM payments AS p JOIN vendors AS v ON v.vendor_id = p.vendor_id
                  WHERE p.payment_status IN ('PENDING', 'OVERDUE') AND p.payment_date IS NULL
                  AND p.due_date < :as_of_date ORDER BY p.due_date, p.payment_id""",
                {"as_of_date": (as_of_date or date.today()).isoformat()}, db_path=db_path)


def unusual_transactions(min_amount: float = 100_000, *, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return labeled anomalies meeting a minimum amount threshold."""
    return _run("""SELECT transaction_id, vendor_id, transaction_date, transaction_type,
                  amount, currency, status FROM transactions
                  WHERE is_anomaly = 1 AND amount >= :min_amount ORDER BY amount DESC""",
                {"min_amount": min_amount}, db_path=db_path)


def monthly_closing_cash_balances(*, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Return each recorded monthly closing cash balance."""
    return _run("SELECT month, closing_balance FROM cash_balances ORDER BY month", db_path=db_path)
