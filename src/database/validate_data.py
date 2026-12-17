"""Validate generated synthetic financial CSV datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
CATEGORIES = {"Technology", "Consulting", "Logistics", "Utilities", "Marketing", "Office Supplies"}


def validate_data(data_dir: Path = RAW_DIR) -> list[tuple[str, bool, str]]:
    """Run dataset and relationship checks; return named results and detail."""
    vendors = pd.read_csv(data_dir / "vendors.csv")
    transactions = pd.read_csv(data_dir / "transactions.csv")
    payments = pd.read_csv(data_dir / "payments.csv")
    cash = pd.read_csv(data_dir / "cash_balances.csv")
    results: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        results.append((name, bool(condition), detail))

    for label, frame, count in [("vendors", vendors, 100), ("transactions", transactions, 10_000),
                                ("payments", payments, 2_000), ("cash_balances", cash, 24)]:
        check(f"{label} record count", len(frame) == count, f"found {len(frame)}, expected {count}")
        checked_frame = frame.drop(columns=["payment_date"]) if label == "payments" else frame
        missing_cells = int(checked_frame.isna().sum().sum())
        check(f"{label} missing values", missing_cells == 0,
              f"{missing_cells} missing cells outside permitted unpaid payment dates")
    # payment_date is intentionally null for unpaid payments.
    check("payments missing values (permitted unpaid dates)",
          not payments.drop(columns=["payment_date"]).isna().any().any(),
          "only unpaid payment_date values may be null")
    for label, frame, key in [("vendors", vendors, "vendor_id"), ("transactions", transactions, "transaction_id"),
                              ("payments", payments, "payment_id")]:
        check(f"{label} unique IDs", frame[key].is_unique)
    known_vendors = set(vendors.vendor_id)
    check("transaction vendor references", transactions.vendor_id.isin(known_vendors).all())
    check("payment vendor references", payments.vendor_id.isin(known_vendors).all())
    check("vendor categories", vendors.category.isin(CATEGORIES).all())
    check("payment terms positive", vendors.payment_terms_days.gt(0).all())
    check("transaction statuses", transactions.status.isin({"COMPLETED", "PENDING", "FAILED"}).all())
    check("transaction types", transactions.transaction_type.isin({"INFLOW", "OUTFLOW"}).all())
    check("currencies", transactions.currency.isin({"INR", "USD", "EUR"}).all())
    check("anomaly labels", transactions.is_anomaly.isin({0, 1}).all())
    check("transaction amounts positive", pd.to_numeric(transactions.amount, errors="coerce").gt(0).all())
    check("payment amounts positive", pd.to_numeric(payments.amount, errors="coerce").gt(0).all())
    check("payment statuses", payments.payment_status.isin({"PAID", "PENDING", "OVERDUE"}).all())
    invoice, due = pd.to_datetime(payments.invoice_date), pd.to_datetime(payments.due_date)
    paid, status = pd.to_datetime(payments.payment_date), payments.payment_status
    check("payment date ordering", due.ge(invoice).all() and (paid.isna() | paid.ge(invoice)).all())
    check("payment status/date consistency",
          ((status == "PAID") == paid.notna()).all() and paid[status == "PAID"].ge(due[status == "PAID"]).all())
    expected_months = pd.date_range("2025-01-01", "2026-12-01", freq="MS")
    check("cash month coverage", list(pd.to_datetime(cash.month + "-01")) == list(expected_months))
    arithmetic = (cash.opening_balance + cash.total_inflows - cash.total_outflows).round(2)
    check("cash balance calculations", arithmetic.equals(cash.closing_balance.round(2)))
    check("cash balance continuity", cash.opening_balance.iloc[1:].reset_index(drop=True).equals(
          cash.closing_balance.iloc[:-1].reset_index(drop=True)))
    check("cash amounts positive", (cash[["opening_balance", "total_inflows", "total_outflows", "closing_balance"]] >= 0).all().all())
    return results


def main() -> int:
    """Print all validation outcomes and return a process exit code."""
    results = validate_data()
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}: {name}" + (f" — {detail}" if detail else ""))
    passed_count = sum(passed for _, passed, _ in results)
    print(f"\n{passed_count}/{len(results)} checks passed.")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
