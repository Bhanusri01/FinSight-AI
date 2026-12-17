"""Load the synthetic CSV datasets into an indexed SQLite database."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pandas as pd
from sqlalchemy import (
    Boolean, CheckConstraint, Date, ForeignKey, Index, Integer, Numeric, String,
    create_engine, event,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "finsight.db"


class Base(DeclarativeBase):
    """Base for FinSight SQLAlchemy tables."""


class Vendor(Base):
    """Vendor reference table."""

    __tablename__ = "vendors"
    vendor_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    vendor_name: Mapped[str] = mapped_column(String(200), nullable=False)
    country: Mapped[str] = mapped_column(String(100), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    payment_terms_days: Mapped[int] = mapped_column(Integer, nullable=False)


class Transaction(Base):
    """Financial transaction fact table."""

    __tablename__ = "transactions"
    transaction_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    vendor_id: Mapped[str] = mapped_column(ForeignKey("vendors.vendor_id"), nullable=False)
    transaction_date: Mapped[date] = mapped_column(Date, nullable=False)
    transaction_type: Mapped[str] = mapped_column(String(8), nullable=False)
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    status: Mapped[str] = mapped_column(String(12), nullable=False)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, nullable=False)
    __table_args__ = (
        CheckConstraint("amount > 0", name="ck_transactions_positive_amount"),
        Index("ix_transactions_date_type", "transaction_date", "transaction_type"),
        Index("ix_transactions_vendor_date", "vendor_id", "transaction_date"),
        Index("ix_transactions_anomaly", "is_anomaly"),
    )


class Payment(Base):
    """Vendor payment fact table."""

    __tablename__ = "payments"
    payment_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    vendor_id: Mapped[str] = mapped_column(ForeignKey("vendors.vendor_id"), nullable=False)
    invoice_date: Mapped[date] = mapped_column(Date, nullable=False)
    due_date: Mapped[date] = mapped_column(Date, nullable=False)
    payment_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    amount: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    payment_status: Mapped[str] = mapped_column(String(8), nullable=False)
    __table_args__ = (
        CheckConstraint("amount > 0", name="ck_payments_positive_amount"),
        Index("ix_payments_vendor", "vendor_id"),
        Index("ix_payments_due_status", "due_date", "payment_status"),
    )


class CashBalance(Base):
    """Monthly cash balance snapshot."""

    __tablename__ = "cash_balances"
    month: Mapped[date] = mapped_column(Date, primary_key=True)
    opening_balance: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    total_inflows: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    total_outflows: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)
    closing_balance: Mapped[Decimal] = mapped_column(Numeric(18, 2), nullable=False)


def create_database_engine(db_path: Path = DB_PATH) -> Engine:
    """Create an SQLite engine with foreign-key enforcement enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{db_path.as_posix()}", future=True)

    @event.listens_for(engine, "connect")
    def _enable_foreign_keys(connection: object, _record: object) -> None:
        cursor = connection.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def _records(data_dir: Path) -> tuple[list[dict[str, object]], ...]:
    """Read CSV rows and normalize dates and decimal values for SQLAlchemy."""
    vendors = pd.read_csv(data_dir / "vendors.csv").to_dict(orient="records")
    transactions = pd.read_csv(data_dir / "transactions.csv", parse_dates=["transaction_date"]).to_dict(orient="records")
    payments = pd.read_csv(data_dir / "payments.csv", parse_dates=["invoice_date", "due_date", "payment_date"]).to_dict(orient="records")
    cash = pd.read_csv(data_dir / "cash_balances.csv").to_dict(orient="records")
    for row in transactions:
        row["transaction_date"] = row["transaction_date"].date()
        row["amount"] = Decimal(str(row["amount"])).quantize(Decimal("0.01"))
        row["is_anomaly"] = bool(row["is_anomaly"])
    for row in payments:
        for key in ("invoice_date", "due_date", "payment_date"):
            value = row[key]
            row[key] = None if pd.isna(value) else value.date()
        row["amount"] = Decimal(str(row["amount"])).quantize(Decimal("0.01"))
    for row in cash:
        row["month"] = date.fromisoformat(f"{row['month']}-01")
        for key in ("opening_balance", "total_inflows", "total_outflows", "closing_balance"):
            row[key] = Decimal(str(row[key])).quantize(Decimal("0.01"))
    return vendors, transactions, payments, cash


def load_database(data_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> dict[str, int]:
    """Load CSV records idempotently in one transaction; return inserted counts.

    Existing primary keys are left unchanged, making repeated loads safe. All
    four inserts commit together; a failure rolls the transaction back.
    """
    records = _records(data_dir)
    engine = create_database_engine(db_path)
    inserted: dict[str, int] = {}
    try:
        Base.metadata.create_all(engine)
        with Session(engine) as session, session.begin():
            for model, rows in zip((Vendor, Transaction, Payment, CashBalance), records):
                before = session.query(model).count()
                if rows:
                    session.execute(model.__table__.insert().prefix_with("OR IGNORE"), rows)
                after = session.query(model).count()
                inserted[model.__tablename__] = after - before
    except (SQLAlchemyError, OSError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Database load failed; transaction rolled back: {exc}") from exc
    finally:
        engine.dispose()
    return inserted


def main() -> int:
    """Load production development database and report table counts."""
    try:
        counts = load_database()
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        return 1
    for table, count in counts.items():
        print(f"Loaded {count:,} new rows into {table}")
    print(f"Database: {DB_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
