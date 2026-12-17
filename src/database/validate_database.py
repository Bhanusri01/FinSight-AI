"""Check the SQL database against its source CSV datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import inspect, text

try:  # Support both ``python -m`` and direct script execution.
    from src.database.load_database import DB_PATH, RAW_DIR, create_database_engine
except ModuleNotFoundError:  # pragma: no cover - exercised by command-line invocation
    from load_database import DB_PATH, RAW_DIR, create_database_engine

TABLES = ("vendors", "transactions", "payments", "cash_balances")


def validate_database(db_path: Path = DB_PATH, data_dir: Path = RAW_DIR) -> list[tuple[str, bool, str]]:
    """Return named PASS/FAIL checks for schema, counts, integrity, nulls, and amounts."""
    expected = {table: len(pd.read_csv(data_dir / f"{table}.csv")) for table in TABLES}
    engine = create_database_engine(db_path)
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, bool(ok), detail))

    try:
        inspector = inspect(engine)
        existing = set(inspector.get_table_names())
        check("all required tables exist", set(TABLES) <= existing,
              f"found {', '.join(sorted(existing))}")
        with engine.connect() as connection:
            for table in TABLES:
                if table not in existing:
                    continue
                count = connection.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one()
                check(f"{table} record count", count == expected[table], f"found {count}, expected {expected[table]}")
                pk_cols = inspector.get_pk_constraint(table).get("constrained_columns", [])
                if pk_cols:
                    cols = ", ".join(f'"{column}"' for column in pk_cols)
                    unique = connection.execute(text(f'SELECT COUNT(*) = COUNT(DISTINCT {cols}) FROM "{table}"')).scalar_one()
                    check(f"{table} primary keys unique", bool(unique))
                null_columns = [col["name"] for col in inspector.get_columns(table) if not col["nullable"]]
                null_count = 0
                for column in null_columns:
                    null_count += connection.execute(text(f'SELECT COUNT(*) FROM "{table}" WHERE "{column}" IS NULL')).scalar_one()
                check(f"{table} required columns non-null", null_count == 0, f"{null_count} unexpected nulls")
            fk_rows = connection.execute(text("PRAGMA foreign_key_check")).all()
            check("foreign-key integrity", not fk_rows, f"{len(fk_rows)} violations")
            for table in ("transactions", "payments"):
                source = pd.read_csv(data_dir / f"{table}.csv")
                db_amounts = connection.execute(text(f'SELECT amount FROM "{table}" ORDER BY 1')).scalars().all()
                csv_amounts = sorted(round(float(value), 2) for value in source.amount)
                stored_amounts = sorted(round(float(value), 2) for value in db_amounts)
                check(f"{table} financial amounts preserved", stored_amounts == csv_amounts)
            source_cash = pd.read_csv(data_dir / "cash_balances.csv")
            db_cash = connection.execute(text("SELECT opening_balance, total_inflows, total_outflows, closing_balance FROM cash_balances ORDER BY month")).all()
            cash_ok = len(db_cash) == len(source_cash) and all(
                round(float(value), 2) == round(float(source_cash.iloc[i][column]), 2)
                for i, row in enumerate(db_cash)
                for value, column in zip(row, ("opening_balance", "total_inflows", "total_outflows", "closing_balance"))
            )
            check("cash financial amounts preserved", cash_ok)
    finally:
        engine.dispose()
    return results


def main() -> int:
    """Print validation checks and return nonzero on any failure."""
    results = validate_database()
    for name, passed, detail in results:
        print(f"{'PASS' if passed else 'FAIL'}: {name}" + (f" — {detail}" if detail else ""))
    count = sum(ok for _, ok, _ in results)
    print(f"\n{count}/{len(results)} database checks passed.")
    return 0 if count == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
