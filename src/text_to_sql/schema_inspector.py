"""Read-only dynamic SQLite schema discovery for query-generation context."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from src.database.load_database import DB_PATH

TABLE_DESCRIPTIONS = {
    "vendors": "Vendor directory and payment terms.",
    "transactions": "Individual inflow and outflow transactions, including status and anomaly label.",
    "payments": "Vendor invoices and payment status, including optional payment date.",
    "cash_balances": "Monthly opening balance, aggregate inflows/outflows, and closing balance.",
}


@dataclass(frozen=True)
class ColumnSchema:
    """A column's actual SQLite definition."""

    name: str
    data_type: str
    not_null: bool
    primary_key_position: int


@dataclass(frozen=True)
class ForeignKeySchema:
    """A foreign key reported by SQLite."""

    column: str
    referenced_table: str
    referenced_column: str


@dataclass(frozen=True)
class TableSchema:
    """A database table and its discovered structure."""

    name: str
    description: str
    columns: tuple[ColumnSchema, ...]
    primary_keys: tuple[str, ...]
    foreign_keys: tuple[ForeignKeySchema, ...]


def connect_readonly(db_path: Path = DB_PATH, *, timeout: float = 5.0) -> sqlite3.Connection:
    """Open an existing SQLite database read-only; never create a missing DB."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("The configured financial database does not exist.")
    connection = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=timeout)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    connection.execute("PRAGMA trusted_schema=OFF")
    return connection


def inspect_schema(db_path: Path = DB_PATH) -> tuple[TableSchema, ...]:
    """Discover table names, column types, keys, and relationships dynamically."""
    connection = connect_readonly(db_path)
    try:
        tables = [row["name"] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        inspected: list[TableSchema] = []
        for table in tables:
            escaped = table.replace('"', '""')
            columns = [ColumnSchema(
                name=row["name"], data_type=row["type"] or "",
                not_null=bool(row["notnull"]), primary_key_position=int(row["pk"]),
            ) for row in connection.execute(f'PRAGMA table_info("{escaped}")')]
            keys = [ForeignKeySchema(
                column=row["from"], referenced_table=row["table"],
                referenced_column=row["to"],
            ) for row in connection.execute(f'PRAGMA foreign_key_list("{escaped}")')]
            inspected.append(TableSchema(
                name=table, description=TABLE_DESCRIPTIONS.get(table, "Database table."),
                columns=tuple(columns),
                primary_keys=tuple(col.name for col in sorted(columns, key=lambda c: c.primary_key_position)
                                   if col.primary_key_position),
                foreign_keys=tuple(keys),
            ))
        return tuple(inspected)
    finally:
        connection.close()


def schema_as_dict(db_path: Path = DB_PATH) -> list[dict]:
    """Return a JSON-friendly schema representation for prompts and clients."""
    return [asdict(table) for table in inspect_schema(db_path)]
