"""Read-only bounded SQLite query execution with defense-in-depth controls."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly
from src.text_to_sql.sql_validator import SAFE_FUNCTIONS, SQLValidator


@dataclass(frozen=True)
class ExecutionResult:
    """Safe query execution outcome with structured rows."""

    success: bool
    columns: list[str]
    rows: list[dict[str, Any]]
    truncated: bool = False
    error: str | None = None


class SQLExecutor:
    """Execute validated SQL on a read-only SQLite connection with strict limits."""

    def __init__(self, db_path: Path = DB_PATH, max_rows: int = 500,
                 query_timeout_seconds: float = 5.0, validator: SQLValidator | None = None) -> None:
        if max_rows < 1 or query_timeout_seconds <= 0:
            raise ValueError("max_rows and query_timeout_seconds must be positive")
        self.db_path = Path(db_path)
        self.max_rows = max_rows
        self.query_timeout_seconds = query_timeout_seconds
        self.validator = validator or SQLValidator(self.db_path, max_rows, query_timeout_seconds)

    def execute(self, sql: str, parameters: dict[str, Any] | None = None) -> ExecutionResult:
        """Validate then execute a SELECT; invalid statements never reach SQLite."""
        bound = dict(parameters or {})
        validation = self.validator.validate(sql, bound)
        if not validation.valid:
            return ExecutionResult(False, [], [], error=validation.error)
        try:
            query = sqlglot.parse_one(sql, read="sqlite")
            limit = query.args.get("limit")
            safe_cap = self.max_rows + 1
            if limit is None:
                query.set("limit", exp.Limit(expression=exp.Literal.number(safe_cap)))
            elif isinstance(limit.expression, exp.Placeholder):
                name = limit.expression.name
                bound[name] = min(bound[name], safe_cap)
            else:
                requested = int(limit.expression.this)
                if requested > safe_cap:
                    limit.set("expression", exp.Literal.number(safe_cap))
            executable_sql = query.sql(dialect="sqlite")
            connection = connect_readonly(self.db_path, timeout=self.query_timeout_seconds)
            connection.execute("PRAGMA query_only=ON")
            start = time.monotonic()

            def progress_handler() -> int:
                return int(time.monotonic() - start >= self.query_timeout_seconds)

            def authorize(action: int, arg1: str | None, arg2: str | None,
                          database: str | None, _source: str | None) -> int:
                if action == sqlite3.SQLITE_SELECT:
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_READ:
                    return (sqlite3.SQLITE_OK if arg1 and arg1.lower() in self.validator.allowed_tables
                            and database in (None, "main") else sqlite3.SQLITE_DENY)
                if action == sqlite3.SQLITE_FUNCTION:
                    function = (arg2 or arg1 or "").upper()
                    return sqlite3.SQLITE_OK if function in SAFE_FUNCTIONS else sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_DENY

            connection.set_progress_handler(progress_handler, 1_000)
            connection.set_authorizer(authorize)
            try:
                cursor = connection.execute(executable_sql, bound)
                columns = [description[0] for description in (cursor.description or [])]
                fetched = cursor.fetchmany(self.max_rows + 1)
                truncated = len(fetched) > self.max_rows
                rows = [dict(zip(columns, row)) for row in fetched[:self.max_rows]]
                return ExecutionResult(True, columns, rows, truncated=truncated)
            finally:
                connection.close()
        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                return ExecutionResult(False, [], [], error="Query exceeded the configured execution time limit.")
            return ExecutionResult(False, [], [], error="The query could not be completed safely.")
        except (sqlite3.Error, ValueError, TypeError):
            return ExecutionResult(False, [], [], error="The query could not be completed safely.")
