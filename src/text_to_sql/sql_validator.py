"""Fail-closed validation for read-only SQLite SELECT statements."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import inspect_schema

SAFE_FUNCTIONS = {
    "ABS", "AVG", "CAST", "COALESCE", "COUNT", "DATE", "DATETIME", "GROUP_CONCAT",
    "IFNULL", "IIF", "INSTR", "JULIANDAY", "LENGTH", "LOWER", "MAX", "MIN",
    "NULLIF", "REPLACE", "ROUND", "STRFTIME", "SUBSTR", "SUBSTRING", "SUM",
    "TIME", "TIME_TO_STR", "TS_OR_DS_TO_TIMESTAMP", "TRIM", "TYPEOF", "UPPER",
}
FORBIDDEN_NODE_TYPES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                        exp.Command, exp.Merge, exp.Transaction, exp.Commit, exp.Rollback)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome from validating a generated SQL query."""

    valid: bool
    error: str | None = None


def _has_comment(sql: str) -> bool:
    """Detect SQL line/block comments outside quoted strings and identifiers."""
    quote: str | None = None
    i = 0
    while i < len(sql):
        char = sql[i]
        if quote:
            if quote == "[" and char == "]":
                quote = None
            elif quote != "[" and char == quote:
                if i + 1 < len(sql) and sql[i + 1] == quote:
                    i += 1
                else:
                    quote = None
        elif char in ("'", '"', "`", "["):
            quote = char
        elif sql.startswith("--", i) or sql.startswith("/*", i):
            return True
        i += 1
    return False


class SQLValidator:
    """Validate a single SQLGlot-parsed SELECT against live DB schema and policy."""

    def __init__(self, db_path: Path = DB_PATH, max_rows: int = 500,
                 query_timeout_seconds: float = 5.0) -> None:
        if max_rows < 1 or query_timeout_seconds <= 0:
            raise ValueError("max_rows and query_timeout_seconds must be positive")
        self.db_path = Path(db_path)
        self.max_rows = max_rows
        self.query_timeout_seconds = query_timeout_seconds
        self.refresh_schema()

    def refresh_schema(self) -> None:
        """Reload allowlisted tables and columns from the actual database."""
        schema = inspect_schema(self.db_path)
        self.columns_by_table = {table.name.lower(): {column.name.lower() for column in table.columns}
                                 for table in schema}
        self.allowed_tables = set(self.columns_by_table)

    def validate(self, sql: str, parameters: dict[str, Any] | None = None) -> ValidationResult:
        """Accept only one safe SELECT using existing tables/columns and named binds."""
        if not isinstance(sql, str) or not sql.strip():
            return ValidationResult(False, "Provide a non-empty SQL SELECT query.")
        if _has_comment(sql):
            return ValidationResult(False, "SQL comments are not allowed.")
        try:
            statements = [statement for statement in sqlglot.parse(sql, read="sqlite") if statement is not None]
        except ParseError:
            return ValidationResult(False, "The query could not be parsed as valid SQLite SQL.")
        if len(statements) != 1:
            return ValidationResult(False, "Only one SQL statement is allowed.")
        query = statements[0]
        if not isinstance(query, exp.Select):
            return ValidationResult(False, "Only read-only SELECT queries are allowed.")
        if query.args.get("with") or any(isinstance(node, (exp.Subquery, exp.Union, exp.Intersect, exp.Except))
                                          for node in query.walk()):
            return ValidationResult(False, "CTEs, nested queries, and set operations are not allowed.")
        if any(isinstance(node, FORBIDDEN_NODE_TYPES) for node in query.walk()):
            return ValidationResult(False, "The query contains a prohibited SQL operation.")

        tables = list(query.find_all(exp.Table))
        if not tables:
            return ValidationResult(False, "Queries must read from an allowlisted database table.")
        table_by_alias: dict[str, str] = {}
        for table in tables:
            name = table.name.lower()
            if table.db or table.catalog or name.startswith("sqlite_") or name not in self.allowed_tables:
                return ValidationResult(False, "The query references a table outside the database allowlist.")
            table_by_alias[table.alias_or_name.lower()] = name
            table_by_alias[name] = name

        aliases = {projection.alias.lower() for projection in query.expressions
                   if isinstance(projection, exp.Alias) and projection.alias}
        for column in query.find_all(exp.Column):
            if column.is_star:
                qualifier = column.table.lower()
                if qualifier and qualifier not in table_by_alias:
                    return ValidationResult(False, "The query references an unknown table alias.")
                continue
            column_name = column.name.lower()
            qualifier = column.table.lower()
            if qualifier:
                table_name = table_by_alias.get(qualifier)
                if table_name is None or column_name not in self.columns_by_table[table_name]:
                    return ValidationResult(False, "The query references an unknown table or column.")
            elif column_name not in aliases:
                matching_tables = [name for name in {table_by_alias[key] for key in table_by_alias}
                                   if column_name in self.columns_by_table[name]]
                if not matching_tables:
                    return ValidationResult(False, "The query references a column that does not exist.")
                if len(matching_tables) > 1:
                    return ValidationResult(False, "Qualify ambiguous columns with their table or alias.")

        for function in query.find_all(exp.Func):
            if isinstance(function, exp.Condition):
                continue
            name = function.name.upper() if isinstance(function, exp.Anonymous) else function.sql_name().upper()
            if name not in SAFE_FUNCTIONS:
                return ValidationResult(False, "The query uses a function that is not allowed.")

        # Constant comparisons such as 1=1 or 'x'='x' are a common injection bypass.
        for equality in query.find_all(exp.EQ):
            if isinstance(equality.this, exp.Literal) and isinstance(equality.expression, exp.Literal):
                return ValidationResult(False, "Constant comparisons are not allowed.")

        filter_roots = [clause.this for clause in query.find_all(exp.Where)]
        filter_roots.extend(clause.this for clause in query.find_all(exp.Having))
        filter_roots.extend(join.args["on"] for join in query.find_all(exp.Join) if join.args.get("on"))
        for root in filter_roots:
            for predicate in root.walk():
                if predicate.find_ancestor(exp.Case) is not None:
                    continue
                if isinstance(predicate, (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE,
                                          exp.Like, exp.ILike)):
                    sides = (predicate.this, predicate.expression)
                    for index, side in enumerate(sides):
                        other = sides[1 - index]
                        if isinstance(side, exp.Literal) and other.find(exp.Column) is not None:
                            return ValidationResult(False, "Filter values must be supplied as named parameters.")
                elif isinstance(predicate, exp.In):
                    if any(isinstance(value, exp.Literal) for value in predicate.expressions):
                        return ValidationResult(False, "Filter values must be supplied as named parameters.")
                elif isinstance(predicate, exp.Between):
                    if isinstance(predicate.args.get("low"), exp.Literal) or isinstance(predicate.args.get("high"), exp.Literal):
                        return ValidationResult(False, "Filter values must be supplied as named parameters.")

        binds = list(query.find_all(exp.Placeholder))
        bind_names = [bind.name for bind in binds]
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or "") for name in bind_names):
            return ValidationResult(False, "Use named parameters such as :value for query inputs.")
        supplied = set((parameters or {}).keys())
        if set(bind_names) != supplied or len(bind_names) != len(set(bind_names)):
            return ValidationResult(False, "Query parameters do not match the named SQL parameters.")

        limit = query.args.get("limit")
        if limit is not None:
            value = limit.expression
            if isinstance(value, exp.Placeholder):
                requested = (parameters or {}).get(value.name)
                if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
                    return ValidationResult(False, "LIMIT must use a positive integer parameter.")
            elif isinstance(value, exp.Literal) and value.is_int:
                if int(value.this) < 1:
                    return ValidationResult(False, "LIMIT must be a positive integer.")
            else:
                return ValidationResult(False, "LIMIT must be a positive integer or named parameter.")
        return ValidationResult(True)
