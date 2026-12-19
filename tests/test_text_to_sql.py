"""Security, execution, generation, and immutability tests for Text-to-SQL."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly
from src.text_to_sql.sql_executor import SQLExecutor
from src.text_to_sql.sql_generator import SQLGenerationResult, SQLGenerator
from src.text_to_sql.sql_validator import SQLValidator
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

ROOT = Path(__file__).resolve().parents[1]
CSV_PATHS = sorted((ROOT / "data" / "raw").glob("*.csv"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


DATABASE_HASH_AT_START = _sha256(DB_PATH)
CSV_HASHES_AT_START = {path: _sha256(path) for path in CSV_PATHS}


def _row_counts() -> dict[str, int]:
    connection = connect_readonly(DB_PATH)
    try:
        return {table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                for table in ("vendors", "transactions", "payments", "cash_balances")}
    finally:
        connection.close()


UNSAFE_SQL = [
    "DELETE FROM vendors",
    "UPDATE vendors SET country = 'Elsewhere' WHERE vendor_id = 'V0001'",
    "DROP TABLE vendors",
    "INSERT INTO vendors (vendor_id) VALUES ('X')",
    "SELECT * FROM vendors; DROP TABLE vendors",
    "PRAGMA table_info(vendors)",
    "SELECT * FROM secret_customer_data",
    "SELECT * FROM sqlite_master",
    "SELECT * FROM vendors -- bypass validation",
    "SELECT * FROM vendors /* hidden */",
    "SELECT vendor_id FROM vendors WHERE vendor_id = 'x' OR 1 = 1",
    "SELECT vendor_id FROM vendors WHERE vendor_id = 'V0001'",
    "SELECT load_extension(:path) FROM vendors",
    "SELECT readfile(:path) FROM vendors",
    "SELECT missing_column FROM vendors",
    "SELECT v.vendor_id FROM vendors AS v JOIN payments AS p ON v.vendor_id=p.vendor_id WHERE vendor_id=:id",
]


@pytest.mark.parametrize("sql", UNSAFE_SQL)
def test_validator_rejects_unsafe_or_invalid_sql(sql: str) -> None:
    """Destructive statements, injection forms, internal tables, and bad schema fail closed."""
    validation = SQLValidator().validate(sql, {"path": "ignored", "id": "V0001"})
    assert not validation.valid
    assert validation.error


def test_invalid_sql_never_reaches_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid generated query is stopped by pipeline validation before execution."""
    class MaliciousGenerator:
        def generate(self, question: str) -> SQLGenerationResult:
            return SQLGenerationResult(True, sql="DELETE FROM vendors", parameters={})

    class ExecutionSpy:
        called = False

        def execute(self, sql: str, parameters: dict | None = None):
            self.called = True
            raise AssertionError("Unsafe SQL reached execution")

    spy = ExecutionSpy()
    pipeline = TextToSQLPipeline(generator=MaliciousGenerator(), executor=spy)  # type: ignore[arg-type]
    response = pipeline.ask("Remove vendors")
    assert response["validation_status"] == "failed"
    assert response["execution_status"] == "not_run"
    assert not spy.called


def test_read_only_execution_returns_structured_rows_and_empty_results() -> None:
    """Executor returns table metadata and safely handles zero-row queries."""
    executor = SQLExecutor(max_rows=10)
    result = executor.execute("SELECT COUNT(*) AS vendor_count FROM vendors")
    assert result.success and result.columns == ["vendor_count"]
    assert result.rows == [{"vendor_count": 100}]
    empty = executor.execute("SELECT payment_id FROM payments WHERE vendor_id = :id", {"id": "none"})
    assert empty.success and empty.columns == ["payment_id"] and empty.rows == []


def test_executor_applies_row_cap_and_timeout() -> None:
    """Executor enforces result limits and interrupts queries exceeding timeout."""
    capped = SQLExecutor(max_rows=3).execute("SELECT vendor_id FROM vendors ORDER BY vendor_id")
    assert capped.success and len(capped.rows) == 3 and capped.truncated
    timed = SQLExecutor(max_rows=10, query_timeout_seconds=0.001).execute(
        "SELECT COUNT(*) AS total FROM transactions AS a CROSS JOIN transactions AS b"
    )
    assert not timed.success and "time limit" in (timed.error or "")


def test_missing_api_key_returns_configuration_message(
    monkeypatch: pytest.MonkeyPatch, isolated_missing_llm_configuration,
) -> None:
    """No credentials produce a clear failure instead of fabricated SQL."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("src.text_to_sql.sql_generator.load_dotenv", lambda *args, **kwargs: None)
    result = SQLGenerator().generate("How many transactions?")
    assert not result.success and not result.sql
    assert "OPENAI_API_KEY" in (result.error or "")


def test_generation_provider_receives_live_inspected_schema() -> None:
    """Mock generation prompt contains the actual table and key definitions."""
    class SchemaCaptureProvider:
        prompt = ""
        system_prompt = ""

        def generate(self, system_prompt: str, user_prompt: str) -> str:
            self.prompt = user_prompt
            self.system_prompt = system_prompt
            return json.dumps({"sql": "SELECT COUNT(*) AS n FROM transactions", "parameters": {}})

    provider = SchemaCaptureProvider()
    generated = SQLGenerator(provider=provider).generate("How many transactions?")
    prompt = json.loads(provider.prompt)
    tables = {table["name"]: table for table in prompt["schema"]}
    assert generated.success
    assert "transaction_id" in {column["name"] for column in tables["transactions"]["columns"]}
    assert tables["transactions"]["primary_keys"] == ["transaction_id"]
    assert any(key["referenced_table"] == "vendors" for key in tables["payments"]["foreign_keys"])
    normalized_system_prompt = " ".join(provider.system_prompt.split())
    assert "never sum amounts across currencies" in normalized_system_prompt
    assert "inclusive start and exclusive end" in normalized_system_prompt


def test_invalid_sql_never_opens_execution_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Malformed and prohibited SQL is rejected before a SQLite execution connection opens."""
    executor = SQLExecutor()
    def connection_must_not_open(*args, **kwargs):
        raise AssertionError("Rejected SQL reached SQLite execution")
    monkeypatch.setattr("src.text_to_sql.sql_executor.connect_readonly", connection_must_not_open)
    for sql in UNSAFE_SQL:
        result = executor.execute(sql, {"path": "ignored", "id": "V0001"})
        assert not result.success


def test_sql_parameters_and_placeholder_values_are_checked() -> None:
    """Named bindings are required and model values remain separate from SQL."""
    validator = SQLValidator()
    assert validator.validate("SELECT vendor_id FROM vendors WHERE vendor_id=:vendor_id",
                              {"vendor_id": "V0001"}).valid
    assert not validator.validate("SELECT vendor_id FROM vendors WHERE vendor_id=:vendor_id", {}).valid
    assert not validator.validate("SELECT vendor_id FROM vendors WHERE vendor_id=:vendor_id",
                                  {"vendor_id": "x", "extra": "y"}).valid


def test_database_and_source_csv_hashes_remain_unchanged() -> None:
    """After query and security tests the database and all input CSVs are byte-identical."""
    assert _sha256(DB_PATH) == DATABASE_HASH_AT_START
    assert {path: _sha256(path) for path in CSV_PATHS} == CSV_HASHES_AT_START
    assert _row_counts() == {"vendors": 100, "transactions": 10_000, "payments": 2_000,
                             "cash_balances": 24}
