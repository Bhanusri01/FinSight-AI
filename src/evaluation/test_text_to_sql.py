"""Deterministic text-to-SQL evaluation questions for the existing SQLite data."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.database.load_database import DB_PATH
from src.text_to_sql.schema_inspector import connect_readonly
from src.text_to_sql.sql_executor import SQLExecutor
from src.text_to_sql.sql_generator import SQLGenerator
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline


@dataclass(frozen=True)
class SQLQuestionCase:
    """Question and expected parameterized SQLite query for a local test provider."""

    question: str
    sql: str
    parameters: dict


EVALUATION_CASES = (
    SQLQuestionCase("How many transactions are recorded?",
                    "SELECT COUNT(*) AS transaction_count FROM transactions", {}),
    SQLQuestionCase("How many payments are recorded?",
                    "SELECT COUNT(*) AS payment_count FROM payments", {}),
    SQLQuestionCase("Show the top 5 vendors by total payment amount.",
                    "SELECT v.vendor_id, v.vendor_name, SUM(p.amount) AS total_payment_amount "
                    "FROM vendors AS v JOIN payments AS p ON p.vendor_id = v.vendor_id "
                    "GROUP BY v.vendor_id, v.vendor_name ORDER BY total_payment_amount DESC, v.vendor_id LIMIT :limit",
                    {"limit": 5}),
    SQLQuestionCase("Show monthly cash inflows and outflows.",
                    "SELECT month, total_inflows, total_outflows FROM cash_balances ORDER BY month", {}),
    SQLQuestionCase("What was the cash balance for January 2025?",
                    "SELECT month, opening_balance, closing_balance FROM cash_balances WHERE month = :month",
                    {"month": "2025-01-01"}),
    SQLQuestionCase("How many payments have overdue status?",
                    "SELECT COUNT(*) AS overdue_count FROM payments WHERE payment_status = :status",
                    {"status": "OVERDUE"}),
    SQLQuestionCase("List the unusual transactions.",
                    "SELECT transaction_id, vendor_id, amount FROM transactions WHERE is_anomaly = :flag",
                    {"flag": 1}),
    SQLQuestionCase("Count completed INR transactions by currency.",
                    "SELECT currency, COUNT(*) AS transaction_count, SUM(amount) AS total_amount "
                    "FROM transactions WHERE status = :status AND currency = :currency GROUP BY currency",
                    {"status": "COMPLETED", "currency": "INR"}),
    SQLQuestionCase("Show vendors ranked by transaction volume.",
                    "SELECT v.vendor_id, v.vendor_name, COUNT(t.transaction_id) AS transaction_count "
                    "FROM vendors AS v JOIN transactions AS t ON t.vendor_id = v.vendor_id "
                    "GROUP BY v.vendor_id, v.vendor_name ORDER BY transaction_count DESC, v.vendor_id LIMIT :limit",
                    {"limit": 5}),
    SQLQuestionCase("Find a payment for a nonexistent vendor ID.",
                    "SELECT payment_id, amount FROM payments WHERE vendor_id = :vendor_id",
                    {"vendor_id": "V-NOT-FOUND"}),
)


class CaseProvider:
    """Test-only provider returning declared evaluation SQL, never an LLM response."""

    def __init__(self, case: SQLQuestionCase) -> None:
        self.case = case

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return mock JSON matching the SQLGenerator provider contract."""
        return json.dumps({"sql": self.case.sql, "parameters": self.case.parameters})


def _counts(path: Path = DB_PATH) -> dict[str, int]:
    """Read current table counts without opening the database for writes."""
    connection = connect_readonly(path)
    try:
        return {table: connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                for table in ("vendors", "transactions", "payments", "cash_balances")}
    finally:
        connection.close()


@pytest.mark.parametrize("case", EVALUATION_CASES, ids=lambda case: case.question[:32])
def test_financial_question_evaluation_cases(case: SQLQuestionCase) -> None:
    """Mocked generation results execute and match existing database content."""
    before = _counts()
    pipeline = TextToSQLPipeline(generator=SQLGenerator(provider=CaseProvider(case)))
    response = pipeline.ask(case.question)
    assert response["validation_status"] == "passed"
    assert response["execution_status"] == "succeeded"
    assert response["generated_sql"] == case.sql
    assert response["table"] == {"columns": response["columns"], "rows": response["result_rows"]}
    if case is EVALUATION_CASES[0]:
        assert response["result_rows"][0]["transaction_count"] == before["transactions"]
    elif case is EVALUATION_CASES[1]:
        assert response["result_rows"][0]["payment_count"] == before["payments"]
    elif case is EVALUATION_CASES[3]:
        assert response["result_count"] == before["cash_balances"]
    elif case is EVALUATION_CASES[4]:
        assert response["result_count"] == 1
    elif case is EVALUATION_CASES[5]:
        connection = connect_readonly()
        try:
            expected = connection.execute(
                "SELECT COUNT(*) FROM payments WHERE payment_status = ?", (case.parameters["status"],)
            ).fetchone()[0]
        finally:
            connection.close()
        assert response["result_rows"][0]["overdue_count"] == expected
    elif case is EVALUATION_CASES[6]:
        assert response["result_count"] == 50
    elif case is EVALUATION_CASES[9]:
        assert response["result_rows"] == []
    assert _counts() == before


def test_schema_inspection_uses_actual_sqlite_definitions() -> None:
    """Evaluation confirms dynamically inspected tables and relationships."""
    from src.text_to_sql.schema_inspector import inspect_schema
    schema = {table.name: table for table in inspect_schema()}
    assert set(schema) == {"vendors", "transactions", "payments", "cash_balances"}
    assert schema["transactions"].primary_keys == ("transaction_id",)
    assert any(fk.referenced_table == "vendors" for fk in schema["payments"].foreign_keys)

