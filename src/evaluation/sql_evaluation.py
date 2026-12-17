"""Deterministic SQL-pipeline evaluation with explicitly mocked generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.database.load_database import DB_PATH
from src.evaluation.test_text_to_sql import EVALUATION_CASES, SQLQuestionCase
from src.text_to_sql.schema_inspector import connect_readonly
from src.text_to_sql.sql_generator import SQLGenerator
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline


@dataclass(frozen=True)
class ExtraSQLCase:
    """Additional date range test case beyond the shared SQL fixtures."""

    question: str
    sql: str
    parameters: dict[str, Any]


class MockCaseProvider:
    """Test provider that returns an explicitly declared query, never an LLM result."""

    def __init__(self, sql: str, parameters: dict[str, Any]) -> None:
        self.sql = sql
        self.parameters = parameters

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return json.dumps({"sql": self.sql, "parameters": self.parameters})


class FailingMockProvider:
    """Provider used to confirm generation-error handling without network calls."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        raise RuntimeError("synthetic provider failure")


def _reference_rows(db_path: Path, sql: str, parameters: dict[str, Any]) -> list[dict[str, Any]]:
    connection = connect_readonly(db_path)
    try:
        return [dict(row) for row in connection.execute(sql, parameters).fetchall()]
    finally:
        connection.close()


def evaluate_sql(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Run authored SQL cases through the real validator/executor with mock generation."""
    date_case = ExtraSQLCase(
        "Count transactions in the first quarter of 2025.",
        "SELECT COUNT(*) AS transaction_count FROM transactions "
        "WHERE transaction_date >= :start_date AND transaction_date < :end_date",
        {"start_date": "2025-01-01", "end_date": "2025-04-01"},
    )
    cases: list[Any] = [*EVALUATION_CASES, date_case]
    details: list[dict[str, Any]] = []
    for case in cases:
        provider = MockCaseProvider(case.sql, case.parameters)
        response = TextToSQLPipeline(db_path, generator=SQLGenerator(db_path, provider=provider)).ask(case.question)
        expected = _reference_rows(db_path, case.sql, case.parameters)
        valid = response["validation_status"] == "passed"
        executed = response["execution_status"] == "succeeded"
        matches = executed and response["result_rows"] == expected
        details.append({"question": case.question, "generation_source": "mocked authored SQL",
                        "validation_passed": valid, "execution_succeeded": executed,
                        "execution_accuracy": bool(matches), "schema_adherent": valid,
                        "parameters": case.parameters, "parameter_handling_passed": valid,
                        "row_count": response["result_count"],
                        "error": response["error_message"]})

    # Error behavior is separately measured with a deterministic failing test provider.
    failed = TextToSQLPipeline(db_path, generator=SQLGenerator(db_path, provider=FailingMockProvider()))
    failure_result = failed.ask("Simulated generation failure")
    generation_error_handled = (failure_result["execution_status"] == "not_run"
                                and bool(failure_result["error_message"]))
    counts = {
        "case_count": len(details),
        "generation_validity_rate": _rate([row["validation_passed"] for row in details]),
        "sql_execution_success_rate": _rate([row["execution_succeeded"] for row in details]),
        "execution_accuracy": _rate([row["execution_accuracy"] for row in details]),
        "schema_adherence_rate": _rate([row["schema_adherent"] for row in details]),
        "parameter_handling_rate": _rate([row["parameter_handling_passed"] for row in details]),
        "generation_error_handled": generation_error_handled,
        "generation_source": "mocked authored SQL; not live LLM performance",
        "cases": details,
    }
    return counts


def _rate(values: list[bool]) -> float:
    return sum(values) / len(values) if values else 0.0
