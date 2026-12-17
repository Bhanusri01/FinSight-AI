"""Orchestrate schema-aware SQL generation, validation, execution, and formatting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.database.load_database import DB_PATH
from src.text_to_sql.result_formatter import ResultFormatter
from src.text_to_sql.sql_executor import SQLExecutor
from src.text_to_sql.sql_generator import SQLGenerator
from src.text_to_sql.sql_validator import SQLValidator


class TextToSQLPipeline:
    """Turn a financial question into a safe, structured read-only answer."""

    def __init__(self, db_path: Path = DB_PATH, generator: SQLGenerator | None = None,
                 validator: SQLValidator | None = None, executor: SQLExecutor | None = None,
                 max_rows: int = 500, query_timeout_seconds: float = 5.0) -> None:
        self.db_path = Path(db_path)
        self.generator = generator or SQLGenerator(self.db_path)
        self.validator = validator or SQLValidator(self.db_path, max_rows, query_timeout_seconds)
        self.executor = executor or SQLExecutor(self.db_path, max_rows, query_timeout_seconds, self.validator)

    def ask(self, question: str) -> dict[str, Any]:
        """Run the pipeline and return a consistent response regardless of stage outcome."""
        response: dict[str, Any] = {
            "original_question": question,
            "generated_sql": "",
            "validation_status": "not_run",
            "execution_status": "not_run",
            "columns": [],
            "result_rows": [],
            "table": {"columns": [], "rows": []},
            "result_count": 0,
            "explanation": "",
            "error_message": None,
            "truncated": False,
            "generation_metrics": {},
        }
        generation = self.generator.generate(question)
        response["generation_metrics"] = getattr(self.generator, "last_generation_metrics", {})
        if not generation.success:
            response["error_message"] = generation.error
            response["explanation"] = generation.error or "SQL generation did not complete."
            return response

        sql = generation.sql
        parameters = generation.parameters or {}
        response["generated_sql"] = sql
        validation = self.validator.validate(sql, parameters)
        if not validation.valid:
            response["validation_status"] = "failed"
            response["error_message"] = validation.error
            response["explanation"] = validation.error or "The generated query did not pass safety checks."
            return response
        response["validation_status"] = "passed"

        execution = self.executor.execute(sql, parameters)
        response["execution_status"] = "succeeded" if execution.success else "failed"
        response["columns"] = execution.columns
        response["result_rows"] = execution.rows
        response["table"] = {"columns": execution.columns, "rows": execution.rows}
        response["result_count"] = len(execution.rows)
        response["truncated"] = execution.truncated
        response["error_message"] = execution.error
        formatted = ResultFormatter.format(question, sql, execution)
        response["explanation"] = formatted["explanation"]
        return response
