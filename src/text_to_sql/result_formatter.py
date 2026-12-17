"""Format query outcomes without introducing unsupported financial facts."""

from __future__ import annotations

from typing import Any

from src.text_to_sql.sql_executor import ExecutionResult


class ResultFormatter:
    """Build concise explanation and a structured result table."""

    @staticmethod
    def format(question: str, sql: str, result: ExecutionResult) -> dict[str, Any]:
        """Return display-ready summary, SQL, row count, and structured table."""
        count = len(result.rows)
        if not result.success:
            explanation = result.error or "The query could not be completed."
        elif count == 0:
            explanation = "The query completed successfully and returned no matching rows."
        else:
            explanation = f"The query returned {count} row{'s' if count != 1 else ''}."
            if result.truncated:
                explanation += " Results were truncated at the configured row limit."
        return {
            "question": question,
            "sql": sql,
            "explanation": explanation,
            "table": {"columns": result.columns, "rows": result.rows},
            "row_count": count,
            "truncated": result.truncated,
        }
