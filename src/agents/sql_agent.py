"""Adapter node for the existing guarded read-only Text-to-SQL pipeline."""

from __future__ import annotations

from typing import Any

from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline


class SQLAnalysisAgent:
    """Delegate SQL generation, validation and execution to the existing pipeline."""

    def __init__(self, pipeline: TextToSQLPipeline | None = None) -> None:
        self.pipeline = pipeline or TextToSQLPipeline()

    def run(self, question: str) -> dict[str, Any]:
        """Execute the pipeline without bypassing its safety validator."""
        return self.pipeline.ask(question)
