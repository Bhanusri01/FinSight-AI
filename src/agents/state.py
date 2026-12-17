"""Typed shared state for the FinSight financial intelligence graph."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_dicts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge disjoint per-agent trace updates safely during parallel graph steps."""
    return {**left, **right}


class FinancialState(TypedDict, total=False):
    """Inputs, evidence, results and observability emitted by graph nodes."""

    question: str
    question_type: str
    selected_agents: list[str]
    rag_results: dict[str, Any]
    sql_result: dict[str, Any]
    ml_results: dict[str, Any]
    evidence: Annotated[list[dict[str, Any]], operator.add]
    verification_findings: list[str]
    final_answer: str
    execution_status: str
    errors: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    agent_status: Annotated[dict[str, str], merge_dicts]
    agent_durations_ms: Annotated[dict[str, float], merge_dicts]
    agent_llm_metrics: Annotated[dict[str, dict[str, Any]], merge_dicts]
    routing_mode: str
    execution_id: str
    execution_trace: dict[str, Any]
