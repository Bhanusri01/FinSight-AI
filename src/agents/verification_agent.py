"""Deterministic evidence and claim checks for graph results."""

from __future__ import annotations

from typing import Any


def verify_results(state: dict[str, Any]) -> list[str]:
    """Check citation support, SQL execution integrity and anomaly caveats."""
    findings: list[str] = []
    selected = state.get("selected_agents", [])
    if "document" in selected:
        result = state.get("rag_results") or {}
        chunks = result.get("chunks", [])
        citations = result.get("citations", [])
        refs = {(getattr(c, "source", None), getattr(c, "page", None)) for c in chunks}
        if not chunks:
            findings.append("Document evidence was unavailable; the document agent abstained.")
        generation_status = result.get("generation_status")
        if generation_status and generation_status not in {"generated", "not_needed"}:
            findings.append("Document answer generation was unavailable or rejected; retrieved evidence is shown without a generated answer.")
        for citation in citations:
            if (citation.get("source"), citation.get("page")) not in refs:
                findings.append("A document citation did not match retrieved source evidence.")
                break
        answer = str(result.get("answer", "")).lower()
        if any(term in answer for term in ("caused", "because of", "resulted in", "due to",
                                           "leads to", "proves that", "proves")):
            findings.append("Causal language was found in generated document text and needs direct evidence review.")
    if "sql" in selected:
        result = state.get("sql_result") or {}
        if result.get("execution_status") != "succeeded":
            findings.append("SQL analysis did not produce a successfully executed result.")
        elif result.get("result_count") != len(result.get("result_rows", [])):
            findings.append("SQL result count does not match the returned execution rows.")
        if result.get("execution_status") == "succeeded" and result.get("validation_status") != "passed":
            findings.append("SQL execution result lacks a successful validation status.")
    if "anomaly" in selected:
        findings.append("ML results are potential anomalies, not confirmed fraud.")
    if state.get("errors"):
        findings.append("One or more agents reported errors; affected findings may be incomplete.")
    if not findings:
        findings.append("Available structured evidence passed deterministic consistency checks.")
    return findings
