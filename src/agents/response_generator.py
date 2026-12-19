"""Deterministic, evidence-preserving response formatting."""

from __future__ import annotations

from typing import Any


def generate_response(state: dict[str, Any]) -> str:
    """Format component outputs without synthesizing unsupported financial figures."""
    sections = ["Executive summary", "Analysis completed using the selected FinSight evidence sources."]
    if "document" in state.get("selected_agents", []):
        rag = state.get("rag_results") or {}
        sections += ["\nDocument research", rag.get("answer", "No document answer was returned.")]
        citations = rag.get("citations", [])
        if citations:
            sections.append("Citations: " + "; ".join(f"{c['source']}, p. {c['page']}" for c in citations))
        elif rag.get("chunks"):
            sections.append("Retrieved document passages are available as evidence, but no generated citation is asserted.")
    if "sql" in state.get("selected_agents", []):
        sql = state.get("sql_result") or {}
        sections.append("\nDatabase analysis")
        if sql.get("execution_status") == "succeeded":
            sections.append(str(sql.get("explanation") or f"Query returned {sql.get('result_count', 0)} rows."))
            rows = sql.get("result_rows", [])
            if rows:
                count = sql.get("result_count", len(rows))
                sections.append(f"SQL evidence preview (first {min(5, len(rows))} of {count} returned rows): "
                                f"{rows[:5]!r}")
                if len(rows) > 5:
                    sections.append("The complete result remains available in the structured SQL evidence.")
        else:
            sections.append("No database result was produced: " + str(sql.get("error_message") or "SQL analysis did not complete."))
    if "anomaly" in state.get("selected_agents", []):
        ml = state.get("ml_results") or {}
        sections.append("\nPotential anomaly observations")
        sections.append(f"Scored {ml.get('row_count', 0)} transactions; model flagged {ml.get('flagged_count', 0)} potential anomalies.")
        findings = ml.get("findings", [])
        if findings:
            sections.append(f"Highest-scoring examples (up to 3): {findings[:3]!r}")
        sections.append("These are model signals, not confirmed fraud.")
    findings = state.get("verification_findings", [])
    if findings:
        sections.append("\nLimitations and verification")
        sections.extend(f"- {finding}" for finding in findings)
    return "\n".join(sections)
