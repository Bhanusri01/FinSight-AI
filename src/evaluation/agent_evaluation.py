"""Reproducible offline evaluation of LangGraph routing and failure behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.agents.financial_graph import FinancialIntelligenceGraph
from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE
from src.rag.retriever import RetrievedChunk


@dataclass(frozen=True)
class AgentCase:
    question: str
    expected_agents: tuple[str, ...]
    kind: str
    has_evidence: bool = True


AGENT_CASES = (
    AgentCase("What does the RBI annual report say about expenditure?", ("document",), "document_only"),
    AgentCase("Show the top 5 vendors by payment amount.", ("sql",), "sql_only"),
    AgentCase("Find unusual transactions.", ("anomaly",), "ml_only"),
    AgentCase("Explain cash decrease using financial reports and transaction data.",
              ("document", "sql"), "combined"),
    AgentCase("Which FinSight internal policy governed the private banking contract?", ("document",),
              "unanswerable", False),
)


class StubDocumentAgent:
    def __init__(self, has_evidence: bool) -> None:
        self.has_evidence = has_evidence
        self.calls = 0

    def run(self, question: str) -> dict[str, Any]:
        self.calls += 1
        chunks = ([RetrievedChunk("Income statement evidence", "RBI_Annual_Report_2024-25_Accounts.pdf",
                                  5, 0.9, "eval-doc")] if self.has_evidence else [])
        return {"answer": "Supported report observation [RBI_Annual_Report_2024-25_Accounts.pdf, p. 5]."
                if chunks else INSUFFICIENT_EVIDENCE,
                "citations": ([{"source": chunks[0].source, "page": chunks[0].page}] if chunks else []),
                "chunks": chunks,
                "evidence": ([{"kind": "document", "source": chunks[0].source, "page": 5,
                               "text": chunks[0].text}] if chunks else [])}


class StubSQLAgent:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def run(self, question: str) -> dict[str, Any]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("synthetic evaluation failure")
        return {"generated_sql": "SELECT 123 AS total", "validation_status": "passed",
                "execution_status": "succeeded", "columns": ["total"],
                "result_rows": [{"total": 123}], "result_count": 1,
                "explanation": "Synthetic mocked result."}


class StubMLAgent:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, question: str) -> dict[str, Any]:
        self.calls += 1
        return {"row_count": 100, "flagged_count": 1,
                "findings": [{"transaction_id": "T-SYN-1", "anomaly_score": 0.91,
                              "interpretation": "Potential anomaly, not fraud."}]}


def evaluate_agents() -> dict[str, Any]:
    """Invoke actual compiled LangGraph for each offline dataset scenario."""
    rows = []
    for case in AGENT_CASES:
        doc, sql, ml = StubDocumentAgent(case.has_evidence), StubSQLAgent(), StubMLAgent()
        graph = FinancialIntelligenceGraph(document_agent=doc, sql_agent=sql, ml_agent=ml)
        output = graph.run(case.question)
        actual = tuple(output.get("selected_agents", []))
        rows.append({"kind": case.kind, "expected_agents": list(case.expected_agents),
                     "selected_agents": list(actual), "routing_correct": actual == case.expected_agents,
                     "execution_status": output.get("execution_status"),
                     "graph_completed": bool(output.get("final_answer")),
                     "verification_present": bool(output.get("verification_findings")),
                     "evidence_count": len(output.get("evidence", [])),
                     "response_structure": "Executive summary" in output.get("final_answer", ""),
                     "abstained": (output.get("rag_results", {}).get("answer") == INSUFFICIENT_EVIDENCE
                                   if case.kind == "unanswerable" else None),
                     "execution_trace_complete": bool(output.get("execution_trace", {}).get("agent_status"))})

    # Combined task with a deliberate component failure verifies graph recovery/partial completion.
    document, failing_sql, ml = StubDocumentAgent(True), StubSQLAgent(fail=True), StubMLAgent()
    failed = FinancialIntelligenceGraph(document_agent=document, sql_agent=failing_sql, ml_agent=ml).run(
        AGENT_CASES[3].question)
    failure_recovery = {
        "graph_returned_response": bool(failed.get("final_answer")),
        "execution_marked_partial": failed.get("execution_status") == "partial",
        "document_result_preserved": bool(failed.get("rag_results", {}).get("chunks")),
        "failure_recorded": bool(failed.get("errors")),
        "verification_not_suppressed": bool(failed.get("verification_findings")),
    }
    return {
        "dataset_size": len(rows),
        "execution_mode": "actual LangGraph with deterministic injected component doubles",
        "routing_accuracy": sum(row["routing_correct"] for row in rows) / len(rows),
        "graph_completion_rate": sum(row["graph_completed"] for row in rows) / len(rows),
        "verification_rate": sum(row["verification_present"] for row in rows) / len(rows),
        "response_structure_rate": sum(row["response_structure"] for row in rows) / len(rows),
        "combined_agent_execution": next(row for row in rows if row["kind"] == "combined"),
        "unanswerable_case": next(row for row in rows if row["kind"] == "unanswerable"),
        "failure_recovery": failure_recovery,
        "cases": rows,
        "live_llm_evaluated": False,
    }
