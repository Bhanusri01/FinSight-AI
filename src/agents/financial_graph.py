"""LangGraph orchestration for FinSight document, SQL and anomaly analysis."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from src.agents.document_agent import DocumentResearchAgent
from src.agents.ml_agent import AnomalyInvestigationAgent
from src.agents.response_generator import generate_response
from src.agents.router import (ANOMALY, DOCUMENT, SQL, ConfiguredRouterProvider,
                               RouterProvider, classify_question_detailed)
from src.llm.config import load_llm_config
from src.agents.sql_agent import SQLAnalysisAgent
from src.agents.state import FinancialState
from src.agents.verification_agent import verify_results

logger = logging.getLogger(__name__)


class FinancialIntelligenceGraph:
    """Compile and run a genuine conditional, parallel-capable LangGraph workflow."""

    def __init__(self, *, document_agent: DocumentResearchAgent | None = None,
                 sql_agent: SQLAnalysisAgent | None = None,
                 ml_agent: AnomalyInvestigationAgent | None = None,
                 router_provider: RouterProvider | None = None,
                 response_fn: Callable[[dict[str, Any]], str] = generate_response) -> None:
        self.document_agent = document_agent or DocumentResearchAgent()
        self.sql_agent = sql_agent or SQLAnalysisAgent()
        self.ml_agent = ml_agent or AnomalyInvestigationAgent()
        self.router_provider = router_provider
        self.response_fn = response_fn
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(FinancialState)
        builder.add_node("router", self._route)
        builder.add_node("document_agent", self._document)
        builder.add_node("sql_agent", self._sql)
        builder.add_node("ml_agent", self._ml)
        builder.add_node("verification", self._verify)
        builder.add_node("response", self._respond)
        builder.add_edge(START, "router")
        builder.add_conditional_edges("router", self._destinations,
                                      ["document_agent", "sql_agent", "ml_agent"])
        # Multiple selected agents can execute in one LangGraph superstep.
        builder.add_edge("document_agent", "verification")
        builder.add_edge("sql_agent", "verification")
        builder.add_edge("ml_agent", "verification")
        builder.add_edge("verification", "response")
        builder.add_edge("response", END)
        return builder.compile()

    def _route(self, state: FinancialState) -> dict[str, Any]:
        started = time.perf_counter()
        provider = self.router_provider
        warning = None
        if provider is None:
            try:
                config = load_llm_config()
                if config.available:
                    provider = ConfiguredRouterProvider(config=config)
            except Exception:
                warning = "LLM configuration is invalid or routing is unavailable; deterministic routing was used."
        qtype, selected, provider_warning = classify_question_detailed(state.get("question", ""), provider)
        warning = warning or provider_warning
        router_metrics = getattr(provider, "last_metrics", {}) if provider is not None else {}
        return {"question_type": qtype, "selected_agents": selected,
                "agent_status": {"router": "succeeded"},
                "agent_durations_ms": {"router": round((time.perf_counter() - started) * 1000, 3)},
                "routing_mode": "llm" if provider is not None and warning is None else "deterministic",
                "warnings": [warning] if warning else [],
                "agent_llm_metrics": {"router": router_metrics} if router_metrics else {}}

    @staticmethod
    def _destinations(state: FinancialState) -> list[str]:
        return [{DOCUMENT: "document_agent", SQL: "sql_agent", ANOMALY: "ml_agent"}[agent]
                for agent in state.get("selected_agents", [])]

    def _run_agent(self, name: str, action: Callable[[str], dict[str, Any]], state: FinancialState,
                   result_key: str) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            result = action(state["question"])
            status = "succeeded"
            err: list[str] = []
            evidence = result.get("evidence", []) if name == DOCUMENT else []
            if name == SQL:
                if result.get("execution_status") != "succeeded":
                    status = "failed"
                    message = result.get("error_message") or "SQL analysis did not execute successfully."
                    err = [f"sql agent could not complete: {message}"]
                evidence = ([{"kind": "sql", "sql": result.get("generated_sql"),
                              "columns": result.get("columns"), "rows": result.get("result_rows")}]
                            if result.get("execution_status") == "succeeded" else [])
            if name == ANOMALY:
                evidence = [{"kind": "ml_anomaly", "transaction_id": row.get("transaction_id"),
                             "anomaly_score": row.get("anomaly_score"), "details": row}
                            for row in result.get("findings", [])]
        except Exception as exc:
            safe_error = f"{name} agent failed ({type(exc).__name__}); details were withheld."
            result = {"error": safe_error}
            status, err, evidence = "failed", [safe_error], []
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        metrics = result.get("generation_metrics") or result.get("llm_metrics") or {}
        return {result_key: result, "evidence": evidence, "errors": err,
                "agent_status": {name: status}, "agent_durations_ms": {name: elapsed},
                "agent_llm_metrics": {name: metrics} if metrics else {}}

    def _document(self, state: FinancialState) -> dict[str, Any]:
        return self._run_agent(DOCUMENT, self.document_agent.run, state, "rag_results")

    def _sql(self, state: FinancialState) -> dict[str, Any]:
        return self._run_agent(SQL, self.sql_agent.run, state, "sql_result")

    def _ml(self, state: FinancialState) -> dict[str, Any]:
        return self._run_agent(ANOMALY, self.ml_agent.run, state, "ml_results")

    @staticmethod
    def _verify(state: FinancialState) -> dict[str, Any]:
        started = time.perf_counter()
        findings = verify_results(state)
        statuses = state.get("agent_status", {})
        selected = state.get("selected_agents", [])
        failures = any(statuses.get(agent) == "failed" for agent in selected)
        errors = bool(state.get("errors"))
        status = "partial" if failures or errors else "completed"
        warnings = [finding for finding in findings
                    if not finding.startswith("Available structured evidence passed")]
        return {"verification_findings": findings, "execution_status": status,
                "warnings": warnings, "agent_status": {"verification": "succeeded"},
                "agent_durations_ms": {"verification": round((time.perf_counter() - started) * 1000, 3)}}

    def _respond(self, state: FinancialState) -> dict[str, Any]:
        started = time.perf_counter()
        answer = self.response_fn(dict(state))
        return {"final_answer": answer, "agent_status": {"response": "succeeded"},
                "agent_durations_ms": {"response": round((time.perf_counter() - started) * 1000, 3)}}

    def run(self, question: str) -> dict[str, Any]:
        """Execute the graph and return results plus an execution trace."""
        if not question or not question.strip():
            raise ValueError("A financial question is required.")
        execution_id = str(uuid.uuid4())
        initial: FinancialState = {"question": question.strip(), "execution_id": execution_id,
                                   "evidence": [], "errors": [], "warnings": [],
                                   "agent_status": {}, "agent_durations_ms": {}}
        result = self.graph.invoke(initial)
        trace = {"execution_id": result["execution_id"], "question": result["question"],
                 "selected_agents": result.get("selected_agents", []),
                 "routing_mode": result.get("routing_mode", "deterministic"),
                 "agent_status": result.get("agent_status", {}),
                 "agent_durations_ms": result.get("agent_durations_ms", {}),
                 "agent_llm_metrics": result.get("agent_llm_metrics", {}),
                 "verification_findings": result.get("verification_findings", []),
                 "execution_status": result.get("execution_status"),
                 "errors": result.get("errors", []), "warnings": result.get("warnings", [])}
        result["execution_trace"] = trace
        # Log only identifiers, categories and durations; do not log question or financial payloads.
        logger.info("financial_graph_completed", extra={"execution_id": execution_id,
                    "selected_agents": trace["selected_agents"], "agent_status": trace["agent_status"],
                    "agent_durations_ms": trace["agent_durations_ms"],
                    "verification_findings": trace["verification_findings"],
                    "error_count": len(trace["errors"]), "warning_count": len(trace["warnings"])})
        return result


def build_financial_graph(**kwargs: Any):
    """Convenience factory returning a compiled graph wrapper."""
    return FinancialIntelligenceGraph(**kwargs)


def run_financial_question(question: str, **kwargs: Any) -> dict[str, Any]:
    """Create the default graph and answer one question."""
    return FinancialIntelligenceGraph(**kwargs).run(question)
