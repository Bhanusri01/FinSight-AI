"""Deterministic tests for the compiled financial LangGraph workflow."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from src.agents.document_agent import DocumentResearchAgent
from src.agents.financial_graph import FinancialIntelligenceGraph
from src.agents.ml_agent import AnomalyInvestigationAgent
from src.agents.response_generator import generate_response
from src.agents.router import classify_question, deterministic_route
from src.agents.sql_agent import SQLAnalysisAgent
from src.agents.verification_agent import verify_results
from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    similarity: float = 0.9
    chunk_id: str = "c1"


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = 0

    def retrieve(self, question, metadata_filter=None):
        self.calls += 1
        return self.chunks


class FakeRAG:
    def __init__(self, chunks):
        self.retriever = FakeRetriever(chunks)

    def answer(self, question):
        chunks = self.retriever.retrieve(question)
        citations = ([{"source": chunks[0].source, "page": chunks[0].page}] if chunks else [])
        return {"answer": ("The report supports the cited observation. [RBI report, p. 4]" if chunks
                            else INSUFFICIENT_EVIDENCE), "citations": citations, "chunks": chunks}


class FakeSQLPipeline:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.questions = []

    def ask(self, question):
        self.questions.append(question)
        if self.error:
            raise self.error
        return self.result or {"generated_sql": "", "validation_status": "not_run",
                               "execution_status": "not_run", "columns": [], "result_rows": [],
                               "result_count": 0, "error_message": "SQL generation unavailable."}


def successful_sql(rows=None):
    rows = rows or [{"vendor_name": "Vendor A", "total": 1234.56}]
    return {"generated_sql": "SELECT vendor_name, SUM(amount) AS total FROM payments GROUP BY vendor_name",
            "validation_status": "passed", "execution_status": "succeeded", "columns": list(rows[0]),
            "result_rows": rows, "result_count": len(rows), "explanation": "Database query completed.",
            "error_message": None}


def fake_ml(**kwargs):
    import pandas as pd

    return {"predictions": pd.DataFrame([
        {"transaction_id": "TX-7", "predicted_anomaly": True, "anomaly_score": 0.91,
         "amount": 9000, "explanation": "Unusually high relative amount."}
    ]), "row_count": 100, "flagged_count": 4,
        "model_path": "model.joblib", "configuration": {"model_version": "test-model"}}


def make_graph(chunks=None, sql=None, ml_scorer=fake_ml):
    return FinancialIntelligenceGraph(
        document_agent=DocumentResearchAgent(FakeRAG(chunks or [])),
        sql_agent=sql if isinstance(sql, SQLAnalysisAgent) else SQLAnalysisAgent(sql or FakeSQLPipeline()),
        ml_agent=AnomalyInvestigationAgent(scorer=ml_scorer, limit=3),
    )


def test_router_classifies_the_four_question_types():
    assert deterministic_route("What does the RBI annual report say about expenditure?") == ["document"]
    assert deterministic_route("Show the top 5 vendors by payment amount.") == ["sql"]
    assert deterministic_route("Find unusual transactions.") == ["anomaly"]
    assert deterministic_route("Explain cash decrease using financial reports and transaction data.") == ["document", "sql"]
    assert deterministic_route("What does the report say about suspicious transactions?") == ["document", "anomaly"]
    assert classify_question("Show overdue payments.")[0] == "sql"


def test_response_preview_bounds_sql_rows_and_anomaly_examples():
    rows = [{"row": index, "amount": float(index)} for index in range(10)]
    response = generate_response({
        "selected_agents": ["sql", "anomaly"],
        "sql_result": {"execution_status": "succeeded", "result_count": 10,
                       "result_rows": rows, "explanation": "The query returned 10 rows."},
        "ml_results": {"row_count": 100, "flagged_count": 10, "findings": rows},
    })
    assert "first 5 of 10 returned rows" in response
    assert "'row': 4" in response
    assert "'row': 5" not in response
    assert "up to 3" in response


def test_document_only_question_executes_only_document_agent():
    graph = make_graph([Chunk("public report evidence", "RBI report", 4)])
    result = graph.run("What does the RBI report say about expenditure?")
    assert result["selected_agents"] == ["document"]
    assert result["agent_status"]["document"] == "succeeded"
    assert "sql" not in result["agent_status"] and "anomaly" not in result["agent_status"]
    assert result["rag_results"]["citations"] == [{"source": "RBI report", "page": 4}]


def test_sql_only_question_executes_only_sql_agent_and_preserves_numbers():
    sql = FakeSQLPipeline(successful_sql())
    result = make_graph(sql=sql).run("Show top vendors by payment amount.")
    assert result["selected_agents"] == ["sql"]
    assert sql.questions == ["Show top vendors by payment amount."]
    assert "1234.56" in result["final_answer"]
    assert result["sql_result"]["result_rows"][0]["total"] == 1234.56


def test_anomaly_only_question_uses_scoring_pipeline_without_retraining():
    calls = []

    def scorer(**kwargs):
        calls.append(kwargs)
        return fake_ml(**kwargs)

    result = make_graph(ml_scorer=scorer).run("Find unusual transactions.")
    assert result["selected_agents"] == ["anomaly"]
    assert calls and calls[0]["train"] is False
    assert result["ml_results"]["findings"][0]["transaction_id"] == "TX-7"
    assert "not confirmed fraud" in result["ml_results"]["findings"][0]["interpretation"]


def test_combined_question_runs_all_selected_agents_and_collects_evidence():
    result = make_graph([Chunk("report evidence", "RBI report", 4)],
                        SQLAnalysisAgent(FakeSQLPipeline(successful_sql()))).run(
        "Explain the cash decrease using financial reports and transaction data.")
    assert result["selected_agents"] == ["document", "sql"]
    assert result["agent_status"]["document"] == result["agent_status"]["sql"] == "succeeded"
    assert {item["kind"] for item in result["evidence"]} == {"document", "sql"}
    assert result["verification_findings"]


def test_unanswerable_document_question_abstains():
    result = make_graph().run("What was the undisclosed revenue of an unknown company?")
    assert result["rag_results"]["answer"] == INSUFFICIENT_EVIDENCE
    assert "unavailable" in " ".join(result["verification_findings"]).lower()


def test_missing_sql_api_configuration_is_reported_without_bypassing_pipeline(
    monkeypatch, isolated_missing_llm_configuration,
):
    from src.text_to_sql.sql_generator import SQLGenerator
    from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    sql = SQLAnalysisAgent(TextToSQLPipeline(generator=SQLGenerator()))
    result = make_graph(sql=sql).run("Show top vendors by payment amount.")
    assert result["sql_result"]["execution_status"] == "not_run"
    assert "Configure OPENAI_API_KEY" in result["sql_result"]["error_message"]
    assert "No database result" in result["final_answer"]
    assert any("did not produce" in item for item in result["verification_findings"])


def test_agent_failure_does_not_crash_other_selected_agent():
    sql = FakeSQLPipeline(error=RuntimeError("test failure"))
    result = make_graph([Chunk("evidence", "RBI report", 4)], SQLAnalysisAgent(sql)).run(
        "Compare the RBI report and payment transactions.")
    assert result["execution_status"] == "partial"
    assert result["agent_status"]["document"] == "succeeded"
    assert result["agent_status"]["sql"] == "failed"
    assert any("sql agent failed" in error for error in result["errors"])
    assert result["final_answer"]


def test_sql_security_pipeline_is_called_as_the_single_sql_boundary():
    pipeline = FakeSQLPipeline(successful_sql())
    agent = SQLAnalysisAgent(pipeline)
    result = agent.run("Show payments")
    assert pipeline.questions == ["Show payments"]
    assert result["validation_status"] == "passed"
    # The agent delegates to TextToSQLPipeline.ask; no SQL is executed by this adapter.


def test_verification_catches_invalid_document_citation_and_sql_counts():
    state = {"selected_agents": ["document", "sql"],
             "rag_results": {"chunks": [Chunk("x", "RBI", 1)],
                             "citations": [{"source": "invented", "page": 9}]},
             "sql_result": {"execution_status": "succeeded", "validation_status": "passed",
                            "result_count": 2, "result_rows": [{"x": 1}]}}
    findings = verify_results(state)
    assert any("citation" in finding.lower() for finding in findings)
    assert any("result count" in finding.lower() for finding in findings)


def test_trace_and_final_response_are_structured_and_graph_terminates():
    result = make_graph().run("What does the RBI report say about expenditure?")
    assert result["execution_id"] == result["execution_trace"]["execution_id"]
    assert result["execution_trace"]["question"].startswith("What does")
    assert result["execution_trace"]["agent_durations_ms"]["document"] >= 0
    assert "Executive summary" in result["final_answer"]
    assert result["execution_status"] == "completed"


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        make_graph().run("  ")
