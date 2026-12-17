"""Opt-in live end-to-end checks; never called by the default test suite."""

import os

import pytest

from src.agents.financial_graph import FinancialIntelligenceGraph
from src.agents.router import GeminiRouterProvider
from src.rag.rag_pipeline import RAGPipeline
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore
from src.llm.config import load_llm_config
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

CONFIG = load_llm_config()
pytestmark = [
    pytest.mark.live_llm,
    pytest.mark.skipif(
        not CONFIG.available or os.getenv("FINSIGHT_RUN_LIVE_LLM") != "1",
        reason="Set FINSIGHT_RUN_LIVE_LLM=1 and configure the selected provider's API key to run live checks",
    ),
]


def test_live_rag_uses_public_retrieved_evidence() -> None:
    """Check real grounded answer generation against the already-indexed public RBI report."""
    result = RAGPipeline(Retriever(VectorStore())).answer(
        "What was the RBI balance sheet increase in 2024-25?"
    )
    assert result["chunks"]
    assert result["generation_status"] == "generated", result.get("generation_error")
    references = {(chunk.source, chunk.page) for chunk in result["chunks"]}
    assert result["citations"]
    assert all((citation["source"], citation["page"]) in references
               for citation in result["citations"])


def test_live_text_to_sql_executes_only_guarded_query() -> None:
    """Check live SQL generation followed by the existing validator and read-only executor."""
    response = TextToSQLPipeline().ask("How many transactions are recorded?")
    assert response["validation_status"] == "passed", response.get("error_message")
    assert response["execution_status"] == "succeeded", response.get("error_message")
    assert response["result_rows"]
    assert response["generation_metrics"].get("model")


@pytest.mark.skipif(CONFIG.provider != "gemini", reason="Select Gemini to run the live Gemini router test")
def test_live_router_runs_through_graph_and_verification() -> None:
    """Check LLM routing and verified orchestration without extra specialist API calls."""
    class SQLAgent:
        def run(self, question: str) -> dict:
            return {"execution_status": "succeeded", "validation_status": "passed",
                    "result_count": 1, "result_rows": [{"transaction_count": 10000}],
                    "generated_sql": "SELECT COUNT(*) AS transaction_count FROM transactions"}

    graph = FinancialIntelligenceGraph(router_provider=GeminiRouterProvider(config=CONFIG),
                                       sql_agent=SQLAgent())  # type: ignore[arg-type]
    result = graph.run("How many transactions are recorded?")
    trace = result["execution_trace"]
    assert trace["routing_mode"] == "llm", trace.get("warnings")
    assert "sql" in trace["selected_agents"]
    assert trace["verification_findings"]
    assert trace["execution_status"] == "completed"
