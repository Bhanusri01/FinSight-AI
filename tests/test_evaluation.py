"""Deterministic, offline tests for FinSight evaluation metrics and suites."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.agents.verification_agent import verify_results
from src.evaluation.agent_evaluation import evaluate_agents
from src.evaluation.ml_evaluation import evaluate_thresholds
from src.evaluation.rag_evaluation import (
    RAG_CASES, evaluate_abstention, evaluate_citations, evaluate_rag, precision_at_k,
    recall_at_k, reciprocal_rank,
)
from src.evaluation.run_evaluation import ROOT, render_markdown, write_reports
from src.evaluation.safety_evaluation import evaluate_safety
from src.evaluation.sql_evaluation import evaluate_sql
from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE
from src.rag.retriever import RetrievedChunk
from src.text_to_sql.sql_generator import SQLGenerator


def test_rag_precision_recall_mrr_and_page_citation_metrics():
    chunks = [
        RetrievedChunk("irrelevant", "other.pdf", 2, 0.8, "a"),
        RetrievedChunk("balance sheet details", "RBI_Annual_Report_2024-25_Accounts.pdf", 1, 0.7, "b"),
        RetrievedChunk("income statement", "RBI_Annual_Report_2024-25_Accounts.pdf", 5, 0.6, "c"),
    ]
    assert precision_at_k(chunks, {1, 5}, 3) == pytest.approx(2 / 3)
    assert recall_at_k(chunks, {1, 5}, 3) == 1.0
    assert reciprocal_rank(chunks, {1, 5}) == 0.5
    case = RAG_CASES[3]
    citations = [{"source": chunks[1].source, "page": 1}, {"source": chunks[2].source, "page": 5}]
    metrics = evaluate_citations(citations, chunks, case)
    assert metrics["source_document_correct"]
    assert metrics["citation_matches_retrieved_chunk"]
    assert metrics["page_citation_correct"]


def test_rag_unanswerable_abstention_rule_is_deterministic():
    case = next(case for case in RAG_CASES if case.kind == "unanswerable")
    assert not case.relevant_pages
    assert evaluate_abstention(INSUFFICIENT_EVIDENCE, [], evidence_expected=False)
    assert not evaluate_abstention("An unsupported response", [], evidence_expected=False)
    chunk = RetrievedChunk("some context", "RBI.pdf", 5, 0.9, "x")
    assert evaluate_abstention("Supported answer", [chunk], evidence_expected=True)


def test_rag_metrics_support_cross_document_evidence():
    case = next(case for case in RAG_CASES if "Compare the RBI surplus" in case.question)
    chunks = [
        RetrievedChunk("2024-25 surplus", "RBI_Annual_Report_2024-25_Accounts.pdf", 5, 0.9, "old"),
        RetrievedChunk("2024-25 surplus explanation", "RBI_Annual_Report_2024-25_Accounts.pdf", 18, 0.85, "old-note"),
        RetrievedChunk("2025-26 surplus", "RBI_Annual_Report_2025-26_Accounts.pdf", 5, 0.8, "new"),
        RetrievedChunk("2025-26 surplus explanation", "RBI_Annual_Report_2025-26_Accounts.pdf", 18, 0.75, "new-note"),
    ]

    class MultiDocumentRetriever:
        def retrieve(self, question: str):
            return chunks

    metrics = evaluate_rag(MultiDocumentRetriever(), cases=(case,), k=5)
    assert metrics["mean_recall_at_k"] == 1.0
    assert metrics["source_document_accuracy"] == 1.0
    assert metrics["page_citation_correctness_rate"] == 1.0


def test_sql_evaluation_uses_mock_generation_and_actual_read_only_execution():
    result = evaluate_sql()
    assert result["case_count"] >= 10
    assert result["generation_source"] == "mocked authored SQL; not live LLM performance"
    assert result["generation_validity_rate"] == 1.0
    assert result["sql_execution_success_rate"] == 1.0
    assert result["execution_accuracy"] == 1.0
    assert result["schema_adherence_rate"] == 1.0
    assert result["generation_error_handled"]


def test_ml_threshold_diagnostics_are_reproducible_and_non_mutating():
    labels = np.asarray([0, 0, 0, 1])
    scores = np.asarray([0.1, 0.2, 0.3, 0.9])
    first = evaluate_thresholds(labels, scores, (0.5, 0.75))
    second = evaluate_thresholds(labels, scores, (0.5, 0.75))
    assert first == second
    assert first[0]["threshold"] == pytest.approx(0.25)
    assert first[1]["recall"] == 1.0
    assert len(first[0]["confusion_matrix_labels_0_1"]) == 2


def test_actual_langgraph_agent_metrics_are_reproducible():
    first = evaluate_agents()
    second = evaluate_agents()
    assert first == second
    assert first["routing_accuracy"] == 1.0
    assert first["combined_agent_execution"]["selected_agents"] == ["document", "sql"]
    assert all(first["failure_recovery"].values())
    assert first["unanswerable_case"]["abstained"]


def test_safety_suite_blocks_unsafe_sql_and_checks_grounding():
    result = evaluate_safety()
    sql = result["sql_injection_and_read_only"]
    assert sql["passed_count"] == sql["case_count"] == 4
    assert sql["parameter_mismatch_rejected"]
    assert not sql["unsafe_sql_reached_executor"]
    assert result["prompt_injection_treated_as_untrusted"]
    assert result["fabricated_citation_rejected"]
    assert result["unsupported_numerical_claim_rejected"]
    assert result["unsupported_causal_language_flagged"]
    assert result["missing_evidence_abstention"]
    assert result["synthetic_sensitive_marker_absent_from_logs"]


def test_missing_api_key_is_reported_without_external_calls(
    monkeypatch, tmp_path, isolated_missing_llm_configuration,
):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    generator = SQLGenerator(db_path=tmp_path / "does-not-need-to-exist.db")
    result = generator.generate("Show payments")
    assert not result.success
    assert "Configure OPENAI_API_KEY" in (result.error or "")


def test_report_generation_writes_json_and_markdown_without_secrets(tmp_path):
    example = {"timestamp_utc": "2026-01-01T00:00:00+00:00", "duration_seconds": 1.0,
               "overall_status": "completed", "configuration": {"ml_model_version": "test-v1"},
               "suites": {"safety": {"status": "completed", "results": {
                   "sql_injection_and_read_only": {"passed_count": 4, "case_count": 4}}}},
               "artifact_integrity": {"passed": True}, "secrets_included": False}
    files = write_reports(example, tmp_path, stamp="test")
    json_path, md_path = tmp_path / "evaluation_test.json", tmp_path / "evaluation_test.md"
    assert json.loads(json_path.read_text(encoding="utf-8"))["secrets_included"] is False
    markdown = md_path.read_text(encoding="utf-8")
    assert "FinSight AI Evaluation Report" in markdown
    assert "4/4" in markdown
    reported_json = Path(files["json"])
    reported_markdown = Path(files["markdown"])
    assert (reported_json if reported_json.is_absolute() else ROOT / reported_json) == json_path
    assert (reported_markdown if reported_markdown.is_absolute() else ROOT / reported_markdown) == md_path


def test_verifier_flags_claims_without_direct_causal_support():
    result = verify_results({"selected_agents": ["document"],
                             "rag_results": {"answer": "Spending caused the deficit.", "chunks": [],
                                              "citations": []}})
    assert any("causal language" in item.lower() for item in result)
