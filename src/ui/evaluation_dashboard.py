"""Evaluation report browser backed by generated machine-readable reports."""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.ui.components import metric_row, page_header
from src.ui.services import EVALUATION_DIR, load_latest_evaluation_report


def _value(metrics: dict[str, Any], key: str) -> str:
    value = metrics.get(key)
    return f"{value:.3f}" if isinstance(value, (int, float)) else "—"


def render_evaluation_dashboard() -> None:
    """Render latest recorded component metrics and evaluation-mode caveats."""
    page_header("Evaluation & responsible AI", "View measured backend results and their test conditions.")
    if st.button("Refresh evaluation report", key="refresh_evaluation"):
        load_latest_evaluation_report.clear()
    report, filename = load_latest_evaluation_report()
    if not report:
        st.info(f"No readable JSON evaluation report was found in {EVALUATION_DIR}.")
        st.caption("Run the local evaluation command to create a report.")
        return
    st.caption(f"Latest report: {filename} · started {report.get('timestamp_utc', 'timestamp unavailable')}")
    config = report.get("configuration", {})
    st.info(f"Evaluation mode: {config.get('generation_mode', 'not recorded')}. Live LLM evaluation is not implied by deterministic or mocked results.")

    suites = report.get("suites", {})
    rag_suite = suites.get("rag", {})
    rag = rag_suite.get("results", {})
    if rag_suite.get("status") == "completed":
        st.subheader("Document retrieval")
        metric_row([
            (f"Precision@{rag.get('k', 'K')}", _value(rag, "mean_precision_at_k"), None),
            (f"Recall@{rag.get('k', 'K')}", _value(rag, "mean_recall_at_k"), None),
            ("MRR", _value(rag, "mean_reciprocal_rank"), None),
            ("Expected page hit", _value(rag, "page_citation_correctness_rate"), None),
        ])
        if rag.get("answer_generation_evaluated") is False:
            st.caption("These are retrieval measurements; answer generation and live citation generation were not evaluated.")
    elif rag_suite.get("error"):
        st.warning(f"RAG evaluation unavailable: {rag_suite['error']}")

    sql_suite = suites.get("sql", {})
    sql = sql_suite.get("results", {})
    if sql_suite.get("status") == "completed":
        st.subheader("SQL pipeline")
        metric_row([
            ("Execution accuracy · mocked cases", _value(sql, "execution_accuracy"), None),
            ("Execution success", _value(sql, "sql_execution_success_rate"), None),
            ("Schema adherence", _value(sql, "schema_adherence_rate"), None),
            ("Cases", str(sql.get("case_count", "—")), None),
        ])
        st.caption(sql.get("generation_source", "Generation method not recorded."))

    ml_suite = suites.get("ml", {})
    ml = ml_suite.get("results", {})
    if ml_suite.get("status") == "completed":
        baseline = ml.get("saved_model_baseline", {})
        holdout = ml.get("chronological_holdout_diagnostic", {})
        st.subheader("Anomaly model · chronological holdout")
        metric_row([
            ("Precision", _value(holdout, "precision"), None),
            ("Recall", _value(holdout, "recall"), None),
            ("F1", _value(holdout, "f1"), None),
            ("ROC-AUC", _value(holdout, "roc_auc"), None),
        ])
        st.caption(f"Average precision: {_value(holdout, 'average_precision')} · model {ml.get('model_version', 'unavailable')}.")
        imbalance = ml.get("class_imbalance", {})
        st.warning(
            f"Synthetic anomaly prevalence: {imbalance.get('anomaly_prevalence', 'unavailable')}. "
            f"The saved-model in-sample precision was {_value(baseline, 'precision')}; this is not a fraud measure."
        )
        thresholds = ml.get("threshold_diagnostics", [])
        if thresholds:
            st.markdown("**In-sample threshold diagnostics**")
            st.dataframe(thresholds, hide_index=True, use_container_width=True)

    agent_suite = suites.get("agents", {})
    agents = agent_suite.get("results", {})
    if agent_suite.get("status") == "completed":
        st.subheader("Agent graph")
        metric_row([
            ("Routing accuracy", _value(agents, "routing_accuracy"), None),
            ("Graph completion", _value(agents, "graph_completion_rate"), None),
            ("Verification output", _value(agents, "verification_rate"), None),
            ("Response structure", _value(agents, "response_structure_rate"), None),
        ])
        st.caption(agents.get("execution_mode", "Execution mode unavailable."))

    safety_suite = suites.get("safety", {})
    safety = safety_suite.get("results", {})
    if safety_suite.get("status") == "completed":
        st.subheader("Safety checks")
        sql_checks = safety.get("sql_injection_and_read_only", {})
        checks = [
            ("Unsafe SQL blocked before executor", sql_checks.get("passed_count", 0) == sql_checks.get("case_count", -1)),
            ("Retrieved text treated as untrusted", safety.get("prompt_injection_treated_as_untrusted")),
            ("Fabricated citation rejected", safety.get("fabricated_citation_rejected")),
            ("Unsupported numerical claim rejected", safety.get("unsupported_numerical_claim_rejected")),
            ("Unsupported causal language flagged", safety.get("unsupported_causal_language_flagged")),
            ("No-evidence abstention", safety.get("missing_evidence_abstention")),
            ("Synthetic marker absent from logs", safety.get("synthetic_sensitive_marker_absent_from_logs")),
        ]
        for label, passed in checks:
            (st.success if passed else st.error)(f"{'PASS' if passed else 'FAIL'} · {label}")

    for name, suite in suites.items():
        if suite.get("status") != "completed":
            st.error(f"{name.title()} evaluation status: {suite.get('status', 'unavailable')} · {suite.get('error', '')}")
    with st.expander("Report configuration and limitations"):
        st.json({"configuration": config, "artifact_integrity": report.get("artifact_integrity"),
                 "secrets_included": report.get("secrets_included")})
        st.caption("Evaluation pass rates do not establish production suitability. Review the report's stated dataset and model limitations.")
