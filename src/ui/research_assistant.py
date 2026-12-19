"""Conversational UI for the existing LangGraph financial research workflow."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from src.rag.rag_pipeline import INSUFFICIENT_EVIDENCE
from src.ui.components import page_header
from src.ui.services import llm_is_configured, llm_status, run_research_question


def render_research_assistant() -> None:
    """Render a session-persistent chat interface over the existing graph."""
    page_header("AI research assistant",
                "One question can draw on RBI documents, the financial ledger, and saved anomaly signals.",
                eyebrow="INTELLIGENCE WORKSPACE")
    if llm_is_configured():
        status = llm_status()
        mode = (f"{str(status['provider']).title()} generation available · "
                f"{status['model']} · {status['timeout_seconds']} sec timeout")
        status_label = "MODEL CONNECTED"
    else:
        mode = "Local retrieval and analysis are ready. Generated answers need a configured provider key."
        status_label = "LOCAL MODE"
    st.markdown(
        f'<div class="fs-hero-strip"><div><strong>{status_label}</strong><br>'
        f'<span>{escape(mode)}</span></div><div class="fs-status-top">'
        '<span class="fs-status-dot"></span><span>GROUNDED · EVIDENCE FIRST</span></div></div>',
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("finsight_chat_history", [])
    st.session_state.setdefault("finsight_agent_runs", [])
    pending_question = st.session_state.pop("finsight_pending_prompt", None)
    if not st.session_state["finsight_chat_history"]:
        st.markdown("#### Start with a question")
        st.markdown('<div class="fs-section-note">Choose a suggested prompt or write your own below.</div>',
                    unsafe_allow_html=True)
        prompts = [
            ("Ledger analysis", "Show the top 5 vendors by payment amount."),
            ("Document research", "What did the RBI report say about the surplus?"),
            ("Risk signals", "Find unusual transactions and explain the strongest signals."),
        ]
        columns = st.columns(3)
        for column, (title, prompt) in zip(columns, prompts):
            with column:
                st.markdown(
                    f'<div class="fs-prompt-card"><strong>{title}</strong>'
                    f'<span>{prompt}</span></div>',
                    unsafe_allow_html=True,
                )
                if st.button("Use this prompt", key=f"assistant_prompt_{title}", use_container_width=True):
                    st.session_state["finsight_pending_prompt"] = prompt
                    st.rerun()

    for entry in st.session_state["finsight_chat_history"]:
        with st.chat_message(entry["role"]):
            if entry["role"] == "user":
                st.markdown(entry["content"])
            else:
                _render_assistant_result(entry["result"])

    question = st.chat_input("Ask about the ledger, RBI research, or anomaly signals…",
                             key="finsight_question") or pending_question
    if question and question.strip():
        st.session_state["finsight_chat_history"].append({"role": "user", "content": question.strip()})
        with st.chat_message("user"):
            st.markdown(question.strip())
        with st.chat_message("assistant"):
            try:
                with st.spinner("Routing the question and gathering evidence…"):
                    result = run_research_question(question.strip())
            except Exception as exc:
                # Preserve the failure without presenting an invented answer or false agent statuses.
                result = {"question": question.strip(), "selected_agents": [], "agent_status": {},
                          "agent_durations_ms": {}, "evidence": [], "verification_findings": [],
                          "final_answer": "The research request could not be completed. No answer was generated.",
                          "execution_status": "failed", "errors": [type(exc).__name__], "warnings": [],
                          "execution_trace": {"question": question.strip(), "selected_agents": [],
                                              "agent_status": {}, "agent_durations_ms": {},
                                              "errors": [type(exc).__name__], "warnings": []}}
            _render_assistant_result(result)
            st.session_state["finsight_chat_history"].append(
                {"role": "assistant", "content": result.get("final_answer", ""), "result": result})
            st.session_state["finsight_agent_runs"].append(result)
            st.session_state["finsight_agent_runs"] = st.session_state["finsight_agent_runs"][-20:]


def _render_assistant_result(result: dict[str, Any]) -> None:
    """Render response plus real trace, supporting evidence and recorded limitations."""
    st.markdown(result.get("final_answer") or "No answer was returned.")
    selected = result.get("selected_agents", [])
    if selected:
        st.caption("Selected agents: " + " · ".join(selected))
    else:
        st.caption("No agent selection was returned.")
    with st.expander("Execution trace and supporting evidence", expanded=False):
        trace = result.get("execution_trace", {})
        st.write(f"Execution ID: {trace.get('execution_id', result.get('execution_id', 'unavailable'))}")
        st.write(f"Execution status: {result.get('execution_status', 'unavailable')}")
        statuses = trace.get("agent_status", result.get("agent_status", {}))
        durations = trace.get("agent_durations_ms", result.get("agent_durations_ms", {}))
        if statuses:
            st.markdown("**Recorded node status**")
            st.dataframe(pd.DataFrame(
                [{"node": name, "status": status, "duration_ms": durations.get(name)}
                 for name, status in statuses.items()]), hide_index=True, use_container_width=True)
        findings = result.get("verification_findings", trace.get("verification_findings", []))
        for finding in findings:
            st.warning(finding)
        for warning in result.get("warnings", trace.get("warnings", [])):
            st.warning(warning)
        for error in result.get("errors", trace.get("errors", [])):
            st.error(f"Recorded issue: {error}")
        _render_evidence(result)


def _render_evidence(result: dict[str, Any]) -> None:
    """Display document citations, validated SQL output and ML flags separately."""
    rag = result.get("rag_results") or {}
    chunks = rag.get("chunks", [])
    if chunks:
        st.markdown("**Document evidence**")
        for chunk in chunks:
            item = asdict(chunk) if is_dataclass(chunk) else chunk
            source = item.get("source", "Unknown source")
            page = item.get("page", "?")
            score = item.get("similarity")
            label = f"{source} · page {page}" + (f" · relevance {float(score):.3f}" if score is not None else "")
            with st.expander(label):
                st.write(item.get("text", ""))
    citations = rag.get("citations", [])
    if citations:
        st.caption("Citations: " + "; ".join(f"{item['source']}, p. {item['page']}" for item in citations))
    elif "document" in result.get("selected_agents", []) and rag.get("answer") == INSUFFICIENT_EVIDENCE:
        st.info("The document pipeline did not return a supported answer or citation.")

    sql = result.get("sql_result") or {}
    if sql:
        st.markdown("**Database evidence**")
        if sql.get("generated_sql"):
            st.code(sql["generated_sql"], language="sql")
        st.caption(f"Validation: {sql.get('validation_status', 'not run')} · Execution: {sql.get('execution_status', 'not run')}")
        if sql.get("result_rows"):
            st.dataframe(pd.DataFrame(sql["result_rows"]), hide_index=True, use_container_width=True)
        if sql.get("error_message"):
            st.warning(sql["error_message"])

    ml = result.get("ml_results") or {}
    if ml:
        st.markdown("**Potential anomaly evidence**")
        st.caption(ml.get("caveat", "A flagged transaction is a potential anomaly, not confirmed fraud."))
        if ml.get("findings"):
            st.dataframe(pd.DataFrame(ml["findings"]), hide_index=True, use_container_width=True)
