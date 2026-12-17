"""Text-to-SQL interaction that keeps query generation and validation on the backend."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import page_header, status_badge
from src.ui.services import llm_is_configured, llm_status, run_sql_question


def render_sql_analysis() -> None:
    """Render safe SQL question flow and structured execution output."""
    page_header("SQL analysis", "Ask natural-language questions of the financial ledger through the guarded SQL pipeline.")
    configured = llm_is_configured()
    if configured:
        status = llm_status()
        sql_model = status["text_to_sql_model"] if status["provider"] == "openai" else status["gemini_model"]
        st.caption(f"SQL generation: {status['provider']} / {sql_model} / timeout {status['timeout_seconds']}s")
    else:
        st.info("The selected LLM provider is not configured. The database remains readable; natural-language SQL generation will report unavailable.")
    with st.form("sql_analysis_form"):
        question = st.text_input("Financial question", placeholder="Show the top 5 vendors by payment amount.")
        submitted = st.form_submit_button("Generate and run query", type="primary")
    if not submitted:
        st.caption("Only the existing backend Text-to-SQL pipeline can execute a query. It validates a single read-only SELECT before execution.")
        return
    if not question.strip():
        st.warning("Enter a financial question.")
        return
    try:
        with st.spinner("Generating, validating and executing a read-only query…"):
            response = run_sql_question(question.strip())
    except Exception as exc:
        st.error(f"The SQL analysis request failed ({type(exc).__name__}). No frontend SQL was executed.")
        return

    st.subheader("Request")
    st.write(response.get("original_question", question))
    status_col, execution_col, count_col = st.columns(3)
    with status_col:
        status_badge("Validation", response.get("validation_status", "not_run"))
    with execution_col:
        status_badge("Execution", response.get("execution_status", "not_run"))
    with count_col:
        st.metric("Returned records", response.get("result_count", 0))

    if response.get("generated_sql"):
        st.markdown("**Generated SQL**")
        st.code(response["generated_sql"], language="sql")
    if response.get("explanation"):
        st.markdown("**Explanation**")
        st.write(response["explanation"])
    if response.get("error_message"):
        st.warning(response["error_message"])
    metrics = response.get("generation_metrics") or {}
    if metrics:
        st.caption(f"Generation: {metrics.get('latency_ms', 'n/a')} ms · {metrics.get('total_tokens', 'n/a')} tokens")
    rows = response.get("result_rows", [])
    if rows:
        st.subheader("Query results")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if response.get("truncated"):
            st.caption("The backend row limit was reached; the displayed result is truncated.")
    elif response.get("execution_status") == "succeeded":
        st.info("The validated query completed and returned no records.")
