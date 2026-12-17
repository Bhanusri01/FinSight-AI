"""Agent activity view based on recorded LangGraph execution state."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.components import page_header


def render_agent_monitor() -> None:
    """Show only nodes and outputs recorded by graph runs in this session."""
    page_header("Agent activity", "Review routing, node timing, verification and outputs from this session.")
    runs = st.session_state.get("finsight_agent_runs", [])
    if not runs:
        st.info("No graph executions have been recorded in this session. Start with the AI Research Assistant.")
        return
    choices = list(range(len(runs)))
    selected_index = st.selectbox("Execution", choices, index=len(choices) - 1,
                                  format_func=lambda index: (
                                      f"{runs[index].get('execution_id') or runs[index].get('execution_trace', {}).get('execution_id', 'unknown')} · "
                                      f"{runs[index].get('question', 'Question unavailable')[:70]}"),
                                  key="agent_execution_choice")
    result = runs[selected_index]
    trace = result.get("execution_trace", {})
    st.markdown(f"**Question:** {result.get('question', trace.get('question', 'Unavailable'))}")
    st.caption(f"Execution ID: {trace.get('execution_id', result.get('execution_id', 'unavailable'))}")
    st.caption(f"Selected agents: {', '.join(result.get('selected_agents', [])) or 'none recorded'}")
    st.caption(f"Routing: {trace.get('routing_mode', 'deterministic')}")
    st.write(f"Execution status: **{result.get('execution_status', 'unavailable')}**")

    statuses = trace.get("agent_status", result.get("agent_status", {}))
    durations = trace.get("agent_durations_ms", result.get("agent_durations_ms", {}))
    if statuses:
        status_rows = [{"Node": node, "Recorded status": status,
                        "Duration (ms)": durations.get(node)} for node, status in statuses.items()]
        st.subheader("Node execution")
        st.dataframe(pd.DataFrame(status_rows), hide_index=True, use_container_width=True)
    metrics = trace.get("agent_llm_metrics", result.get("agent_llm_metrics", {}))
    if metrics:
        st.subheader("Model usage")
        st.dataframe(pd.DataFrame([{"Agent": name, **details} for name, details in metrics.items()]),
                     hide_index=True, use_container_width=True)
    elif result.get("selected_agents"):
        st.warning("The graph did not return node status details for this execution.")
    else:
        st.info("No selected agent or node status was recorded for this failed request.")

    findings = trace.get("verification_findings", result.get("verification_findings", []))
    if findings:
        st.subheader("Verification")
        for finding in findings:
            st.write(f"• {finding}")
    for warning in trace.get("warnings", result.get("warnings", [])):
        st.warning(warning)
    for error in trace.get("errors", result.get("errors", [])):
        st.error(f"Recorded error: {error}")

    with st.expander("Recorded agent outputs", expanded=False):
        for agent, key in (("document", "rag_results"), ("sql", "sql_result"), ("anomaly", "ml_results")):
            if agent in result.get("selected_agents", []) and result.get(key) is not None:
                st.markdown(f"**{agent.title()} output**")
                output = result[key]
                if agent == "document":
                    st.write({"answer": output.get("answer"), "citations": output.get("citations"),
                              "retrieved_chunks": len(output.get("chunks", []))})
                elif agent == "sql":
                    st.write({"validation_status": output.get("validation_status"),
                              "execution_status": output.get("execution_status"),
                              "result_count": output.get("result_count"),
                              "generated_sql": output.get("generated_sql")})
                    if output.get("result_rows"):
                        st.dataframe(pd.DataFrame(output["result_rows"]), hide_index=True, use_container_width=True)
                else:
                    st.write({"row_count": output.get("row_count"), "flagged_count": output.get("flagged_count"),
                              "model_version": output.get("model_version"), "caveat": output.get("caveat")})
