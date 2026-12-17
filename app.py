"""FinSight AI local Streamlit application entry point."""

from __future__ import annotations

import streamlit as st

from src.ui.agent_monitor import render_agent_monitor
from src.ui.anomaly_dashboard import render_anomaly_dashboard
from src.ui.dashboard import render_dashboard
from src.ui.document_research import render_document_research
from src.ui.evaluation_dashboard import render_evaluation_dashboard
from src.ui.knowledge_graph import render_knowledge_graph
from src.ui.research_assistant import render_research_assistant
from src.ui.sql_analysis import render_sql_analysis
from src.ui.services import llm_status
from src.ui.styles import apply_theme

st.set_page_config(page_title="FinSight AI", page_icon="◈", layout="wide",
                   initial_sidebar_state="expanded")
apply_theme()

PAGES = (
    "Overview",
    "AI Research Assistant",
    "Document Research",
    "SQL Analysis",
    "Anomaly Detection",
    "Agent Activity",
    "Evaluation",
    "Knowledge Graph",
)

with st.sidebar:
    st.markdown(
        '<div class="fs-brand"><span class="fs-brand-mark">FS</span>'
        '<span class="fs-brand-name">FinSight AI</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="fs-eyebrow">FINANCIAL INTELLIGENCE</div>', unsafe_allow_html=True)
    st.caption("Agentic Financial Research & Intelligence Platform")
    page = st.radio("Workspace", PAGES, label_visibility="collapsed", key="finsight_navigation")
    st.divider()
    status = llm_status()
    if status.get("available"):
        st.success(f"{str(status['provider']).title()} · {status['model']}")
        st.caption(f"Provider timeout: {status['timeout_seconds']}s")
    else:
        provider = str(status.get("provider", "gemini"))
        key_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        st.warning(f"Local mode · {provider.title()} not configured")
        st.caption(f"Set {key_name} locally to enable generated answers. No credential is displayed.")
        st.caption("Document search and local financial tools remain available.")
    st.caption("Synthetic financial data · Local read-only analysis")

if page == "Overview":
    render_dashboard()
elif page == "AI Research Assistant":
    render_research_assistant()
elif page == "Document Research":
    render_document_research()
elif page == "SQL Analysis":
    render_sql_analysis()
elif page == "Anomaly Detection":
    render_anomaly_dashboard()
elif page == "Agent Activity":
    render_agent_monitor()
elif page == "Evaluation":
    render_evaluation_dashboard()
elif page == "Knowledge Graph":
    render_knowledge_graph()
