"""Cached Streamlit adapters for the reusable application services."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.application_services import (
    EVALUATION_DIR,
    MODEL_METADATA_PATH,
    PREDICTIONS_PATH,
    ROOT,
    get_financial_graph as _get_financial_graph,
    get_retriever as _get_retriever,
    get_sql_pipeline as _get_sql_pipeline,
    load_anomaly_outputs as _load_anomaly_outputs,
    load_dashboard_data as _load_dashboard_data,
    load_latest_evaluation_report as _load_latest_evaluation_report,
    run_research_question as _run_research_question,
    run_sql_question as _run_sql_question,
)
from src.agents.financial_graph import FinancialIntelligenceGraph
from src.llm.config import install_streamlit_secret, load_llm_config
from src.rag.retriever import Retriever
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline
from src.database.load_database import DB_PATH


@st.cache_data(ttl=60, show_spinner=False)
def load_dashboard_data(db_path: str = str(DB_PATH)) -> dict[str, pd.DataFrame | dict[str, Any]]:
    return _load_dashboard_data(db_path)


@st.cache_data(ttl=120, show_spinner=False)
def load_anomaly_outputs(
    prediction_path: str = str(PREDICTIONS_PATH),
    metadata_path: str = str(MODEL_METADATA_PATH),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    return _load_anomaly_outputs(prediction_path, metadata_path)


@st.cache_data(ttl=30, show_spinner=False)
def load_latest_evaluation_report(
    report_dir: str = str(EVALUATION_DIR),
) -> tuple[dict[str, Any] | None, str | None]:
    return _load_latest_evaluation_report(report_dir)


@st.cache_resource(show_spinner=False)
def get_retriever() -> Retriever:
    return _get_retriever()


@st.cache_resource(show_spinner=False)
def get_financial_graph() -> FinancialIntelligenceGraph:
    _configure_key_from_streamlit_secrets()
    return _get_financial_graph()


@st.cache_resource(show_spinner=False)
def get_sql_pipeline() -> TextToSQLPipeline:
    _configure_key_from_streamlit_secrets()
    return _get_sql_pipeline()


def run_research_question(question: str, graph: Any | None = None) -> dict[str, Any]:
    workflow = graph if graph is not None else get_financial_graph()
    return _run_research_question(question, workflow)


def run_sql_question(question: str, pipeline: Any | None = None) -> dict[str, Any]:
    sql_pipeline = pipeline if pipeline is not None else get_sql_pipeline()
    return _run_sql_question(question, sql_pipeline)


def _configure_key_from_streamlit_secrets() -> None:
    """Expose a configured Streamlit secret to existing providers in process memory only."""
    try:
        config = load_llm_config(streamlit_secrets=st.secrets)
    except Exception:
        return
    install_streamlit_secret(config)


def llm_is_configured() -> bool:
    """Return a boolean without exposing or logging the credential value."""
    try:
        _configure_key_from_streamlit_secrets()
        return load_llm_config(streamlit_secrets=st.secrets).available
    except Exception:
        return False


def llm_status() -> dict[str, str | int | float | bool]:
    """Expose provider availability and model settings, never credentials."""
    try:
        _configure_key_from_streamlit_secrets()
        return load_llm_config(streamlit_secrets=st.secrets).public_settings()
    except Exception:
        return {"provider": "gemini", "available": False, "model": "unconfigured",
                "openai_model": "unconfigured", "text_to_sql_model": "unconfigured",
                "timeout_seconds": 30, "max_retries": 1, "key_source": "unconfigured"}


def api_key_is_configured(*values: str | None) -> bool:
    """Check credential availability without returning or logging any credential."""
    placeholders = {"your_openai_api_key_here", "your_gemini_api_key_here"}
    return any(value and value.strip() and value.strip() not in placeholders for value in values)
