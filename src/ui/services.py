"""Read-only backend adapters and cached data access for the Streamlit UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.agents.financial_graph import FinancialIntelligenceGraph
from src.agents.document_agent import DocumentResearchAgent
from src.database.load_database import DB_PATH
from src.rag.rag_pipeline import RAGPipeline
from src.rag.retriever import Retriever
from src.rag.vector_store import VectorStore
from src.text_to_sql.schema_inspector import connect_readonly
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline
from src.llm.config import install_streamlit_secret, load_llm_config

ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_PATH = ROOT / "experiments" / "anomaly_detection" / "transaction_anomaly_predictions.csv"
MODEL_METADATA_PATH = ROOT / "experiments" / "anomaly_detection" / "model_metadata.json"
EVALUATION_DIR = ROOT / "experiments" / "evaluation"


@st.cache_data(ttl=60, show_spinner=False)
def load_dashboard_data(db_path: str = str(DB_PATH)) -> dict[str, pd.DataFrame | dict[str, Any]]:
    """Read dashboard aggregates and chart series from the existing SQLite database."""
    path = Path(db_path).resolve()
    if not path.is_file():
        raise FileNotFoundError("Financial database is not available.")
    connection = connect_readonly(path)
    try:
        counts = pd.read_sql_query(
            """SELECT
                 (SELECT COUNT(*) FROM transactions) AS transaction_count,
                 (SELECT COALESCE(SUM(amount), 0) FROM payments) AS payment_amount,
                 (SELECT COUNT(*) FROM vendors) AS vendor_count,
                 (SELECT COUNT(*) FROM payments) AS payment_count""", connection)
        cash = pd.read_sql_query(
            "SELECT month, opening_balance, total_inflows, total_outflows, closing_balance "
            "FROM cash_balances ORDER BY month", connection)
        transactions = pd.read_sql_query(
            "SELECT currency, transaction_type, COUNT(*) AS record_count, SUM(amount) AS amount_total "
            "FROM transactions WHERE status='COMPLETED' GROUP BY currency, transaction_type "
            "ORDER BY currency, transaction_type", connection)
        statuses = pd.read_sql_query(
            "SELECT status, COUNT(*) AS record_count FROM transactions GROUP BY status ORDER BY status",
            connection)
        payment_trend = pd.read_sql_query(
            "SELECT strftime('%Y-%m', invoice_date) AS month, payment_status, SUM(amount) AS amount_total "
            "FROM payments GROUP BY month, payment_status ORDER BY month", connection)
    finally:
        connection.close()
    return {"counts": counts.iloc[0].to_dict(), "cash": cash, "transactions": transactions,
            "statuses": statuses, "payment_trend": payment_trend}


@st.cache_data(ttl=120, show_spinner=False)
def load_anomaly_outputs(prediction_path: str = str(PREDICTIONS_PATH),
                         metadata_path: str = str(MODEL_METADATA_PATH)) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read saved prediction outputs and model metadata without scoring or retraining."""
    predictions_file = Path(prediction_path)
    if not predictions_file.is_file():
        return pd.DataFrame(), {}
    data = pd.read_csv(predictions_file)
    if "transaction_date" in data:
        data["transaction_date"] = pd.to_datetime(data["transaction_date"], errors="coerce")
    if "predicted_anomaly" in data:
        data["predicted_anomaly"] = data["predicted_anomaly"].astype(bool)
    metadata_file = Path(metadata_path)
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if metadata_file.is_file() else {}
    return data, metadata


@st.cache_data(ttl=30, show_spinner=False)
def load_latest_evaluation_report(report_dir: str = str(EVALUATION_DIR)) -> tuple[dict[str, Any] | None, str | None]:
    """Load the latest timestamped JSON evaluation report, if one exists."""
    directory = Path(report_dir)
    reports = sorted(directory.glob("evaluation_*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not reports:
        return None, None
    selected = reports[0]
    try:
        return json.loads(selected.read_text(encoding="utf-8")), selected.name
    except (OSError, json.JSONDecodeError):
        return None, selected.name


@st.cache_resource(show_spinner=False)
def get_financial_graph() -> FinancialIntelligenceGraph:
    """Create one reusable graph; no model call or document indexing happens here."""
    _configure_key_from_streamlit_secrets()
    return FinancialIntelligenceGraph(document_agent=DocumentResearchAgent(RAGPipeline(get_retriever())))


@st.cache_resource(show_spinner=False)
def get_retriever() -> Retriever:
    """Open the existing persisted Chroma index without adding or reindexing documents."""
    return Retriever(VectorStore())


@st.cache_resource(show_spinner=False)
def get_sql_pipeline() -> TextToSQLPipeline:
    """Create the existing schema-aware SQL pipeline once per app process."""
    _configure_key_from_streamlit_secrets()
    return TextToSQLPipeline()


def run_research_question(question: str, graph: Any | None = None) -> dict[str, Any]:
    """Pass a UI question through the existing LangGraph orchestration boundary."""
    workflow = graph if graph is not None else get_financial_graph()
    return workflow.run(question)


def run_sql_question(question: str, pipeline: Any | None = None) -> dict[str, Any]:
    """Pass a UI question through the existing validated Text-to-SQL boundary."""
    sql_pipeline = pipeline if pipeline is not None else get_sql_pipeline()
    return sql_pipeline.ask(question)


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
        return {"provider": "gemini", "available": False, "model": "unconfigured", "openai_model": "unconfigured",
                "text_to_sql_model": "unconfigured", "timeout_seconds": 30,
                "max_retries": 1, "key_source": "unconfigured"}


def api_key_is_configured(*values: str | None) -> bool:
    """Check credential availability without returning or logging any credential."""
    placeholders = {"your_openai_api_key_here", "your_gemini_api_key_here"}
    return any(value and value.strip() and value.strip() not in placeholders for value in values)
