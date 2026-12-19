"""Reusable application services shared by the React API and legacy Streamlit UI."""

from __future__ import annotations

import json
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.database.load_database import DB_PATH
from src.llm.config import LLMConfig, install_streamlit_secret, load_llm_config
from src.text_to_sql.schema_inspector import connect_readonly

if TYPE_CHECKING:
    from src.agents.financial_graph import FinancialIntelligenceGraph
    from src.rag.retriever import Retriever
    from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_PATH = ROOT / "experiments" / "anomaly_detection" / "transaction_anomaly_predictions.csv"
MODEL_METADATA_PATH = ROOT / "experiments" / "anomaly_detection" / "model_metadata.json"
EVALUATION_DIR = ROOT / "experiments" / "evaluation"


def load_dashboard_data(db_path: str = str(DB_PATH)) -> dict[str, pd.DataFrame | dict[str, Any]]:
    """Read financial aggregates and time series through a read-only connection."""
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


def load_anomaly_outputs(prediction_path: str = str(PREDICTIONS_PATH),
                         metadata_path: str = str(MODEL_METADATA_PATH)) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read saved anomaly predictions and metadata without retraining or rescoring."""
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


def load_latest_evaluation_report(
    report_dir: str = str(EVALUATION_DIR),
) -> tuple[dict[str, Any] | None, str | None]:
    """Load the newest saved report without starting an evaluation run."""
    directory = Path(report_dir)
    reports = sorted(directory.glob("evaluation_*.json"),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    if not reports:
        return None, None
    selected = reports[0]
    try:
        return json.loads(selected.read_text(encoding="utf-8")), selected.name
    except (OSError, json.JSONDecodeError):
        return None, selected.name


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """Reuse the persistent document index for this local API process."""
    from src.rag.retriever import Retriever
    from src.rag.vector_store import VectorStore

    return Retriever(VectorStore())


@lru_cache(maxsize=1)
def get_financial_graph() -> FinancialIntelligenceGraph:
    """Build the existing multi-agent graph once for this API process."""
    from src.agents.document_agent import DocumentResearchAgent
    from src.agents.financial_graph import FinancialIntelligenceGraph
    from src.rag.rag_pipeline import RAGPipeline

    return FinancialIntelligenceGraph(
        document_agent=DocumentResearchAgent(RAGPipeline(get_retriever())))


@lru_cache(maxsize=1)
def get_sql_pipeline() -> TextToSQLPipeline:
    """Build the existing guarded SQL pipeline once for this API process."""
    from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

    return TextToSQLPipeline()


def run_research_question(question: str, graph: Any | None = None) -> dict[str, Any]:
    """Run a question through the existing LangGraph orchestration."""
    configure_llm()
    workflow = graph if graph is not None else get_financial_graph()
    return workflow.run(question)


def run_sql_question(question: str, pipeline: Any | None = None) -> dict[str, Any]:
    """Run a question through the existing validated read-only SQL pipeline."""
    configure_llm()
    sql_pipeline = pipeline if pipeline is not None else get_sql_pipeline()
    return sql_pipeline.ask(question)


def configure_llm() -> LLMConfig:
    """Load local provider settings and expose a configured local secret to providers."""
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    if secrets_path.is_file():
        with secrets_path.open("rb") as secrets_file:
            secrets = tomllib.load(secrets_file)
    else:
        secrets = {}
    config = load_llm_config(streamlit_secrets=secrets)
    install_streamlit_secret(config)
    return config


def llm_status() -> dict[str, str | int | float | bool]:
    """Return display-safe provider configuration for the local frontend."""
    return configure_llm().public_settings()
