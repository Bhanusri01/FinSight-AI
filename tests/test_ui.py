"""Streamlit startup and local backend integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ui.services import (
    api_key_is_configured, load_anomaly_outputs, load_dashboard_data,
    load_latest_evaluation_report, run_research_question, run_sql_question,
)
from src.text_to_sql.sql_generator import SQLGenerator
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_application_starts_and_renders_dashboard():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    assert len(app.exception) == 0
    assert app.title[0].value == "Financial overview"
    assert len(app.metric) >= 4


@pytest.mark.parametrize("page", [
    "AI Research Assistant", "Document Research", "SQL Analysis",
    "Anomaly Detection", "Agent Activity", "Evaluation",
])
def test_each_dashboard_page_renders_without_backend_side_effects(page: str):
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    app.radio[0].set_value(page).run()
    assert len(app.exception) == 0


def test_dashboard_metrics_read_actual_database():
    load_dashboard_data.clear()
    result = load_dashboard_data()
    assert result["counts"]["transaction_count"] == 10_000
    assert result["counts"]["vendor_count"] == 100
    assert result["counts"]["payment_count"] == 2_000
    assert len(result["cash"]) == 24
    assert not result["transactions"].empty


def test_research_page_service_delegates_to_existing_graph():
    class StubGraph:
        def __init__(self):
            self.questions = []

        def run(self, question: str):
            self.questions.append(question)
            return {"final_answer": "test response", "selected_agents": ["document"]}

    graph = StubGraph()
    result = run_research_question("What does the report say?", graph=graph)
    assert graph.questions == ["What does the report say?"]
    assert result["final_answer"] == "test response"


def test_sql_page_service_uses_real_guarded_pipeline_with_mock_provider():
    class Provider:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return '{"sql":"SELECT COUNT(*) AS vendor_count FROM vendors","parameters":{}}'

    pipeline = TextToSQLPipeline(generator=SQLGenerator(provider=Provider()))
    result = run_sql_question("How many vendors are recorded?", pipeline=pipeline)
    assert result["validation_status"] == "passed"
    assert result["execution_status"] == "succeeded"
    assert result["result_rows"] == [{"vendor_count": 100}]


def test_anomaly_page_loads_existing_predictions_without_scoring():
    predictions, metadata = load_anomaly_outputs()
    assert len(predictions) == 10_000
    assert "predicted_anomaly" in predictions
    assert metadata["model_version"] == "isolation-forest-v1"


def test_evaluation_page_loads_latest_generated_report():
    report, filename = load_latest_evaluation_report()
    assert report is not None
    assert filename and filename.startswith("evaluation_")
    assert report["suites"]["rag"]["status"] == "completed"


def test_missing_api_key_is_a_supported_local_mode():
    assert not api_key_is_configured(None, None)
    assert not api_key_is_configured("your_openai_api_key_here")
    assert api_key_is_configured("synthetic-test-key")


def test_database_failure_is_reportable_without_creating_a_database(tmp_path):
    missing_path = tmp_path / "missing" / "financial.db"
    with pytest.raises(FileNotFoundError):
        load_dashboard_data(str(missing_path))
    assert not missing_path.exists()
