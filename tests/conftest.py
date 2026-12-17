"""Shared pytest isolation for provider credentials and opt-in live tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest

from src.agents import financial_graph
import src.llm.config as llm_config
from src.llm.config import load_llm_config
from src.text_to_sql import sql_generator


def pytest_addoption(parser: pytest.Parser) -> None:
    """Require a separate CLI opt-in in addition to the live-test environment flag."""
    parser.addoption("--run-live-llm", action="store_true", default=False,
                     help="Run marked tests that make real LLM API requests")


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker used for live requests."""
    config.addinivalue_line("markers", "live_llm: makes real external LLM API requests")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip live tests unless both explicit opt-ins are present."""
    enabled = config.getoption("--run-live-llm") and os.getenv("FINSIGHT_RUN_LIVE_LLM") == "1"
    if enabled:
        return
    skip_live = pytest.mark.skip(
        reason="live tests require --run-live-llm and FINSIGHT_RUN_LIVE_LLM=1"
    )
    for item in items:
        if item.get_closest_marker("live_llm"):
            item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def isolate_mocked_tests_from_user_llm_configuration(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Keep ordinary tests offline even when a real key exists in env or project .env."""
    live_run_enabled = (request.config.getoption("--run-live-llm")
                        and os.getenv("FINSIGHT_RUN_LIVE_LLM") == "1")
    if request.node.get_closest_marker("live_llm") and live_run_enabled:
        yield
        return

    monkeypatch.setenv("FINSIGHT_LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    project_dotenv = llm_config.ROOT / ".env"
    original_dotenv_values = llm_config.dotenv_values

    def dotenv_without_user_config(path, *args, **kwargs):
        try:
            if Path(path).resolve() == project_dotenv.resolve():
                return {}
        except (OSError, TypeError, ValueError):
            pass
        return original_dotenv_values(path, *args, **kwargs)

    monkeypatch.setattr(llm_config, "dotenv_values", dotenv_without_user_config)
    yield


@pytest.fixture
def isolated_missing_llm_configuration(monkeypatch: pytest.MonkeyPatch,
                                       tmp_path: Path) -> Iterator[None]:
    """Make missing-key tests independent of machine env, Streamlit secrets and project .env."""
    isolated_env = {"FINSIGHT_LLM_PROVIDER": "openai"}
    absent_dotenv = tmp_path / "intentionally-absent.env"

    def load_isolated_config():
        return load_llm_config(environ=isolated_env, dotenv_path=absent_dotenv)

    monkeypatch.setenv("FINSIGHT_LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(sql_generator, "load_llm_config", load_isolated_config)
    monkeypatch.setattr(financial_graph, "load_llm_config", load_isolated_config)
    yield
