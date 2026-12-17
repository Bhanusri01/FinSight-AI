"""Mocked unit tests for the optional Google Gemini provider."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from src.llm.config import LLMConfig, LLMConfigurationError, load_llm_config
from src.llm.providers import (GeminiJSONProvider, GeminiTextProvider,
                               LLMProviderError, OpenAIJSONChatProvider,
                               create_text_provider)
from src.agents.financial_graph import FinancialIntelligenceGraph
from src.agents.router import (GeminiRouterProvider, OpenAIRouterProvider,
                               classify_question_detailed)
from src.rag.rag_pipeline import OpenAIChatProvider, RAGPipeline
from src.rag.retriever import RetrievedChunk
from src.text_to_sql.sql_generator import OpenAIProvider, SQLGenerator
from src.text_to_sql.text_to_sql_pipeline import TextToSQLPipeline


def _config(*, key: str | None = "synthetic-test-key", provider: str = "gemini") -> LLMConfig:
    """Build an isolated test configuration without touching the user's environment."""
    return LLMConfig(api_key=SecretStr(key) if key else None, provider=provider,
                     key_source="test", gemini_model="test-gemini", openai_model="test-openai",
                     text_to_sql_model="test-openai-sql")


class FakeModels:
    """Minimal shape of google-genai's synchronous models API."""

    def __init__(self, response=None, error=None) -> None:
        self.response, self.error, self.calls = response, error, []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


class FakeGeminiClient:
    def __init__(self, response=None, error=None) -> None:
        self.models = FakeModels(response=response, error=error)


def test_gemini_provider_initialization_and_generation() -> None:
    """Injected clients follow the provider interface and receive bounded requests."""
    response = SimpleNamespace(text="Grounded answer", model_version="test-gemini-v1",
                               usage_metadata=SimpleNamespace(prompt_token_count=12,
                                                              candidates_token_count=8,
                                                              total_token_count=20))
    client = FakeGeminiClient(response=response)
    provider = GeminiTextProvider(_config(), client=client)
    assert provider.model == "test-gemini"
    assert provider.complete("only evidence", "question") == "Grounded answer"
    call = client.models.calls[0]
    assert call["contents"] == "question"
    assert call["config"]["system_instruction"] == "only evidence"
    assert call["config"]["max_output_tokens"] <= 1200
    assert provider.last_metrics["input_tokens"] == 12
    assert provider.last_metrics["output_tokens"] == 8
    assert provider.last_metrics["total_tokens"] == 20
    assert provider.last_metrics["latency_ms"] >= 0


def test_official_gemini_sdk_client_uses_timeout_and_disables_retries() -> None:
    """Creating the official SDK client is local and configures one request attempt."""
    provider = GeminiTextProvider(_config())
    options = provider.client._api_client._http_options
    assert options.timeout == 30_000
    assert options.retry_options.attempts == 1


def test_gemini_missing_key_is_clear_and_secret_safe() -> None:
    """Selected Gemini without a key fails before client use and does not leak secrets."""
    with pytest.raises(LLMConfigurationError) as error:
        GeminiTextProvider(_config(key=None))
    assert "GEMINI_API_KEY" in str(error.value)
    assert "synthetic-test-key" not in str(error.value)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (RuntimeError("private provider details"), "request_failed"),
        (type("APIError", (Exception,), {"code": 400, "message": "API key not valid"})("private"), "authentication"),
        (type("APIError", (Exception,), {"code": 429, "message": "quota exceeded"})("private"), "quota_exceeded"),
        (TimeoutError("private timeout details"), "timeout"),
    ],
)
def test_gemini_provider_failures_are_classified_and_sanitized(error, expected: str) -> None:
    """Authentication, quota, timeout and generic errors never echo upstream bodies."""
    provider = GeminiTextProvider(_config(), client=FakeGeminiClient(error=error))
    with pytest.raises(LLMProviderError) as caught:
        provider.complete("system", "user")
    assert caught.value.code == expected
    assert "private" not in str(caught.value)


def test_gemini_malformed_response_and_json_mode() -> None:
    """Empty responses fail safely and JSON mode requests a compact structured result."""
    with pytest.raises(LLMProviderError, match="empty or malformed"):
        GeminiTextProvider(_config(), client=FakeGeminiClient(response=SimpleNamespace(text=" "))).complete(
            "system", "user")
    with pytest.raises(LLMProviderError, match="invalid JSON"):
        GeminiJSONProvider(_config(), client=FakeGeminiClient(
            response=SimpleNamespace(text="not JSON", usage_metadata=None)
        )).complete_json("system", "user")
    client = FakeGeminiClient(response=SimpleNamespace(text='{"agents":["sql"]}', usage_metadata=None))
    provider = GeminiJSONProvider(_config(), client=client)
    assert provider.complete_json("route", "question") == '{"agents":["sql"]}'
    assert client.models.calls[0]["config"]["response_mime_type"] == "application/json"
    assert client.models.calls[0]["config"]["max_output_tokens"] == 1000


def test_provider_factory_switches_gemini_and_openai() -> None:
    """The same shared factory selects Gemini or existing OpenAI adapters by config."""
    gemini = create_text_provider(_config(), json_mode=True, client=FakeGeminiClient())
    openai = create_text_provider(_config(provider="openai"), json_mode=True,
                                  client=SimpleNamespace(chat=SimpleNamespace(completions=None)))
    assert isinstance(gemini, GeminiJSONProvider)
    assert isinstance(openai, OpenAIJSONChatProvider)
    assert gemini.model == "test-gemini"
    assert openai.model == "test-openai"


def test_configuration_switches_provider_and_uses_matching_key() -> None:
    """Provider selection controls both the model family and required credential name."""
    gemini = load_llm_config(environ={"FINSIGHT_LLM_PROVIDER": "gemini",
                                     "GEMINI_API_KEY": "gemini-secret"},
                             dotenv_path=Path("missing.env"))
    openai = load_llm_config(environ={"FINSIGHT_LLM_PROVIDER": "openai",
                                     "OPENAI_API_KEY": "openai-secret"},
                             dotenv_path=Path("missing.env"))
    assert gemini.provider == "gemini" and gemini.available
    assert gemini.selected_model == gemini.gemini_model
    assert openai.provider == "openai" and openai.available
    assert openai.selected_model == openai.openai_model


def test_gemini_adapter_runs_rag_citation_and_grounding_checks() -> None:
    """The configured Gemini text adapter remains behind the established RAG interface."""
    class RetrieverStub:
        def retrieve(self, question: str, metadata_filter=None):
            return [RetrievedChunk(text="The RBI balance sheet increased by 10 per cent.",
                                   source="public-report.pdf", page=4,
                                   similarity=0.9, chunk_id="chunk-4")]

    client = FakeGeminiClient(response=SimpleNamespace(
        text="The report states it increased by 10 per cent [public-report.pdf, p. 4].",
        usage_metadata=None,
    ))
    provider = OpenAIChatProvider(config=_config(), client=client)
    result = RAGPipeline(RetrieverStub(), provider=provider).answer("What was the increase?")
    assert result["generation_status"] == "generated"
    assert result["citations"] == [{"source": "public-report.pdf", "page": 4}]
    assert client.models.calls[0]["config"]["max_output_tokens"] <= 1200


def test_gemini_json_adapter_runs_sql_through_validator_and_executor() -> None:
    """Gemini JSON SQL is still validated and executed only by the existing pipeline."""
    answer = json.dumps({"sql": "SELECT COUNT(*) AS n FROM transactions", "parameters": {}})
    client = FakeGeminiClient(response=SimpleNamespace(text=answer, usage_metadata=None))
    provider = OpenAIProvider(config=_config(), client=client)
    pipeline = TextToSQLPipeline(generator=SQLGenerator(provider=provider))
    result = pipeline.ask("Count transactions")
    assert result["validation_status"] == "passed"
    assert result["execution_status"] == "succeeded"
    assert result["result_rows"][0]["n"] == 10_000


def test_gemini_router_adapter_executes_through_verified_graph() -> None:
    """Gemini routing uses allowlisted agents and continues through graph verification."""
    client = FakeGeminiClient(response=SimpleNamespace(
        text='{"agents":["sql"]}', usage_metadata=None,
    ))

    class SQLAgent:
        def run(self, question: str) -> dict:
            return {"execution_status": "succeeded", "validation_status": "passed",
                    "result_count": 1, "result_rows": [{"n": 10000}],
                    "generated_sql": "SELECT COUNT(*) AS n FROM transactions"}

    graph = FinancialIntelligenceGraph(router_provider=GeminiRouterProvider(
        config=_config(), client=client), sql_agent=SQLAgent())  # type: ignore[arg-type]
    result = graph.run("How many transactions are there?")
    assert result["execution_trace"]["routing_mode"] == "llm"
    assert result["selected_agents"] == ["sql"]
    assert result["execution_status"] == "completed"
    schema = client.models.calls[0]["config"]["response_schema"]
    assert schema["required"] == ["agents"]
    assert schema["properties"]["agents"]["items"]["enum"] == ["document", "sql", "anomaly"]


@pytest.mark.parametrize(
    ("response", "expected_code"),
    [
        ('{"agents":[]}', "invalid_router_agents"),
        ('{"agents":"sql"}', "invalid_router_agents"),
        ('{"agents":["sql_agent"]}', "invalid_router_enum"),
        ('{"agents":["SQL"]}', "invalid_router_enum"),
        ('{"agents":["sql"],"reason":"extra"}', "invalid_router_fields"),
        ('{"reason":"missing agents"}', "invalid_router_fields"),
        ('[]', "invalid_router_shape"),
        ('```json\n{"agents":["sql"]}\n```', "malformed_response"),
        ('not JSON', "malformed_response"),
    ],
)
def test_gemini_router_rejects_malformed_or_unsupported_responses(
    response: str, expected_code: str,
) -> None:
    """Routing requires the exact JSON shape and allowlisted lowercase agent enums."""
    provider = GeminiRouterProvider(
        config=_config(), client=FakeGeminiClient(response=SimpleNamespace(text=response)),
    )
    with pytest.raises(LLMProviderError) as caught:
        provider.classify("Show transaction count.")
    assert caught.value.code == expected_code


def test_router_classes_reject_mismatched_provider_names() -> None:
    """OpenAI-named routing cannot silently construct Gemini while Gemini is explicit."""
    with pytest.raises(LLMConfigurationError, match="FINSIGHT_LLM_PROVIDER=openai"):
        OpenAIRouterProvider(config=_config())


def test_router_keeps_deterministic_fallback_for_provider_failures() -> None:
    """A real provider failure still degrades to deterministic selection with a warning."""
    class FailingRouter:
        def classify(self, question: str) -> list[str]:
            raise LLMProviderError("unavailable", "provider offline")

    kind, agents, warning = classify_question_detailed("Show transaction count.", FailingRouter())
    assert kind == "sql"
    assert agents == ["sql"]
    assert warning and "unavailable" in warning
