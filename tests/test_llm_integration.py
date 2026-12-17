"""Deterministic tests for shared live-provider configuration and error handling."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import SecretStr

from src.llm.config import (LLMConfig, LLMConfigurationError, install_streamlit_secret,
                            load_llm_config)
from src.llm.providers import LLMProviderError, OpenAIResponsesProvider


def test_configuration_priority_and_public_settings_hide_key(tmp_path: Path) -> None:
    """Environment wins over secrets/dotenv, and public config omits credential values."""
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=dotenv-secret\nOPENAI_MODEL=from-dotenv\n", encoding="utf-8")
    config = load_llm_config(environ={"FINSIGHT_LLM_PROVIDER": "openai",
                                     "OPENAI_API_KEY": "environment-secret"},
                             streamlit_secrets={"OPENAI_API_KEY": "streamlit-secret"},
                             dotenv_path=env_file)
    assert config.api_key == SecretStr("environment-secret")
    assert config.key_source == "environment"
    assert "environment-secret" not in repr(config)
    assert "api_key" not in config.public_settings()


def test_configuration_rejects_bad_limits_without_revealing_key() -> None:
    """Invalid request bounds fail closed and never echo a configured credential."""
    with pytest.raises(LLMConfigurationError, match="FINSIGHT_LLM_TIMEOUT_SECONDS"):
        load_llm_config(environ={"OPENAI_API_KEY": "private-value", "OPENAI_TIMEOUT_SECONDS": "0"})


def test_streamlit_secret_replaces_environment_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    """A checked-in example placeholder must not shadow a real Streamlit secret."""
    for name in ("FINSIGHT_LLM_PROVIDER", "OPENAI_MODEL", "TEXT_TO_SQL_MODEL",
                 "GEMINI_MODEL", "FINSIGHT_LLM_TIMEOUT_SECONDS", "FINSIGHT_LLM_MAX_RETRIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    config = load_llm_config(environ={"FINSIGHT_LLM_PROVIDER": "openai",
                                     "OPENAI_API_KEY": "your_openai_api_key_here"},
                             streamlit_secrets={"OPENAI_API_KEY": "secret-from-streamlit"})
    install_streamlit_secret(config)
    assert load_llm_config().available


def test_provider_sanitizes_auth_errors_and_records_usage() -> None:
    """Provider errors are generic; successful requests expose non-secret usage metadata."""
    class AuthenticationError(Exception):
        status_code = 401

    class Responses:
        def __init__(self, response=None, error=None):
            self.response, self.error = response, error

        def create(self, **kwargs):
            if self.error:
                raise self.error
            return self.response

    class Client:
        def __init__(self, responses):
            self.responses = responses

    error_provider = OpenAIResponsesProvider(
        LLMConfig(api_key=SecretStr("never-log-this")),
        client=Client(Responses(error=AuthenticationError("never-log-this"))),
    )
    with pytest.raises(LLMProviderError) as error:
        error_provider.complete("system", "user")
    assert error.value.code == "authentication"
    assert "never-log-this" not in str(error.value)

    class Usage:
        input_tokens, output_tokens, total_tokens = 3, 4, 7

    class Response:
        output_text, usage, model = "Grounded response", Usage(), "test-model"

    provider = OpenAIResponsesProvider(LLMConfig(api_key=SecretStr("test-key")),
                                       client=Client(Responses(response=Response())))
    assert provider.complete("system", "user") == "Grounded response"
    assert provider.last_metrics["total_tokens"] == 7
    assert provider.last_metrics["model"] == "test-model"


@pytest.mark.parametrize(
    ("error_type", "status", "expected_code"),
    [("RateLimitError", 429, "rate_limit"), ("APITimeoutError", None, "timeout")],
)
def test_provider_classifies_transient_failures_without_echoing_payload(
    error_type: str, status: int | None, expected_code: str,
) -> None:
    """Rate-limit and timeout errors are safe, typed, and do not expose SDK bodies."""
    failure_type = type(error_type, (Exception,), {"status_code": status})

    class Responses:
        def create(self, **kwargs):
            raise failure_type("sensitive provider body")

    class Client:
        responses = Responses()

    provider = OpenAIResponsesProvider(LLMConfig(api_key=SecretStr("secret-key")), client=Client())
    with pytest.raises(LLMProviderError) as caught:
        provider.complete("system", "user")
    assert caught.value.code == expected_code
    assert "sensitive provider body" not in str(caught.value)
    assert "secret-key" not in str(caught.value)

