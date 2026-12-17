"""OpenAI SDK adapters with bounded requests, sanitized errors and usage telemetry."""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import SecretStr

from src.llm.config import (LLMConfig, LLMConfigurationError, load_llm_config,
                            require_api_key)


class LLMProviderError(RuntimeError):
    """A provider failure whose message is safe to display and record."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _safe_provider_error(error: Exception, provider: str = "openai") -> LLMProviderError:
    """Map SDK failures to generic messages without including provider response bodies."""
    name = type(error).__name__
    status = getattr(error, "status_code", None)
    if name in {"AuthenticationError", "PermissionDeniedError"} or status in {401, 403}:
        return LLMProviderError("authentication", f"{provider.title()} authentication failed. Check the configured API key and account access.")
    if name == "RateLimitError" or status == 429:
        message = "Gemini quota exceeded. Wait for the free-tier quota window to reset before trying again." if provider == "gemini" else "OpenAI rate limit reached. Wait briefly before trying again."
        return LLMProviderError("quota_exceeded" if provider == "gemini" else "rate_limit", message)
    if name in {"APITimeoutError", "TimeoutError"}:
        return LLMProviderError("timeout", f"The {provider.title()} request timed out.")
    if name in {"APIConnectionError", "ServiceUnavailableError", "InternalServerError"} or (
        isinstance(status, int) and status >= 500
    ):
        return LLMProviderError("unavailable", f"The {provider.title()} service is temporarily unavailable.")
    if name in {"BadRequestError", "UnprocessableEntityError"} or status == 400:
        return LLMProviderError("invalid_request", f"{provider.title()} rejected the request format or configured model.")
    return LLMProviderError("request_failed", f"The {provider.title()} request failed. Check provider configuration and try again.")


def _usage_metrics(response: Any, model: str, started: float) -> dict[str, Any]:
    """Extract non-sensitive latency/model/token usage when the SDK supplies it."""
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if input_tokens is None:
        input_tokens = getattr(usage, "prompt_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    if total is None and input_tokens is not None and output_tokens is not None:
        total = int(input_tokens) + int(output_tokens)
    return {
        "model": getattr(response, "model", None) or model,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total,
    }


def _openai_client(config: LLMConfig) -> Any:
    key: SecretStr = require_api_key(config)
    try:
        from openai import OpenAI
        return OpenAI(api_key=key.get_secret_value(), timeout=config.timeout_seconds,
                      max_retries=config.max_retries)
    except LLMProviderError:
        raise
    except Exception:
        raise LLMProviderError("client_configuration", "The OpenAI client could not be initialized.") from None


def _gemini_client(config: LLMConfig) -> Any:
    """Create the official Gemini client with a timeout and no automatic retries."""
    key: SecretStr = require_api_key(config)
    try:
        from google import genai
        from google.genai import types

        options = types.HttpOptions(
            timeout=int(config.timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        return genai.Client(api_key=key.get_secret_value(), http_options=options)
    except LLMProviderError:
        raise
    except Exception:
        raise LLMProviderError("client_configuration", "The Gemini client could not be initialized. Install google-genai and check provider settings.") from None


def _gemini_error(error: Exception) -> LLMProviderError:
    """Classify Gemini SDK errors without exposing API response bodies or credentials."""
    name = type(error).__name__.lower()
    status = getattr(error, "code", getattr(error, "status_code", None))
    detail = str(getattr(error, "message", "")).lower()
    invalid_key_message = "api key" in detail and any(
        marker in detail for marker in ("invalid", "not valid", "bad key")
    )
    if status in {401, 403} or "unauthenticated" in detail or invalid_key_message:
        return LLMProviderError("authentication", "Gemini authentication failed. Check the configured API key and account access.")
    if status == 429 or "quota" in detail or "resource_exhausted" in name:
        return LLMProviderError("quota_exceeded", "Gemini quota exceeded or rate limit reached. Wait for the quota window to reset before trying again.")
    if "timeout" in name or "deadline" in name or status == 408:
        return LLMProviderError("timeout", "The Gemini request timed out.")
    if any(marker in name for marker in ("connect", "connection", "network", "transport")):
        return LLMProviderError("unavailable", "The Gemini service could not be reached.")
    if isinstance(status, int) and status >= 500:
        return LLMProviderError("unavailable", "The Gemini service is temporarily unavailable.")
    if status == 400:
        return LLMProviderError("invalid_request", "Gemini rejected the request or configured model.")
    return LLMProviderError("request_failed", "The Gemini request failed. Check provider configuration and try again.")


def _gemini_usage(response: Any, model: str, started: float) -> dict[str, Any]:
    """Extract token usage from Gemini usage metadata when provided."""
    usage = getattr(response, "usage_metadata", None)
    input_tokens = getattr(usage, "prompt_token_count", None)
    output_tokens = getattr(usage, "candidates_token_count", None)
    total = getattr(usage, "total_token_count", None)
    return {"provider": "gemini", "model": getattr(response, "model_version", None) or model,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "total_tokens": total}


class GeminiTextProvider:
    """Official Gemini adapter for plain text generation and existing .complete interface."""

    def __init__(self, config: LLMConfig | None = None, *, client: Any | None = None,
                 model: str | None = None, max_output_tokens: int = 1200) -> None:
        self.config = config or load_llm_config()
        if self.config.provider != "gemini":
            raise LLMConfigurationError("GeminiTextProvider requires FINSIGHT_LLM_PROVIDER=gemini.")
        require_api_key(self.config)
        self.client = client if client is not None else _gemini_client(self.config)
        self.model = model or self.config.gemini_model
        self.max_output_tokens = max_output_tokens
        self.last_metrics: dict[str, Any] = {}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a bounded text response using system instructions and user content."""
        started = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=user_prompt,
                config={"system_instruction": system_prompt,
                        "max_output_tokens": self.max_output_tokens, "temperature": 0.2},
            )
        except LLMProviderError:
            raise
        except Exception as exc:
            raise _gemini_error(exc) from None
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("malformed_response", "Gemini returned an empty or malformed answer.")
        self.last_metrics = _gemini_usage(response, self.model, started)
        return text.strip()


class GeminiJSONProvider(GeminiTextProvider):
    """Gemini adapter for the existing structured SQL and routing interfaces."""

    def complete_json(self, system_prompt: str, user_prompt: str, *,
                      response_schema: dict[str, Any] | None = None) -> str:
        """Request bounded JSON MIME output, optionally constrained by a JSON schema."""
        started = time.perf_counter()
        generation_config: dict[str, Any] = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "max_output_tokens": 1000,
            "temperature": 0,
        }
        if response_schema is not None:
            generation_config["response_schema"] = response_schema
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=user_prompt,
                config=generation_config,
            )
        except Exception as exc:
            raise _gemini_error(exc) from None
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("malformed_response", "Gemini returned an empty or malformed JSON response.")
        try:
            json.loads(text)
        except (json.JSONDecodeError, TypeError):
            raise LLMProviderError("malformed_response", "Gemini returned invalid JSON output.") from None
        self.last_metrics = _gemini_usage(response, self.model, started)
        return text.strip()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Match the existing SQL provider method."""
        return self.complete_json(system_prompt, user_prompt)


def create_text_provider(config: LLMConfig | None = None, *, json_mode: bool = False,
                         client: Any | None = None, model: str | None = None) -> Any:
    """Build the selected provider behind a shared complete/complete_json interface."""
    settings = config or load_llm_config()
    selected_model = model or settings.selected_model
    if settings.provider == "gemini":
        adapter_type = GeminiJSONProvider if json_mode else GeminiTextProvider
        return adapter_type(settings, client=client, model=selected_model)
    adapter_type = OpenAIJSONChatProvider if json_mode else OpenAIResponsesProvider
    return adapter_type(settings, client=client, model=selected_model)


class OpenAIResponsesProvider:
    """Responses API adapter implementing the RAG ChatProvider contract."""

    def __init__(self, config: LLMConfig | None = None, *, client: Any | None = None,
                 model: str | None = None) -> None:
        self.config = config or load_llm_config()
        require_api_key(self.config)
        self.client = client if client is not None else _openai_client(self.config)
        self.model = model or self.config.openai_model
        self.last_metrics: dict[str, Any] = {}

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Generate text with the configured request timeout and sanitized errors."""
        started = time.perf_counter()
        try:
            response = self.client.responses.create(
                model=self.model, instructions=system_prompt, input=user_prompt,
                max_output_tokens=1600,
            )
        except Exception as exc:
            raise _safe_provider_error(exc) from None
        text = getattr(response, "output_text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMProviderError("malformed_response", "OpenAI returned an empty or malformed answer.")
        self.last_metrics = _usage_metrics(response, self.model, started)
        return text.strip()


class OpenAIJSONChatProvider:
    """Chat Completions adapter for structured SQL and router JSON outputs."""

    def __init__(self, config: LLMConfig | None = None, *, client: Any | None = None,
                 model: str | None = None) -> None:
        self.config = config or load_llm_config()
        require_api_key(self.config)
        self.client = client if client is not None else _openai_client(self.config)
        self.model = model or self.config.openai_model
        self.last_metrics: dict[str, Any] = {}

    def complete_json(self, system_prompt: str, user_prompt: str) -> str:
        """Return a JSON-mode response, validating that the provider returned text."""
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_prompt}],
                response_format={"type": "json_object"},
                temperature=0,
                max_completion_tokens=1200,
            )
        except Exception as exc:
            raise _safe_provider_error(exc) from None
        choices = getattr(response, "choices", None)
        content = choices[0].message.content if choices else None
        if not isinstance(content, str) or not content.strip():
            raise LLMProviderError("malformed_response", "OpenAI returned an empty or malformed JSON response.")
        self.last_metrics = _usage_metrics(response, self.model, started)
        return content.strip()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Provide the existing SQLProvider method name."""
        return self.complete_json(system_prompt, user_prompt)
