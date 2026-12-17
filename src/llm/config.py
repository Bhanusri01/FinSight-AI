"""Reusable, secret-safe configuration for optional Gemini and OpenAI providers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values
from pydantic import SecretStr

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDERS = {"your_openai_api_key_here", "your_gemini_api_key_here"}


class LLMConfigurationError(RuntimeError):
    """A safe, user-facing provider configuration failure."""


@dataclass(frozen=True)
class LLMConfig:
    """Resolved provider settings; secret credentials are excluded from repr."""

    # api_key remains the selected provider's key for backward compatibility.
    api_key: SecretStr | None = field(default=None, repr=False)
    key_source: str = "unconfigured"
    openai_model: str = DEFAULT_OPENAI_MODEL
    text_to_sql_model: str = DEFAULT_OPENAI_MODEL
    gemini_model: str = DEFAULT_GEMINI_MODEL
    timeout_seconds: float = 30.0
    max_retries: int = 1
    provider: str = "gemini"

    @property
    def available(self) -> bool:
        """Whether a non-placeholder credential exists for the selected provider."""
        return self.api_key is not None and bool(self.api_key.get_secret_value())

    @property
    def selected_model(self) -> str:
        """Return the provider's general purpose model."""
        return self.openai_model if self.provider == "openai" else self.gemini_model

    def public_settings(self) -> dict[str, str | int | float | bool]:
        """Return display-safe settings without any credential values."""
        return {
            "provider": self.provider,
            "available": self.available,
            "model": self.selected_model,
            "openai_model": self.openai_model,
            "text_to_sql_model": self.text_to_sql_model,
            "gemini_model": self.gemini_model,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "key_source": self.key_source if self.available else "unconfigured",
        }


def load_llm_config(*, streamlit_secrets: Mapping[str, object] | None = None,
                    environ: Mapping[str, str] | None = None,
                    dotenv_path: Path | None = None) -> LLMConfig:
    """Resolve env, Streamlit secrets, and dotenv; environment has highest priority."""
    environment = dict(os.environ if environ is None else environ)
    secrets = streamlit_secrets or {}
    env_file = Path(dotenv_path) if dotenv_path else ROOT / ".env"
    try:
        dotenv = dotenv_values(env_file) if env_file.is_file() else {}
    except (OSError, UnicodeError):
        dotenv = {}
    sources = (("environment", environment), ("streamlit_secrets", secrets), ("dotenv", dotenv))

    def setting(name: str, default: str) -> str:
        for _source, values in sources:
            value = values.get(name)
            if value is not None and str(value).strip():
                return str(value).strip()
        return default

    provider = setting("FINSIGHT_LLM_PROVIDER", "gemini").lower()
    if provider not in {"gemini", "openai"}:
        raise LLMConfigurationError("FINSIGHT_LLM_PROVIDER must be 'gemini' or 'openai'.")

    key_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    placeholder = "your_gemini_api_key_here" if provider == "gemini" else "your_openai_api_key_here"
    key: str | None = None
    key_source = "unconfigured"
    for source, values in sources:
        candidate = values.get(key_name)
        if candidate is None:
            continue
        text = str(candidate).strip()
        if not text or text == placeholder:
            continue
        if any(character.isspace() for character in text):
            raise LLMConfigurationError(f"{key_name} contains invalid whitespace.")
        key, key_source = text, source
        break

    try:
        timeout = float(setting("FINSIGHT_LLM_TIMEOUT_SECONDS",
                                setting("OPENAI_TIMEOUT_SECONDS", "30")))
    except ValueError as exc:
        raise LLMConfigurationError("FINSIGHT_LLM_TIMEOUT_SECONDS must be a positive number.") from exc
    if not 1 <= timeout <= 300:
        raise LLMConfigurationError("FINSIGHT_LLM_TIMEOUT_SECONDS must be between 1 and 300.")
    try:
        retries = int(setting("FINSIGHT_LLM_MAX_RETRIES",
                              setting("OPENAI_MAX_RETRIES", "1")))
    except ValueError as exc:
        raise LLMConfigurationError("FINSIGHT_LLM_MAX_RETRIES must be an integer from 0 to 3.") from exc
    if not 0 <= retries <= 3:
        raise LLMConfigurationError("FINSIGHT_LLM_MAX_RETRIES must be an integer from 0 to 3.")

    openai_model = setting("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
    sql_model = setting("TEXT_TO_SQL_MODEL", openai_model)
    gemini_model = setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    return LLMConfig(api_key=SecretStr(key) if key else None, key_source=key_source,
                     openai_model=openai_model, text_to_sql_model=sql_model,
                     gemini_model=gemini_model, timeout_seconds=timeout,
                     max_retries=retries, provider=provider)


def require_api_key(config: LLMConfig) -> SecretStr:
    """Return the selected provider key or raise a generic, secret-safe message."""
    if not config.available or config.api_key is None:
        key_name = "GEMINI_API_KEY" if config.provider == "gemini" else "OPENAI_API_KEY"
        raise LLMConfigurationError(
            f"{config.provider.title()} access is not configured. Set {key_name} (or select another configured provider) in the environment, local .env, or Streamlit secrets."
        )
    return config.api_key


def install_streamlit_secret(config: LLMConfig) -> None:
    """Expose a selected Streamlit key to env-based provider callers in process only."""
    if config.key_source != "streamlit_secrets" or config.api_key is None:
        return
    key_name = "GEMINI_API_KEY" if config.provider == "gemini" else "OPENAI_API_KEY"
    current_key = os.environ.get(key_name, "").strip()
    if not current_key or current_key in PLACEHOLDERS:
        os.environ[key_name] = config.api_key.get_secret_value()
    os.environ.setdefault("FINSIGHT_LLM_PROVIDER", config.provider)
    os.environ.setdefault("OPENAI_MODEL", config.openai_model)
    os.environ.setdefault("TEXT_TO_SQL_MODEL", config.text_to_sql_model)
    os.environ.setdefault("GEMINI_MODEL", config.gemini_model)
    os.environ.setdefault("FINSIGHT_LLM_TIMEOUT_SECONDS", str(config.timeout_seconds))
    os.environ.setdefault("FINSIGHT_LLM_MAX_RETRIES", str(config.max_retries))
