"""Application settings, read from UW_* environment variables or a local .env file."""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="UW_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://underwriting:underwriting@localhost:5432/underwriting"
    llm_max_attempts: int = 3
    llm_timeout_seconds: float = 60.0
    llm_max_tokens: int = 4096
    pricing_path: Path | None = None
    foundry_endpoint: str | None = None
    foundry_api_key: SecretStr | None = None
    foundry_deployment: str = "claude-opus-5-5-fast"
    # Fallback provider (OpenAI). Off unless a key AND a model are set; the owner picks the model.
    openai_api_key: SecretStr | None = None
    fallback_model: str | None = None
    fallback_enabled: bool = True
    fallback_failure_threshold: int = 3
    fallback_cooldown_seconds: float = 60.0
    # Demo web UI logins (no defaults on purpose: the app will not start without them).
    session_secret: SecretStr | None = None
    applicant_password: SecretStr | None = None
    underwriter_password: SecretStr | None = None
    session_ttl_seconds: int = 8 * 3600
    cookie_secure: bool = False

    @property
    def fallback_active(self) -> bool:
        return (
            self.fallback_enabled and self.openai_api_key is not None and bool(self.fallback_model)
        )


def export_langsmith_env(env_file: Path = Path(".env")) -> None:
    """Export `LANGSMITH_*` lines of `env_file` into the process environment.

    `Settings` reads `.env` for `UW_*` only, but the LangSmith library looks at real environment
    variables. Only `LANGSMITH_*` is exported (no other secret leaks into child processes) and a
    value already in the environment wins. A missing file is fine.
    """
    if not env_file.is_file():
        return
    for name, value in dotenv_values(env_file).items():
        if name.startswith("LANGSMITH_") and value is not None:
            os.environ.setdefault(name, value)
