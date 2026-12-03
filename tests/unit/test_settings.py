import pytest

from underwriting import __version__
from underwriting.config import Settings


def test_package_has_version() -> None:
    assert __version__ == "0.1.0"


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.database_url.startswith("postgresql")
    assert settings.llm_max_attempts == 3
    assert settings.llm_timeout_seconds > 0


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UW_LLM_MAX_ATTEMPTS", "5")
    monkeypatch.setenv("UW_DATABASE_URL", "postgresql+psycopg://u:p@db:5432/x")
    settings = Settings(_env_file=None)
    assert settings.llm_max_attempts == 5
    assert settings.database_url == "postgresql+psycopg://u:p@db:5432/x"


def test_foundry_settings_default_and_secret_is_masked() -> None:
    settings = Settings(_env_file=None, foundry_api_key="super-secret")  # type: ignore[arg-type]
    assert settings.foundry_deployment == "claude-opus-5-5-fast"
    assert settings.foundry_endpoint is None
    assert "super-secret" not in repr(settings)


def test_llm_max_tokens_default() -> None:
    assert Settings(_env_file=None).llm_max_tokens == 4096
