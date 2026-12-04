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


def test_fallback_settings_defaults_and_secret_is_masked() -> None:
    settings = Settings(_env_file=None, openai_api_key="sk-secret")  # type: ignore[arg-type]
    assert settings.fallback_enabled is True
    assert settings.fallback_model is None  # the owner picks the model; never guessed
    assert settings.fallback_failure_threshold == 3
    assert settings.fallback_cooldown_seconds == 60.0
    assert "sk-secret" not in repr(settings)


def test_fallback_is_active_only_with_key_and_model_and_enabled() -> None:
    assert Settings(_env_file=None).fallback_active is False
    keyed = Settings(_env_file=None, openai_api_key="k")  # type: ignore[arg-type]
    assert keyed.fallback_active is False  # no model chosen
    ready = Settings(_env_file=None, openai_api_key="k", fallback_model="m")  # type: ignore[arg-type]
    assert ready.fallback_active is True
    off = Settings(
        _env_file=None,
        openai_api_key="k",  # type: ignore[arg-type]
        fallback_model="m",
        fallback_enabled=False,
    )
    assert off.fallback_active is False
