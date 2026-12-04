import pytest
from pydantic import SecretStr

from underwriting.config import Settings
from underwriting.llm import (
    FallbackLLMClient,
    FoundryLLMClient,
    LLMClient,
    LLMError,
    OpenAILLMClient,
)
from underwriting.llm.factory import build_llm

_FOUNDRY = {
    "foundry_endpoint": "https://example.services.ai.azure.com/anthropic",
    "foundry_api_key": SecretStr("k"),
}


def test_without_openai_key_only_foundry_is_built() -> None:
    llm = build_llm(Settings(_env_file=None, **_FOUNDRY))  # type: ignore[arg-type]
    assert isinstance(llm, FoundryLLMClient)


def test_with_key_and_model_builds_the_composite() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr("sk"),
        fallback_model="fb-model",
        **_FOUNDRY,  # type: ignore[arg-type]
    )
    llm = build_llm(settings)
    assert isinstance(llm, FallbackLLMClient)
    assert isinstance(llm, LLMClient)


def test_disabled_flag_wins_over_a_present_key() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr("sk"),
        fallback_model="fb-model",
        fallback_enabled=False,
        **_FOUNDRY,  # type: ignore[arg-type]
    )
    assert isinstance(build_llm(settings), FoundryLLMClient)


def test_key_without_model_fails_loudly_instead_of_silently_skipping() -> None:
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk"), **_FOUNDRY)  # type: ignore[arg-type]
    with pytest.raises(LLMError, match="UW_FALLBACK_MODEL"):
        build_llm(settings)


def test_openai_from_settings_requires_key_and_model() -> None:
    with pytest.raises(LLMError, match="UW_OPENAI_API_KEY"):
        OpenAILLMClient.from_settings(Settings(_env_file=None))
    with pytest.raises(LLMError, match="UW_FALLBACK_MODEL"):
        OpenAILLMClient.from_settings(Settings(_env_file=None, openai_api_key=SecretStr("sk")))


def test_openai_from_settings_builds_client_with_max_tokens() -> None:
    settings = Settings(
        _env_file=None,
        openai_api_key=SecretStr("sk"),
        fallback_model="fb-model",
        llm_max_tokens=321,
    )
    client = OpenAILLMClient.from_settings(settings)
    assert isinstance(client, LLMClient)
    assert client._max_tokens == 321


def test_reasoning_effort_setting_defaults_to_unset_and_reaches_the_client() -> None:
    base = {"openai_api_key": SecretStr("sk"), "fallback_model": "fb-model"}
    assert Settings(_env_file=None, **base).fallback_reasoning_effort is None  # type: ignore[arg-type]
    tuned = Settings(_env_file=None, fallback_reasoning_effort="none", **base)  # type: ignore[arg-type]
    assert tuned.fallback_reasoning_effort == "none"
    assert OpenAILLMClient.from_settings(tuned)._reasoning_effort == "none"
