from pathlib import Path

import pytest
from pydantic import BaseModel

from underwriting.llm import (
    FakeLLM,
    LLMClient,
    LLMSchemaError,
    LLMTimeoutError,
    Pricing,
    PricingNotConfiguredError,
    TokenUsage,
    load_pricing,
)


class Out(BaseModel):
    n: int


def test_fake_satisfies_protocol() -> None:
    assert isinstance(FakeLLM(), LLMClient)


async def test_complete_returns_script_and_records_call() -> None:
    llm = FakeLLM(["hello"], usage=TokenUsage(input_tokens=7, output_tokens=3))
    result = await llm.complete(system="s", prompt="p")
    assert result.text == "hello"
    assert result.usage.total_tokens == 10
    assert llm.calls[0].system == "s" and llm.calls[0].prompt == "p"


async def test_structured_accepts_model_and_dict() -> None:
    llm = FakeLLM([Out(n=1), {"n": 2}])
    assert (await llm.structured(system="", prompt="", output_model=Out)).parsed.n == 1
    assert (await llm.structured(system="", prompt="", output_model=Out)).parsed.n == 2
    assert llm.calls[1].output_model is Out


async def test_structured_invalid_dict_raises_schema_error() -> None:
    llm = FakeLLM([{"n": "not-an-int"}])
    with pytest.raises(LLMSchemaError):
        await llm.structured(system="", prompt="", output_model=Out)


async def test_scripted_exception_is_raised() -> None:
    llm = FakeLLM([LLMTimeoutError("slow")])
    with pytest.raises(LLMTimeoutError):
        await llm.complete(system="", prompt="")


async def test_exhausted_script_fails_loudly() -> None:
    with pytest.raises(AssertionError, match="exhausted"):
        await FakeLLM().complete(system="", prompt="")


def test_token_usage_adds() -> None:
    total = TokenUsage(input_tokens=1, output_tokens=2) + TokenUsage(
        input_tokens=3, output_tokens=4
    )
    assert (total.input_tokens, total.output_tokens) == (4, 6)


def test_shipped_pricing_file_is_configured() -> None:
    pricing = load_pricing(Path("config/pricing.yaml"))
    assert pricing.model == "claude-opus-5-5-fast"
    assert pricing.configured
    assert pricing.cost(TokenUsage(input_tokens=1_000_000, output_tokens=0)) > 0


def test_unconfigured_pricing_refuses_to_compute_cost() -> None:
    with pytest.raises(PricingNotConfiguredError):
        Pricing(model="m").cost(TokenUsage(input_tokens=1, output_tokens=1))


def test_cost_calculation() -> None:
    pricing = Pricing(model="m", input_per_million_tokens=10.0, output_per_million_tokens=50.0)
    assert pricing.configured
    cost = pricing.cost(TokenUsage(input_tokens=2_000, output_tokens=1_000))
    assert cost == pytest.approx(0.07)


def test_load_pricing_from_file(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text("model: m\ninput_per_million_tokens: 1\noutput_per_million_tokens: 2\n")
    assert load_pricing(f).configured


def test_default_pricing_path_does_not_depend_on_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("UW_PRICING_PATH", raising=False)
    assert load_pricing().model == "claude-opus-5-5-fast"


def test_pricing_path_can_be_overridden_by_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "other.yaml"
    f.write_text("model: other\ninput_per_million_tokens: 1\noutput_per_million_tokens: 2\n")
    monkeypatch.setenv("UW_PRICING_PATH", str(f))
    assert load_pricing().model == "other"


async def test_fake_rejects_a_script_entry_of_the_wrong_model_type() -> None:
    class Other(BaseModel):
        n: int

    llm = FakeLLM([Other(n=1)])
    with pytest.raises(AssertionError, match="Other"):
        await llm.structured(system="", prompt="", output_model=Out)
