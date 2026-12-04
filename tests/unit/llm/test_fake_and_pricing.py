from pathlib import Path

import pytest
from pydantic import BaseModel

from underwriting.llm import (
    FakeLLM,
    LLMClient,
    LLMSchemaError,
    LLMTimeoutError,
    OutageLLM,
    Pricing,
    PricingNotConfiguredError,
    TokenUsage,
    load_pricing,
)
from underwriting.llm.pricing import PricingTable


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


def test_shipped_pricing_file_prices_the_foundry_deployment() -> None:
    table = load_pricing(Path("config/pricing.yaml"))
    assert table.default_model == "claude-opus-5-5-fast"
    price = table.for_model("claude-opus-5-5-fast")
    assert price.configured
    assert price.cost(TokenUsage(input_tokens=1_000_000, output_tokens=0)) > 0


def test_unconfigured_pricing_refuses_to_compute_cost() -> None:
    with pytest.raises(PricingNotConfiguredError):
        Pricing(model="m").cost(TokenUsage(input_tokens=1, output_tokens=1))


def test_cost_calculation() -> None:
    pricing = Pricing(model="m", input_per_million_tokens=10.0, output_per_million_tokens=50.0)
    assert pricing.configured
    cost = pricing.cost(TokenUsage(input_tokens=2_000, output_tokens=1_000))
    assert cost == pytest.approx(0.07)


_TWO_MODELS = """
currency: USD
default_model: m
models:
  m:
    input_per_million_tokens: 1
    output_per_million_tokens: 2
  fb:
    input_per_million_tokens: null
    output_per_million_tokens: null
"""


def test_load_pricing_from_file_is_per_model(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(_TWO_MODELS)
    table = load_pricing(f)
    assert isinstance(table, PricingTable)
    assert table.for_model("m").configured
    assert table.for_model("m").model == "m"
    assert table.for_model(None).model == "m"  # spans from before per-model pricing: default


def test_unknown_model_has_no_price_and_says_which(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(_TWO_MODELS)
    with pytest.raises(PricingNotConfiguredError, match="other-model"):
        load_pricing(f).for_model("other-model")


def test_model_listed_without_prices_is_not_configured(tmp_path: Path) -> None:
    f = tmp_path / "p.yaml"
    f.write_text(_TWO_MODELS)
    with pytest.raises(PricingNotConfiguredError, match="fb"):
        load_pricing(f).for_model("fb")


def test_default_pricing_path_does_not_depend_on_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("UW_PRICING_PATH", raising=False)
    assert load_pricing().default_model == "claude-opus-5-5-fast"


def test_pricing_path_can_be_overridden_by_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "other.yaml"
    f.write_text(
        "default_model: other\nmodels:\n  other:\n"
        "    input_per_million_tokens: 1\n    output_per_million_tokens: 2\n"
    )
    monkeypatch.setenv("UW_PRICING_PATH", str(f))
    assert load_pricing().default_model == "other"


async def test_fake_rejects_a_script_entry_of_the_wrong_model_type() -> None:
    class Other(BaseModel):
        n: int

    llm = FakeLLM([Other(n=1)])
    with pytest.raises(AssertionError, match="Other"):
        await llm.structured(system="", prompt="", output_model=Out)


async def test_outage_llm_times_out_on_every_call_like_a_provider_outage() -> None:
    down = OutageLLM()
    assert isinstance(down, LLMClient)
    with pytest.raises(LLMTimeoutError) as info:
        await down.complete(system="", prompt="")
    assert info.value.retryable is True
    with pytest.raises(LLMTimeoutError, match="simulated"):
        await down.structured(system="", prompt="", output_model=Out)
