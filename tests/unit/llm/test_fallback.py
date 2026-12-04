from typing import Any

import pytest
from pydantic import BaseModel

from underwriting.llm import (
    LLMClient,
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedError,
    StructuredResult,
    TextResult,
    TokenUsage,
)
from underwriting.llm.fallback import FallbackLLMClient


class Out(BaseModel):
    n: int


class ScriptedLLM:
    """Raises the scripted error (if any) on every call; otherwise answers as `model`."""

    def __init__(self, model: str, error: Exception | None = None) -> None:
        self.model = model
        self.error = error
        self.calls = 0

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return TextResult(text="ok", usage=TokenUsage(), model=self.model)

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return StructuredResult(
            parsed=output_model.model_validate({"n": 1}), usage=TokenUsage(), model=self.model
        )


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _fb(
    primary: ScriptedLLM, secondary: ScriptedLLM, clock: Clock | None = None, **kw: Any
) -> FallbackLLMClient:
    return FallbackLLMClient(primary, secondary, clock=clock or Clock(), **kw)


def test_satisfies_protocol() -> None:
    assert isinstance(_fb(ScriptedLLM("p"), ScriptedLLM("s")), LLMClient)


async def test_primary_result_is_returned_and_secondary_never_called() -> None:
    primary, secondary = ScriptedLLM("p"), ScriptedLLM("s")
    result = await _fb(primary, secondary).complete(system="", prompt="")
    assert result.model == "p"
    assert secondary.calls == 0


@pytest.mark.parametrize("error", [LLMTransientError("503"), LLMTimeoutError("slow")])
async def test_fails_over_on_provider_outage(error: Exception) -> None:
    primary, secondary = ScriptedLLM("p", error), ScriptedLLM("s")
    fb = _fb(primary, secondary)
    assert (await fb.complete(system="", prompt="")).model == "s"
    structured = await fb.structured(system="", prompt="", output_model=Out)
    assert structured.model == "s"


@pytest.mark.parametrize(
    "error",
    [LLMSchemaError("bad"), LLMTruncatedError("cut"), LLMError("401 auth")],
)
async def test_does_not_fail_over_on_prompt_or_auth_errors(error: Exception) -> None:
    primary, secondary = ScriptedLLM("p", error), ScriptedLLM("s")
    with pytest.raises(type(error)):
        await _fb(primary, secondary).structured(system="", prompt="", output_model=Out)
    assert secondary.calls == 0


async def test_both_failing_raises_the_secondary_error() -> None:
    primary = ScriptedLLM("p", LLMTransientError("primary down"))
    secondary = ScriptedLLM("s", LLMTimeoutError("secondary slow"))
    with pytest.raises(LLMTimeoutError, match="secondary slow"):
        await _fb(primary, secondary).complete(system="", prompt="")


async def test_circuit_opens_after_n_consecutive_failures_then_skips_primary() -> None:
    primary, secondary = ScriptedLLM("p", LLMTimeoutError("x")), ScriptedLLM("s")
    fb = _fb(primary, secondary, failure_threshold=3)
    for _ in range(3):
        await fb.complete(system="", prompt="")
    assert primary.calls == 3
    await fb.complete(system="", prompt="")
    assert primary.calls == 3  # open: primary skipped
    assert secondary.calls == 4


async def test_success_resets_the_consecutive_failure_count() -> None:
    primary, secondary = ScriptedLLM("p"), ScriptedLLM("s")
    fb = _fb(primary, secondary, failure_threshold=2)
    primary.error = LLMTransientError("blip")
    await fb.complete(system="", prompt="")
    primary.error = None
    await fb.complete(system="", prompt="")
    primary.error = LLMTransientError("blip")
    await fb.complete(system="", prompt="")  # 1 failure since the success: still closed
    await fb.complete(system="", prompt="")  # 2nd: opens
    calls = primary.calls
    await fb.complete(system="", prompt="")
    assert primary.calls == calls


async def test_half_open_probe_after_cooldown_closes_on_success() -> None:
    clock = Clock()
    primary, secondary = ScriptedLLM("p", LLMTimeoutError("x")), ScriptedLLM("s")
    fb = _fb(primary, secondary, clock, failure_threshold=1, cooldown_seconds=60)
    await fb.complete(system="", prompt="")  # opens
    clock.now += 59
    await fb.complete(system="", prompt="")
    assert primary.calls == 1  # still cooling down
    clock.now += 2
    primary.error = None
    assert (await fb.complete(system="", prompt="")).model == "p"  # probe succeeds
    assert primary.calls == 2
    assert (await fb.complete(system="", prompt="")).model == "p"  # closed again


async def test_failed_probe_reopens_for_another_cooldown() -> None:
    clock = Clock()
    primary, secondary = ScriptedLLM("p", LLMTimeoutError("x")), ScriptedLLM("s")
    fb = _fb(primary, secondary, clock, failure_threshold=1, cooldown_seconds=60)
    await fb.complete(system="", prompt="")  # opens
    clock.now += 61
    await fb.complete(system="", prompt="")  # probe fails, served by secondary
    assert primary.calls == 2
    clock.now += 30
    await fb.complete(system="", prompt="")
    assert primary.calls == 2  # reopened: still skipped


async def test_results_say_whether_the_fallback_answered() -> None:
    healthy = _fb(ScriptedLLM("p"), ScriptedLLM("s"))
    assert (await healthy.complete(system="", prompt="")).fallback is False
    assert (await healthy.structured(system="", prompt="", output_model=Out)).fallback is False

    down = _fb(ScriptedLLM("p", LLMTimeoutError("x")), ScriptedLLM("s"))
    assert (await down.complete(system="", prompt="")).fallback is True
    assert (await down.structured(system="", prompt="", output_model=Out)).fallback is True


async def test_open_breaker_results_are_marked_as_fallback_too() -> None:
    fb = _fb(ScriptedLLM("p", LLMTimeoutError("x")), ScriptedLLM("s"), failure_threshold=1)
    await fb.complete(system="", prompt="")  # opens
    assert (await fb.complete(system="", prompt="")).fallback is True  # primary skipped


async def test_an_error_raised_by_the_secondary_is_marked_as_a_fallback_error() -> None:
    primary = ScriptedLLM("p", LLMTransientError("down"))
    secondary = ScriptedLLM("s", LLMSchemaError("bad json"))
    with pytest.raises(LLMSchemaError) as info:
        await _fb(primary, secondary).structured(system="", prompt="", output_model=Out)
    assert info.value.fallback is True


async def test_an_error_raised_by_a_healthy_primary_is_not_marked_as_a_fallback_error() -> None:
    primary = ScriptedLLM("p", LLMSchemaError("bad json"))
    with pytest.raises(LLMSchemaError) as info:
        await _fb(primary, ScriptedLLM("s")).structured(system="", prompt="", output_model=Out)
    assert info.value.fallback is False


async def test_a_probe_answered_with_a_non_outage_error_closes_the_breaker() -> None:
    clock = Clock()
    primary, secondary = ScriptedLLM("p", LLMTimeoutError("x")), ScriptedLLM("s")
    fb = _fb(primary, secondary, clock, failure_threshold=1, cooldown_seconds=60)
    await fb.complete(system="", prompt="")  # opens
    clock.now += 61
    primary.error = LLMSchemaError("bad json")  # the primary is back, but this answer is unusable
    with pytest.raises(LLMSchemaError):
        await fb.complete(system="", prompt="")  # the probe
    primary.error = None
    await fb.complete(system="", prompt="")
    assert primary.calls == 3  # the primary was tried again at once: the breaker is closed
    assert secondary.calls == 1


async def test_an_outage_error_does_not_count_as_consecutive_across_a_non_outage_answer() -> None:
    primary, secondary = ScriptedLLM("p", LLMTransientError("x")), ScriptedLLM("s")
    fb = _fb(primary, secondary, failure_threshold=2)
    await fb.complete(system="", prompt="")  # failure 1
    primary.error = LLMSchemaError("bad json")  # the primary answers, though unusably
    with pytest.raises(LLMSchemaError):
        await fb.complete(system="", prompt="")
    primary.error = LLMTransientError("x")
    await fb.complete(system="", prompt="")  # failure 1 again, not 2
    primary.error = None
    await fb.complete(system="", prompt="")
    assert primary.calls == 4  # the breaker never opened
