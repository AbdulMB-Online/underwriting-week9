"""Composite LLMClient: primary with failover to a secondary and a circuit breaker.

Fails over only on provider-outage errors (`LLMTransientError`, which includes timeouts).
Schema, truncation, auth and bad-request errors are about our prompt or schema, not about the
primary being down, so they propagate unchanged. If the secondary also fails, its error is
raised and the existing retry-then-escalate policy applies.

Circuit breaker: after `failure_threshold` consecutive primary outages the primary is skipped
for `cooldown_seconds`, so a long outage does not add a full primary timeout to every call.
After the cooldown one probe call goes to the primary (half-open); success closes the
breaker, failure re-opens it for another cooldown.
"""

import time
from collections.abc import Awaitable, Callable
from typing import Any, cast

from pydantic import BaseModel

from underwriting.llm.client import LLMClient, StructuredResult, TextResult
from underwriting.llm.errors import LLMError, LLMTransientError


class FallbackLLMClient:
    def __init__(
        self,
        primary: LLMClient,
        secondary: LLMClient,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._primary = primary
        self._secondary = secondary
        self._threshold = failure_threshold
        self._cooldown = cooldown_seconds
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    def _primary_allowed(self) -> bool:
        if self._opened_at is None:
            return True
        if self._clock() - self._opened_at < self._cooldown:
            return False
        # Half-open: let this call probe the primary. Re-arming the timer makes concurrent
        # calls skip the primary until the probe has reported back.
        self._opened_at = self._clock()
        return True

    def _record_failure(self) -> None:
        self._failures += 1
        if self._opened_at is not None or self._failures >= self._threshold:
            self._opened_at = self._clock()

    def _record_success(self) -> None:
        self._failures = 0
        self._opened_at = None

    async def _call[R: TextResult | StructuredResult[Any]](
        self,
        on_primary: Callable[[LLMClient], Awaitable[R]],
    ) -> R:
        if self._primary_allowed():
            try:
                result = await on_primary(self._primary)
            except LLMTransientError:
                self._record_failure()
            except LLMError:
                # The primary answered, just not usably: it is up, so close the breaker.
                self._record_success()
                raise
            else:
                self._record_success()
                return result
        try:
            answer = await on_primary(self._secondary)
        except LLMError as exc:
            exc.fallback = True
            raise
        return cast(R, answer.model_copy(update={"fallback": True}))

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        return await self._call(lambda llm: llm.complete(system=system, prompt=prompt))

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        return await self._call(
            lambda llm: llm.structured(system=system, prompt=prompt, output_model=output_model)
        )
