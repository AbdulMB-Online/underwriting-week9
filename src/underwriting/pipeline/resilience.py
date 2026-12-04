"""Retry policy and fault injection for the pipeline nodes (design.md section 6).

A node is retried only for errors known to be transient; every other failure escalates at once.
Backoff is exponential and its sleep is injectable, so tests never wait.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from underwriting.llm.errors import LLMError

type Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    sleep: Sleep = asyncio.sleep

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    def delay_before(self, attempt: int) -> float:
        """Backoff before `attempt` (2 = first retry): base, 2*base, 4*base, ..."""
        return float(self.base_delay_s * 2 ** (attempt - 2))

    @staticmethod
    def is_retryable(exc: Exception) -> bool:
        """Timeouts, rate limits, 5xx and malformed model output are worth another attempt.

        Vendor HTTP errors never reach here: `VendorClients` retries transport errors and 5xx
        itself and returns FAILED instead of raising, so only model-call errors need a rule.
        """
        if isinstance(exc, LLMError):
            return exc.retryable
        return isinstance(exc, TimeoutError)


@dataclass
class _Fault:
    error: Exception
    remaining: int


@dataclass
class FaultInjector:
    """Makes a chosen agent fail on a chosen application, a set number of times.

    Checked inside each attempt's span, so an injected failure shows up in the trace exactly
    like a real one.
    """

    _faults: dict[tuple[str, str], _Fault] = field(default_factory=dict)

    def fail(self, agent: str, *, application_id: str, error: Exception, times: int) -> None:
        self._faults[(agent, application_id)] = _Fault(error, times)

    def check(self, agent: str, application_id: str) -> None:
        fault = self._faults.get((agent, application_id))
        if fault is not None and fault.remaining > 0:
            fault.remaining -= 1
            raise fault.error
