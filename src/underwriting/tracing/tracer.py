"""Tracer: wraps one agent step, records a span locally and, when enabled, in LangSmith.

LangSmith is the primary trace UI; the local sink keeps tests and CI offline. A sink failure is
logged and never breaks the pipeline (design.md section 2, point 5).
"""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from underwriting.llm import LLMClient, StructuredResult, TextResult, TokenUsage
from underwriting.tracing.sinks import SpanSink
from underwriting.tracing.spans import SpanRecord, SpanStatus

log = logging.getLogger(__name__)


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return to_jsonable_python(value, fallback=str)


class TracingLLM:
    """Delegates to `inner` and adds each call's token usage to the active span."""

    def __init__(self, inner: LLMClient, span: "ActiveSpan") -> None:
        self._inner = inner
        self._span = span

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        result = await self._inner.complete(system=system, prompt=prompt)
        self._span.add_usage(result.usage)
        return result

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        result = await self._inner.structured(
            system=system, prompt=prompt, output_model=output_model
        )
        self._span.add_usage(result.usage)
        return result


class ActiveSpan:
    def __init__(self) -> None:
        self.output: Any | None = None
        self.usage = TokenUsage()

    def set_output(self, output: Any) -> None:
        self.output = _jsonable(output)

    def add_usage(self, usage: TokenUsage) -> None:
        self.usage = self.usage + usage

    def wrap(self, llm: LLMClient) -> TracingLLM:
        return TracingLLM(llm, self)


def _langsmith_enabled() -> bool:
    from langsmith.utils import tracing_is_enabled

    return bool(tracing_is_enabled())


class Tracer:
    def __init__(self, sink: SpanSink) -> None:
        self._sink = sink

    @asynccontextmanager
    async def span(
        self,
        case_id: UUID,
        agent_name: str,
        *,
        input: Any,
        attempt: int = 1,
        application_id: str | None = None,
    ) -> AsyncIterator[ActiveSpan]:
        if case_id is None:
            raise ValueError("case_id is required to record a span")
        active = ActiveSpan()
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        status, error = SpanStatus.OK, None
        recorded_input = _jsonable(input)
        async with AsyncExitStack() as stack:
            ls_run = None
            if _langsmith_enabled():
                from langsmith import trace as ls_trace

                ls_run = stack.enter_context(
                    ls_trace(
                        name=agent_name,
                        run_type="chain",
                        inputs={"input": recorded_input},
                        metadata={
                            "case_id": str(case_id),
                            "application_id": application_id,
                            "attempt": attempt,
                        },
                    )
                )
            try:
                yield active
            except BaseException as exc:
                status, error = SpanStatus.ERROR, f"{type(exc).__name__}: {exc}"
                raise
            finally:
                duration_ms = round((time.perf_counter() - t0) * 1000)
                if ls_run is not None:
                    ls_run.add_metadata(
                        {
                            "input_tokens": active.usage.input_tokens,
                            "output_tokens": active.usage.output_tokens,
                        }
                    )
                    ls_run.end(outputs={"output": active.output}, error=error)
                await self._record(
                    SpanRecord(
                        case_id=case_id,
                        agent_name=agent_name,
                        input=recorded_input,
                        output=active.output,
                        started_at=started_at,
                        duration_ms=duration_ms,
                        input_tokens=active.usage.input_tokens,
                        output_tokens=active.usage.output_tokens,
                        status=status,
                        attempt=attempt,
                        error=error,
                    )
                )

    async def _record(self, span: SpanRecord) -> None:
        try:
            await self._sink.write(span)
        except Exception:
            log.exception("failed to write trace span for case %s", span.case_id)
