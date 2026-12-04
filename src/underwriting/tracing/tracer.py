"""Tracer: wraps one agent step, records a span locally and, when enabled, in LangSmith.

LangSmith is the primary trace UI; the local sink keeps tests and CI offline. A sink failure is
logged and never breaks the pipeline (design.md section 2, point 5).
"""

import asyncio
import logging
import sys
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from underwriting.llm import LLMClient, StructuredResult, TextResult, TokenUsage
from underwriting.tracing.sinks import SpanSink
from underwriting.tracing.spans import SpanRecord, SpanStatus

log = logging.getLogger(__name__)

_MAX_ERROR_CHARS = 500  # exception text can embed applicant data; keep it short


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return to_jsonable_python(value, fallback=str)


@contextmanager
def _llm_run(system: str, prompt: str) -> Iterator[Callable[[Any, Any], None]]:
    """A LangSmith `llm` run around one model call, so its token and cost columns fill.

    Yields `record(result, output)`; the run ends (with the error, if the call raised) when the
    block exits. LangSmith trouble is logged and never reaches the pipeline.
    """
    cm: Any = None
    run: Any = None
    try:
        if _langsmith_enabled():
            from langsmith import trace as ls_trace

            cm = ls_trace(
                name="llm_call", run_type="llm", inputs={"system": system, "prompt": prompt}
            )
            run = cm.__enter__()
    except Exception:
        log.exception("LangSmith llm run could not be started")
        cm = run = None

    def record(result: TextResult | StructuredResult[Any], output: Any) -> None:
        if run is None:
            return
        try:
            usage = result.usage
            run.add_metadata({"ls_provider": "anthropic", "ls_model_name": result.model})
            run.add_outputs(
                {
                    "output": _jsonable(output),
                    "usage_metadata": {
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "total_tokens": usage.total_tokens,
                    },
                }
            )
        except Exception:
            log.exception("LangSmith llm run could not be updated")

    exc_info: tuple[Any, Any, Any] = (None, None, None)
    try:
        yield record
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        if cm is not None:
            try:
                cm.__exit__(*exc_info)
            except Exception:
                log.exception("LangSmith llm run could not be ended")


class TracingLLM:
    """Delegates to `inner`, adds each call's token usage to the active span and reports the
    call to LangSmith as an `llm` run."""

    def __init__(self, inner: LLMClient, span: "ActiveSpan") -> None:
        self._inner = inner
        self._span = span

    async def complete(self, *, system: str, prompt: str) -> TextResult:
        with _llm_run(system, prompt) as record:
            try:
                result = await self._inner.complete(system=system, prompt=prompt)
            except Exception as exc:
                self._span.add_error_usage(exc)
                raise
            record(result, result.text)
        self._span.add_answer(result)
        return result

    async def structured[T: BaseModel](
        self, *, system: str, prompt: str, output_model: type[T]
    ) -> StructuredResult[T]:
        with _llm_run(system, prompt) as record:
            try:
                result = await self._inner.structured(
                    system=system, prompt=prompt, output_model=output_model
                )
            except Exception as exc:
                self._span.add_error_usage(exc)
                raise
            record(result, result.parsed)
        self._span.add_answer(result)
        return result


class ActiveSpan:
    def __init__(self) -> None:
        self.output: Any | None = None
        self.usage = TokenUsage()
        self.model: str | None = None  # the model that answered last
        self.fallback_models: set[str] = set()

    def add_answer(self, result: TextResult | StructuredResult[Any]) -> None:
        self.add_usage(result.usage)
        self.model = result.model
        if result.fallback:
            self.fallback_models.add(result.model)

    @property
    def used_fallback(self) -> bool:
        return bool(self.fallback_models)

    def set_output(self, output: Any) -> None:
        self.output = _jsonable(output)

    def add_usage(self, usage: TokenUsage) -> None:
        self.usage = self.usage + usage

    def add_error_usage(self, exc: Exception) -> None:
        """Count tokens a failed call still spent (e.g. output that failed validation)."""
        usage = getattr(exc, "usage", None)
        if isinstance(usage, TokenUsage):
            self.add_usage(usage)
            model = getattr(exc, "model", None)
            if model:
                self.model = model
                if getattr(exc, "fallback", False):
                    self.fallback_models.add(model)

    def wrap(self, llm: LLMClient) -> TracingLLM:
        return TracingLLM(llm, self)


def _langsmith_enabled() -> bool:
    from langsmith.utils import tracing_is_enabled

    return bool(tracing_is_enabled())


def _error_text(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    return text if len(text) <= _MAX_ERROR_CHARS else text[: _MAX_ERROR_CHARS - 1] + "…"


class Tracer:
    def __init__(self, sink: SpanSink) -> None:
        self._sink = sink
        self._pending: set[asyncio.Task[None]] = set()

    @asynccontextmanager
    async def span(
        self,
        case_id: UUID,
        agent_name: str,
        *,
        input: Any,
        attempt: int = 1,
        application_id: str | None = None,
    ) -> AsyncGenerator[ActiveSpan]:
        if not isinstance(case_id, UUID):
            raise ValueError(f"case_id must be a UUID (not an application_id), got {case_id!r}")
        active = ActiveSpan()
        started_at = datetime.now(UTC)
        t0 = time.perf_counter()
        status, error = SpanStatus.OK, None
        recorded_input = _jsonable(input)
        ls_cm, ls_run = self._open_langsmith(
            agent_name, recorded_input, case_id, application_id, attempt
        )
        try:
            yield active
        except asyncio.CancelledError:
            status, error = SpanStatus.ERROR, "CancelledError: step was cancelled"
            raise
        except Exception as exc:
            status, error = SpanStatus.ERROR, _error_text(exc)
            raise
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            self._close_langsmith(ls_cm, ls_run, active, sys.exc_info())
            await self._record(
                case_id=case_id,
                agent_name=agent_name,
                input=recorded_input,
                active=active,
                started_at=started_at,
                duration_ms=duration_ms,
                status=status,
                attempt=attempt,
                error=error,
            )

    @staticmethod
    def _open_langsmith(
        agent_name: str,
        recorded_input: Any,
        case_id: UUID,
        application_id: str | None,
        attempt: int,
    ) -> tuple[Any, Any]:
        """Enter a LangSmith run; any failure disables LangSmith for this step only."""
        try:
            if not _langsmith_enabled():
                return None, None
            from langsmith import trace as ls_trace

            cm = ls_trace(
                name=agent_name,
                run_type="chain",
                inputs={"input": recorded_input},
                metadata={
                    "case_id": str(case_id),
                    "application_id": application_id,
                    "attempt": attempt,
                },
            )
            return cm, cm.__enter__()
        except Exception:
            log.exception("LangSmith run could not be started; tracing locally only")
            return None, None

    @staticmethod
    def _close_langsmith(cm: Any, run: Any, active: ActiveSpan, exc_info: Any) -> None:
        """Hand outputs to the run, then let its context manager end it (and record the error)."""
        if cm is None:
            return
        try:
            run.add_metadata(
                {
                    "input_tokens": active.usage.input_tokens,
                    "output_tokens": active.usage.output_tokens,
                }
            )
            run.add_outputs({"output": active.output})
        except Exception:
            log.exception("LangSmith run could not be updated")
        try:
            cm.__exit__(*exc_info)
        except Exception:
            log.exception("LangSmith run could not be ended")

    async def _record(self, *, input: Any, active: ActiveSpan, **fields: Any) -> None:
        """Write the span without letting a sink failure or a cancellation lose or mask it."""
        task = asyncio.ensure_future(self._write(input=input, active=active, **fields))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        await asyncio.shield(task)

    async def _write(self, *, input: Any, active: ActiveSpan, **fields: Any) -> None:
        try:
            span = SpanRecord(
                input=input,
                output=active.output,
                input_tokens=active.usage.input_tokens,
                output_tokens=active.usage.output_tokens,
                model=active.model,
                fallback=active.used_fallback,
                **fields,
            )
            await self._sink.write(span)
        except Exception:
            log.exception("failed to write trace span for case %s", fields.get("case_id"))
