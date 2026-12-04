"""FastAPI app: submit applications, read cases and their traces (design.md 3a, 6)."""

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request

from underwriting.db.repository import CaseRepository
from underwriting.models import CaseState, CaseStatus, RawApplication
from underwriting.pipeline import run_pipeline
from underwriting.pipeline.graph import CaseGraph
from underwriting.tracing import SpanRecord, SpanSink

_MAX_ERROR_CHARS = 500

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None, bool | None]]


@dataclass(frozen=True)
class Services:
    repo: CaseRepository
    graph: CaseGraph
    sink: SpanSink


def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


def _error_text(exc: Exception) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    return text if len(text) <= _MAX_ERROR_CHARS else text[: _MAX_ERROR_CHARS - 1] + "…"


async def _escalate(repo: CaseRepository, case: CaseState, exc: Exception) -> CaseState:
    """The run or its save failed after the case was created: flag it for a human.

    The new case is already current and has superseded the previous one, so leaving it in its
    initial status would strand the application. If even this cannot be saved, the 503 names the
    case so the client can look it up.
    """
    try:
        stored = await repo.get_case(case.case_id) or case
        if stored.status in (CaseStatus.DECIDED, CaseStatus.ESCALATED):
            return stored
        flagged = stored.model_copy(
            update={
                "status": CaseStatus.ESCALATED,
                "escalation_reason": f"pipeline error: {_error_text(exc)}",
            }
        )
        return await repo.save_case(flagged)
    except Exception as inner:
        raise HTTPException(
            status_code=503,
            detail=f"case {case.case_id} could not be completed or flagged: {_error_text(inner)}",
        ) from inner


def build_app(*, lifespan: Lifespan | None = None) -> FastAPI:
    """The routes only; services come from `app.state.services`, set by the caller or a lifespan."""
    app = FastAPI(title="Underwriting pipeline", lifespan=lifespan)

    @app.post("/applications", status_code=201)
    async def submit_application(application: RawApplication, request: Request) -> CaseState:
        """Run the pipeline on a new case. An earlier case for the application is superseded."""
        repo, graph = _services(request).repo, _services(request).graph
        case = await repo.create_case(application.application_id, application)
        try:
            done = await run_pipeline(graph, case)
            # The graph returns the final case; persisting it is the caller's job (design.md 6).
            return await repo.save_case(done)
        except Exception as exc:
            return await _escalate(repo, case, exc)

    @app.get("/cases/{case_id}")
    async def get_case(case_id: UUID, request: Request) -> CaseState:
        case = await _services(request).repo.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"case {case_id} not found")
        return case

    @app.get("/cases/{case_id}/trace")
    async def get_trace(case_id: UUID, request: Request) -> list[SpanRecord]:
        services = _services(request)
        if await services.repo.get_case(case_id) is None:
            raise HTTPException(status_code=404, detail=f"case {case_id} not found")
        return await services.sink.spans_for_case(case_id)

    @app.get("/applications/{application_id}/cases")
    async def list_application_cases(application_id: str, request: Request) -> list[CaseState]:
        """Every run of the application, newest first."""
        cases = await _services(request).repo.list_cases_for_application(application_id)
        if not cases:
            raise HTTPException(status_code=404, detail=f"application {application_id} not found")
        return cases

    return app


def create_app(*, repo: CaseRepository, graph: CaseGraph, sink: SpanSink) -> FastAPI:
    app = build_app()
    app.state.services = Services(repo=repo, graph=graph, sink=sink)
    return app
