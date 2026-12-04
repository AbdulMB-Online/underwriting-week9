"""FastAPI app: submit applications, read cases and their traces (design.md 3a, 6)."""

from uuid import UUID

from fastapi import FastAPI, HTTPException

from underwriting.db.repository import CaseRepository
from underwriting.models import CaseState, RawApplication
from underwriting.pipeline import run_pipeline
from underwriting.pipeline.graph import CaseGraph
from underwriting.tracing import SpanRecord, SpanSink


def create_app(*, repo: CaseRepository, graph: CaseGraph, sink: SpanSink) -> FastAPI:
    app = FastAPI(title="Underwriting pipeline")

    @app.post("/applications", status_code=201)
    async def submit_application(application: RawApplication) -> CaseState:
        """Run the pipeline on a new case. An earlier case for the application is superseded."""
        case = await repo.create_case(application.application_id, application)
        done = await run_pipeline(graph, case)
        # The graph returns the final case; persisting it is the caller's job (design.md 6).
        return await repo.save_case(done)

    @app.get("/cases/{case_id}")
    async def get_case(case_id: UUID) -> CaseState:
        case = await repo.get_case(case_id)
        if case is None:
            raise HTTPException(status_code=404, detail=f"case {case_id} not found")
        return case

    @app.get("/cases/{case_id}/trace")
    async def get_trace(case_id: UUID) -> list[SpanRecord]:
        if await repo.get_case(case_id) is None:
            raise HTTPException(status_code=404, detail=f"case {case_id} not found")
        return await sink.spans_for_case(case_id)

    @app.get("/applications/{application_id}/cases")
    async def list_application_cases(application_id: str) -> list[CaseState]:
        """Every run of the application, newest first."""
        cases = await repo.list_cases_for_application(application_id)
        if not cases:
            raise HTTPException(status_code=404, detail=f"application {application_id} not found")
        return cases

    return app
