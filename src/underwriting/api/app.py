"""FastAPI app: submit applications, read cases and their traces (design.md 3a, 6)."""

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from mock_vendors.scenarios import load_scenarios
from underwriting.api.auth import SESSION_COOKIE, AuthConfig, Role, SessionSigner, User, Users
from underwriting.api.views import (
    FILTER_VALUES,
    ApplicantCaseView,
    CaseSummary,
    matches_filter,
    needs_review,
    summarize,
    to_applicant_view,
)
from underwriting.db.repository import ApplicationOwnedError, CaseRepository
from underwriting.models import CaseState, CaseStatus, RawApplication
from underwriting.pipeline import run_pipeline
from underwriting.pipeline.graph import CaseGraph
from underwriting.tracing import SpanRecord, SpanSink

_MAX_ERROR_CHARS = 500
STATIC_DIR = Path(__file__).parent / "static"
_STATIC_SUFFIXES = {".html", ".css", ".js"}

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None, bool | None]]


@dataclass(frozen=True)
class Sessions:
    """Everything the guards need: who the users are, how sessions are signed and cookied."""

    users: Users
    signer: SessionSigner
    config: AuthConfig


class LoginRequest(BaseModel):
    username: str
    password: str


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


def current_user(request: Request) -> User:
    """The logged-in user, or 401. Guards every route except login, health and static files."""
    sessions: Sessions = request.app.state.sessions
    token = request.cookies.get(SESSION_COOKIE)
    username = sessions.signer.read(token) if token else None
    user = None if username is None else sessions.users.get(username)
    if user is None:
        raise HTTPException(status_code=401, detail="not logged in")
    return user


def _require(role: Role) -> Callable[[User], User]:
    def guard(user: Annotated[User, Depends(current_user)]) -> User:
        if user.role is not role:
            raise HTTPException(status_code=403, detail=f"{role.value} role required")
        return user

    return guard


CurrentUser = Annotated[User, Depends(current_user)]
ApplicantOnly = Annotated[User, Depends(_require(Role.APPLICANT))]
UnderwriterOnly = Annotated[User, Depends(_require(Role.UNDERWRITER))]


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="case not found")


def build_app(
    *,
    auth: AuthConfig,
    scenarios_dir: Path | None = None,
    lifespan: Lifespan | None = None,
) -> FastAPI:
    """The routes only; services come from `app.state.services`, set by the caller or a lifespan."""
    app = FastAPI(title="Underwriting pipeline", lifespan=lifespan)
    app.state.sessions = Sessions(
        users=Users(auth),
        signer=SessionSigner(auth.session_secret, ttl_seconds=auth.session_ttl_seconds),
        config=auth,
    )

    # -- open routes: health, the UI's static files, login -------------------------------------

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/static/{name}", include_in_schema=False)
    async def static_file(name: str) -> FileResponse:
        path = STATIC_DIR / name
        if name != path.name or path.suffix not in _STATIC_SUFFIXES or not path.is_file():
            raise HTTPException(status_code=404, detail="not found")
        return FileResponse(path)

    @app.post("/auth/login")
    async def login(body: LoginRequest, request: Request, response: Response) -> dict[str, str]:
        sessions: Sessions = request.app.state.sessions
        # scrypt is tens of milliseconds of CPU: keep it off the event loop.
        user = await run_in_threadpool(sessions.users.authenticate, body.username, body.password)
        if user is None:
            raise HTTPException(status_code=401, detail="invalid username or password")
        response.set_cookie(
            SESSION_COOKIE,
            sessions.signer.issue(user.username),
            max_age=sessions.config.session_ttl_seconds,
            httponly=True,
            samesite="lax",
            secure=sessions.config.cookie_secure,
            path="/",
        )
        return {"username": user.username, "role": user.role.value}

    # -- session routes ------------------------------------------------------------------------

    @app.post("/auth/logout")
    async def logout(_: CurrentUser, request: Request, response: Response) -> dict[str, str]:
        sessions: Sessions = request.app.state.sessions
        sessions.signer.revoke(request.cookies.get(SESSION_COOKIE, ""))  # a copy stops working too
        response.delete_cookie(
            SESSION_COOKIE,
            path="/",
            httponly=True,
            samesite="lax",
            secure=sessions.config.cookie_secure,
        )
        return {"status": "logged out"}

    @app.get("/me")
    async def me(user: CurrentUser) -> dict[str, str]:
        return {"username": user.username, "role": user.role.value}

    @app.get("/scenarios")
    def scenarios(_: CurrentUser) -> list[dict[str, Any]]:
        """Synthetic applications for the form's sample picker (no vendor data or outcomes)."""
        return [
            {"key": s.key, "description": s.description, "application": s.application}
            for s in load_scenarios(scenarios_dir).values()
        ]

    # -- cases ---------------------------------------------------------------------------------

    @app.post("/applications", status_code=201)
    async def submit_application(
        application: RawApplication, request: Request, user: ApplicantOnly
    ) -> ApplicantCaseView:
        """Run the pipeline on a new case. An earlier case for the application is superseded."""
        repo, graph = _services(request).repo, _services(request).graph
        try:
            case = await repo.create_case(
                application.application_id, application, submitted_by=user.username
            )
        except ApplicationOwnedError as exc:  # raised under the create's own lock: no race
            raise HTTPException(status_code=409, detail="application id is already in use") from exc
        try:
            done = await run_pipeline(graph, case)
            # The graph returns the final case; persisting it is the caller's job (design.md 6).
            saved = await repo.save_case(done)
        except Exception as exc:
            saved = await _escalate(repo, case, exc)
        return to_applicant_view(saved)

    @app.get("/cases", response_model=None)
    async def list_cases(
        request: Request, user: CurrentUser, status: str | None = None
    ) -> list[ApplicantCaseView] | list[CaseSummary]:
        """Applicant: their own cases. Underwriter: every current case, review cases first."""
        repo = _services(request).repo
        if user.role is Role.APPLICANT:
            if status is not None:  # filtering on internal status would reveal escalations
                raise HTTPException(status_code=403, detail="status filter is not available")
            return [to_applicant_view(c) for c in await repo.list_cases(submitted_by=user.username)]
        if status is not None and status not in FILTER_VALUES:
            raise HTTPException(status_code=422, detail=f"unknown status {status!r}")
        cases = await repo.list_cases()
        if status is not None:
            cases = [c for c in cases if matches_filter(c, status)]
        cases.sort(key=lambda c: not needs_review(c))  # stable: newest first within each group
        return [summarize(c) for c in cases]

    @app.get("/cases/{case_id}", response_model=None)
    async def get_case(
        case_id: UUID, request: Request, user: CurrentUser
    ) -> CaseState | ApplicantCaseView:
        case = await _services(request).repo.get_case(case_id)
        if user.role is Role.UNDERWRITER:
            if case is None:
                raise _not_found()
            return case
        if case is None or case.submitted_by != user.username:
            raise _not_found()  # not 403: do not confirm that another user's case exists
        return to_applicant_view(case)

    @app.get("/cases/{case_id}/trace")
    async def get_trace(case_id: UUID, request: Request, _: UnderwriterOnly) -> list[SpanRecord]:
        services = _services(request)
        if await services.repo.get_case(case_id) is None:
            raise _not_found()
        return await services.sink.spans_for_case(case_id)

    @app.get("/applications/{application_id}/cases", response_model=None)
    async def list_application_cases(
        application_id: str, request: Request, user: CurrentUser
    ) -> list[CaseState] | list[ApplicantCaseView]:
        """Every run of the application, newest first."""
        cases = await _services(request).repo.list_cases_for_application(application_id)
        if user.role is Role.APPLICANT:
            if any(c.submitted_by != user.username for c in cases):
                cases = []
            if not cases:
                raise HTTPException(
                    status_code=404, detail=f"application {application_id} not found"
                )
            return [to_applicant_view(c) for c in cases]
        if not cases:
            raise HTTPException(status_code=404, detail=f"application {application_id} not found")
        return cases

    return app


def create_app(
    *,
    repo: CaseRepository,
    graph: CaseGraph,
    sink: SpanSink,
    auth: AuthConfig,
    scenarios_dir: Path | None = None,
) -> FastAPI:
    app = build_app(auth=auth, scenarios_dir=scenarios_dir)
    app.state.services = Services(repo=repo, graph=graph, sink=sink)
    return app
