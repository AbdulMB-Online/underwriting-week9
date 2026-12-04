"""The HTTP API over a real Postgres: submit, read, trace and re-submit (design.md 3a).

Every call is logged in: the client starts as the `applicant`; `await login(http, "underwriter")`
switches the same client to the reviewer, who sees the full case record and traces.
"""

from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from mock_vendors.app import create_app as create_vendor_app
from tests.api_helpers import login, make_auth_config
from tests.pipeline_data import ENRICHMENT_OUT, INTAKE_OUT, RAW, RECOMMENDATION_OUT, RISK_OUT
from underwriting.api import create_app
from underwriting.db.checkpointer import open_checkpointer
from underwriting.db.repository import CaseRepository
from underwriting.llm import FakeLLM, LLMTruncatedError
from underwriting.models import CaseStatus
from underwriting.pipeline import build_graph
from underwriting.providers import VendorClients
from underwriting.tracing import PostgresSpanSink, Tracer

pytestmark = pytest.mark.integration

FULL_RUN = [INTAKE_OUT, ENRICHMENT_OUT, RISK_OUT, RECOMMENDATION_OUT]
APPLICATION = RAW.model_dump(mode="json")
Client = Callable[[list[Any]], AbstractAsyncContextManager[httpx.AsyncClient]]


@pytest.fixture
def client(test_db_url: str, session_factory: async_sessionmaker[AsyncSession]) -> Client:
    """`async with client(llm_script) as c:` gives an HTTP client on the API with a scripted LLM.

    It is logged in as `user` (the applicant by default; None leaves it anonymous).
    """

    @asynccontextmanager
    async def make(
        script: list[Any], user: str | None = "applicant"
    ) -> AsyncIterator[httpx.AsyncClient]:
        vendors = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_vendor_app()), base_url="http://vendors"
        )
        async with open_checkpointer(test_db_url) as saver:
            graph = build_graph(
                llm=FakeLLM(script),
                providers=VendorClients(vendors, max_attempts=1, retry_backoff_s=0),
                tracer=Tracer(PostgresSpanSink(session_factory)),
                checkpointer=saver,
            )
            app = create_app(
                repo=CaseRepository(session_factory),
                graph=graph,
                sink=PostgresSpanSink(session_factory),
                auth=make_auth_config(),
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://api"
            ) as http:
                if user is not None:
                    await login(http, user)
                yield http
        await vendors.aclose()

    return make


async def test_post_runs_the_pipeline_and_returns_the_decided_case(client: Client) -> None:
    async with client(FULL_RUN) as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201
    assert response.json()["application_id"] == RAW.application_id
    assert response.json()["status"] == "approved"  # the applicant's view of an APPROVE


async def test_the_underwriter_sees_the_full_decided_case(client: Client) -> None:
    async with client(FULL_RUN) as http:
        posted = (await http.post("/applications", json=APPLICATION)).json()
        await login(http, "underwriter")
        body = (await http.get(f"/cases/{posted['case_id']}")).json()

    assert body["status"] == CaseStatus.DECIDED
    assert body["decision"] is not None
    assert body["is_current"] is True
    assert body["supersedes_case_id"] is None and body["superseded_by_case_id"] is None
    assert body["submitted_by"] == "applicant"


async def test_get_case_returns_what_post_returned(client: Client) -> None:
    async with client(FULL_RUN) as http:
        posted = (await http.post("/applications", json=APPLICATION)).json()
        fetched = await http.get(f"/cases/{posted['case_id']}")

    assert fetched.status_code == 200
    assert fetched.json() == posted


async def test_the_decided_case_is_saved_to_the_cases_row(
    client: Client, repo: CaseRepository
) -> None:
    async with client(FULL_RUN) as http:
        await http.post("/applications", json=APPLICATION)

    saved = await repo.get_current_case(RAW.application_id)
    assert saved is not None and saved.status is CaseStatus.DECIDED
    assert saved.submitted_by == "applicant"


async def test_resubmitting_an_application_creates_a_new_case_and_supersedes_the_old(
    client: Client,
) -> None:
    async with client(FULL_RUN + FULL_RUN) as http:
        first = (await http.post("/applications", json=APPLICATION)).json()
        second = (await http.post("/applications", json=APPLICATION)).json()
        await login(http, "underwriter")
        old = (await http.get(f"/cases/{first['case_id']}")).json()
        new = (await http.get(f"/cases/{second['case_id']}")).json()

    assert second["case_id"] != first["case_id"]
    assert old["is_current"] is False
    assert old["superseded_by_case_id"] == second["case_id"]
    assert new["is_current"] is True
    assert new["supersedes_case_id"] == first["case_id"]
    assert new["superseded_by_case_id"] is None


async def test_the_superseded_case_keeps_its_own_outcome(client: Client) -> None:
    async with client(FULL_RUN + FULL_RUN) as http:
        first = (await http.post("/applications", json=APPLICATION)).json()
        await http.post("/applications", json=APPLICATION)
        await login(http, "underwriter")
        old = (await http.get(f"/cases/{first['case_id']}")).json()

    assert old["status"] == "DECIDED"
    assert old["decision"]["outcome"] == "APPROVE"


async def test_application_cases_are_listed_newest_first(client: Client) -> None:
    async with client(FULL_RUN + FULL_RUN) as http:
        first = (await http.post("/applications", json=APPLICATION)).json()
        second = (await http.post("/applications", json=APPLICATION)).json()
        mine = await http.get(f"/applications/{RAW.application_id}/cases")
        await login(http, "underwriter")
        listed = await http.get(f"/applications/{RAW.application_id}/cases")

    assert [c["case_id"] for c in mine.json()] == [second["case_id"], first["case_id"]]
    assert listed.status_code == 200
    assert [c["case_id"] for c in listed.json()] == [second["case_id"], first["case_id"]]
    assert [c["is_current"] for c in listed.json()] == [True, False]


async def test_listing_an_unknown_application_is_404(client: Client) -> None:
    async with client([]) as http:
        response = await http.get("/applications/APP-NOPE/cases")

    assert response.status_code == 404


async def test_unknown_case_is_404_and_a_malformed_id_is_422(client: Client) -> None:
    async with client([], user="underwriter") as http:
        missing = await http.get("/cases/6f1c2a52-8f0e-4f64-9a07-0d2f9b0c6a11")
        malformed = await http.get("/cases/not-a-uuid")
        no_trace = await http.get("/cases/6f1c2a52-8f0e-4f64-9a07-0d2f9b0c6a11/trace")

    assert missing.status_code == 404
    assert malformed.status_code == 422
    assert no_trace.status_code == 404


async def test_trace_lists_the_four_agent_spans_of_that_case_only(client: Client) -> None:
    async with client(FULL_RUN + FULL_RUN) as http:
        first = (await http.post("/applications", json=APPLICATION)).json()
        await http.post("/applications", json=APPLICATION)
        await login(http, "underwriter")
        response = await http.get(f"/cases/{first['case_id']}/trace")

    assert response.status_code == 200
    spans = response.json()
    assert [s["agent_name"] for s in spans] == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]
    assert {s["case_id"] for s in spans} == {first["case_id"]}
    assert all(s["status"] == "ok" and s["duration_ms"] >= 0 for s in spans)


async def test_an_invalid_application_is_rejected_and_creates_no_case(
    client: Client, repo: CaseRepository
) -> None:
    async with client([]) as http:
        response = await http.post("/applications", json={"structured": {}})

    assert response.status_code == 422
    assert await repo.get_current_case(RAW.application_id) is None


async def test_an_escalated_run_is_returned_and_saved_not_a_server_error(
    client: Client, repo: CaseRepository
) -> None:
    async with client([LLMTruncatedError("hit max_tokens")]) as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201
    assert response.json()["status"] == "under_review"  # the applicant is not told why
    saved = await repo.get_current_case(RAW.application_id)
    assert saved is not None and saved.status is CaseStatus.ESCALATED
    assert saved.escalation_reason and saved.decision is None


async def test_a_pipeline_crash_escalates_the_new_case_instead_of_stranding_it(
    client: Client, repo: CaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def crash(graph: object, case: object) -> object:
        raise RuntimeError("graph exploded")

    monkeypatch.setattr("underwriting.api.app.run_pipeline", crash)
    async with client([]) as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201  # handled: flagged for a human, not a 500
    body = response.json()
    assert body["status"] == "under_review"
    assert "graph exploded" not in response.text
    saved = await repo.get_current_case(RAW.application_id)
    assert saved is not None and str(saved.case_id) == body["case_id"]
    assert saved.status is CaseStatus.ESCALATED
    assert saved.escalation_reason is not None and "graph exploded" in saved.escalation_reason
    assert saved.decision is None


async def test_when_even_the_escalation_cannot_be_saved_the_error_names_the_case(
    client: Client, repo: CaseRepository, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken_save(self: CaseRepository, case: object) -> object:
        raise RuntimeError("database went away")

    monkeypatch.setattr(CaseRepository, "save_case", broken_save)
    async with client(FULL_RUN) as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 503
    stranded = await repo.get_current_case(RAW.application_id)
    assert stranded is not None
    assert str(stranded.case_id) in response.json()["detail"]  # the client can look it up


# --- SAN-62: sessions, roles and ownership over a real database ------------------------------


async def test_every_route_needs_a_session_but_health_and_login(client: Client) -> None:
    async with client([], user=None) as http:
        guarded = [
            await http.post("/applications", json=APPLICATION),
            await http.get("/cases"),
            await http.get("/me"),
        ]
        health = await http.get("/health")

    assert [r.status_code for r in guarded] == [401, 401, 401]
    assert health.status_code == 200


async def test_an_underwriter_cannot_submit_and_no_case_is_created(
    client: Client, repo: CaseRepository
) -> None:
    async with client(FULL_RUN, user="underwriter") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 403
    assert await repo.get_current_case(RAW.application_id) is None


async def test_an_applicant_cannot_read_another_users_case_or_any_trace(
    client: Client, repo: CaseRepository
) -> None:
    theirs = await repo.create_case(
        "APP-THEIRS", RAW.model_copy(update={"application_id": "APP-THEIRS"}), "someone-else"
    )
    async with client([]) as http:
        case = await http.get(f"/cases/{theirs.case_id}")
        trace = await http.get(f"/cases/{theirs.case_id}/trace")
        history = await http.get("/applications/APP-THEIRS/cases")
        listed = await http.get("/cases")

    assert case.status_code == 404
    assert trace.status_code == 403
    assert history.status_code == 404
    assert listed.json() == []


async def test_an_applicant_cannot_supersede_a_case_of_someone_else(
    client: Client, repo: CaseRepository
) -> None:
    theirs = await repo.create_case(RAW.application_id, RAW, "someone-else")
    async with client(FULL_RUN) as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 409
    current = await repo.get_current_case(RAW.application_id)
    assert current is not None and current.case_id == theirs.case_id


async def test_the_underwriter_lists_cases_of_every_applicant_with_review_cases_first(
    client: Client, repo: CaseRepository
) -> None:
    await repo.create_case(
        "APP-OTHER", RAW.model_copy(update={"application_id": "APP-OTHER"}), "someone-else"
    )
    async with client(FULL_RUN) as http:
        decided = (await http.post("/applications", json=APPLICATION)).json()
        await login(http, "underwriter")
        listed = (await http.get("/cases")).json()
        escalated_only = (await http.get("/cases", params={"status": "RECEIVED"})).json()

    assert {c["application_id"] for c in listed} == {"APP-OTHER", RAW.application_id}
    assert decided["case_id"] in [c["case_id"] for c in listed]
    assert [c["application_id"] for c in escalated_only] == ["APP-OTHER"]
