"""Who may call what: sessions guard every route, roles and ownership guard the cases."""

import time
from typing import Any
from uuid import uuid4

import pytest
from pydantic import SecretStr

from tests.api_helpers import SESSION_SECRET, login
from tests.unit.api.conftest import APPLICATION, FULL_RUN, Client, derive
from tests.unit.api.fakes import InMemoryCaseRepository
from underwriting.api.auth import SESSION_COOKIE, SessionSigner
from underwriting.models import CaseState, CaseStatus

SOME_CASE = "6f1c2a52-8f0e-4f64-9a07-0d2f9b0c6a11"
GUARDED: list[tuple[str, str, Any]] = [
    ("POST", "/applications", APPLICATION),
    ("POST", "/applications", {}),  # the session is checked before the body is
    ("GET", f"/cases/{SOME_CASE}", None),
    ("GET", f"/cases/{SOME_CASE}/trace", None),
    ("GET", "/applications/APP-1/cases", None),
    ("GET", "/cases", None),
    ("GET", "/scenarios", None),
    ("GET", "/me", None),
    ("POST", "/auth/logout", None),
]


# -- sessions ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "path", "body"), GUARDED)
async def test_every_guarded_route_is_401_without_a_session(
    client: Client, method: str, path: str, body: Any
) -> None:
    async with client() as http:
        response = await http.request(method, path, json=body)

    assert response.status_code == 401


@pytest.mark.parametrize("path", ["/health", "/", "/static/style.css"])
async def test_health_the_login_page_and_static_assets_stay_open(client: Client, path: str) -> None:
    async with client() as http:
        response = await http.get(path)

    assert response.status_code == 200


def _token(username: str, *, now: float, secret: str = SESSION_SECRET, ttl: int = 3600) -> str:
    return SessionSigner(SecretStr(secret), ttl_seconds=ttl, clock=lambda: now).issue(username)


async def _me_with_cookie(client: Client, token: str) -> int:
    async with client() as http:
        response = await http.get("/me", headers={"Cookie": f"{SESSION_COOKIE}={token}"})
    return response.status_code


async def test_a_genuine_token_from_the_signer_is_accepted(client: Client) -> None:
    assert await _me_with_cookie(client, _token("applicant", now=time.time())) == 200


async def test_an_expired_session_is_rejected(client: Client) -> None:
    assert await _me_with_cookie(client, _token("applicant", now=1_000.0, ttl=60)) == 401


async def test_a_session_signed_with_another_secret_is_rejected(client: Client) -> None:
    forged = _token(
        "underwriter", now=time.time(), secret="attacker-secret-0123456789-abcdefghijklm"
    )

    assert await _me_with_cookie(client, forged) == 401


async def test_a_tampered_session_is_rejected(client: Client) -> None:
    async with client(user="applicant") as http:
        token = http.cookies[SESSION_COOKIE]
        body, _, signature = token.rpartition(".")
        flipped = signature[:-1] + ("A" if signature[-1] != "A" else "B")
        bad_signature = await http.get(
            "/me", headers={"Cookie": f"{SESSION_COOKIE}={body}.{flipped}"}
        )
        bad_body = await http.get(
            "/me", headers={"Cookie": f"{SESSION_COOKIE}={body}x.{signature}"}
        )

    assert bad_signature.status_code == 401
    assert bad_body.status_code == 401


async def test_a_validly_signed_session_for_an_unknown_user_is_rejected(client: Client) -> None:
    assert await _me_with_cookie(client, _token("ghost", now=time.time())) == 401


@pytest.mark.parametrize("garbage", ["", "x", "a.b", "....", "%00"])
async def test_garbage_in_the_session_cookie_is_401(client: Client, garbage: str) -> None:
    assert await _me_with_cookie(client, garbage) == 401


# -- roles -------------------------------------------------------------------------------------


async def test_an_applicant_can_create_an_application(
    client: Client, repo: InMemoryCaseRepository
) -> None:
    async with client(user="applicant") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201
    assert [c.submitted_by for c in repo.cases.values()] == ["applicant"]


async def test_an_underwriter_cannot_create_an_application(
    client: Client, repo: InMemoryCaseRepository
) -> None:
    async with client(user="underwriter") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 403
    assert repo.cases == {}  # refused before any case was created


async def test_an_applicant_cannot_read_a_trace_not_even_of_their_own_case(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    own = repo.seed(derive(decided_case, owner="applicant"))
    other = repo.seed(derive(decided_case, owner="someone-else", application_id="APP-OTHER"))
    async with client(user="applicant") as http:
        own_trace = await http.get(f"/cases/{own.case_id}/trace")
        other_trace = await http.get(f"/cases/{other.case_id}/trace")
        unknown_trace = await http.get(f"/cases/{uuid4()}/trace")

    assert own_trace.status_code == 403
    assert other_trace.status_code == 403
    assert unknown_trace.status_code == 403  # the role check comes first: nothing to probe


async def test_an_applicant_cannot_filter_the_list_by_internal_status(
    client: Client,
) -> None:
    """Filtering by ESCALATED would reveal which cases the pipeline failed on."""
    async with client(user="applicant") as http:
        response = await http.get("/cases", params={"status": "ESCALATED"})

    assert response.status_code == 403


# -- ownership ---------------------------------------------------------------------------------


async def test_an_applicant_reads_their_own_case(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    own = repo.seed(derive(decided_case, owner="applicant"))
    async with client(user="applicant") as http:
        response = await http.get(f"/cases/{own.case_id}")

    assert response.status_code == 200
    assert response.json()["case_id"] == str(own.case_id)


@pytest.mark.parametrize("owner", ["someone-else", None])
async def test_an_applicant_cannot_read_a_case_that_is_not_theirs(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState, owner: str | None
) -> None:
    other = repo.seed(derive(decided_case, owner=owner))
    async with client(user="applicant") as http:
        response = await http.get(f"/cases/{other.case_id}")

    assert response.status_code == 404  # not 403: do not confirm the case exists
    assert str(other.case_id) not in response.text


async def test_an_unknown_case_is_404_for_an_applicant_too(client: Client) -> None:
    async with client(user="applicant") as http:
        response = await http.get(f"/cases/{uuid4()}")

    assert response.status_code == 404


async def test_the_case_list_of_an_applicant_holds_only_their_own_current_cases(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    mine = repo.seed(derive(decided_case, owner="applicant", application_id="APP-MINE"))
    repo.seed(derive(decided_case, owner="someone-else", application_id="APP-THEIRS"))
    repo.seed(derive(decided_case, owner=None, application_id="APP-LEGACY"))
    async with client(user="applicant") as http:
        response = await http.get("/cases")

    assert response.status_code == 200
    assert [c["case_id"] for c in response.json()] == [str(mine.case_id)]


async def test_an_applicant_lists_the_runs_of_their_own_application_only(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    repo.seed(derive(decided_case, owner="applicant", application_id="APP-MINE"))
    repo.seed(derive(decided_case, owner="someone-else", application_id="APP-THEIRS"))
    async with client(user="applicant") as http:
        mine = await http.get("/applications/APP-MINE/cases")
        theirs = await http.get("/applications/APP-THEIRS/cases")

    assert mine.status_code == 200 and len(mine.json()) == 1
    assert theirs.status_code == 404


async def test_an_applicant_cannot_take_over_an_application_id_that_is_not_theirs(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    """Submitting supersedes the current case of that application id: not someone else's."""
    foreign = repo.seed(derive(decided_case, owner="someone-else"))
    async with client(user="applicant") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 409
    assert repo.cases == {foreign.case_id: foreign}  # untouched, still current, no new case


async def test_an_applicant_may_resubmit_their_own_application(
    client: Client, repo: InMemoryCaseRepository
) -> None:
    async with client(FULL_RUN + FULL_RUN, user="applicant") as http:
        first = await http.post("/applications", json=APPLICATION)
        second = await http.post("/applications", json=APPLICATION)

    assert first.status_code == second.status_code == 201
    assert second.json()["case_id"] != first.json()["case_id"]
    assert sum(c.is_current for c in repo.cases.values()) == 1


async def test_double_submit_creates_one_case_per_request(
    client: Client, repo: InMemoryCaseRepository
) -> None:
    """Documented behaviour: the endpoint is not idempotent, so the page disables its button."""
    async with client(FULL_RUN + FULL_RUN, user="applicant") as http:
        await http.post("/applications", json=APPLICATION)
        await http.post("/applications", json=APPLICATION)

    assert len(repo.cases) == 2
    assert {c.status for c in repo.cases.values()} == {CaseStatus.DECIDED}


# -- underwriter reach -------------------------------------------------------------------------


async def test_an_underwriter_reads_any_case_and_its_application_history(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    other = repo.seed(derive(decided_case, owner="someone-else"))
    async with client(user="underwriter") as http:
        case = await http.get(f"/cases/{other.case_id}")
        history = await http.get(f"/applications/{other.application_id}/cases")

    assert case.status_code == history.status_code == 200
    assert case.json()["submitted_by"] == "someone-else"
    assert [c["case_id"] for c in history.json()] == [str(other.case_id)]


async def test_the_case_endpoints_are_read_only_for_an_underwriter(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    case = repo.seed(derive(decided_case))
    async with client(user="underwriter") as http:
        responses = [
            await http.request(method, f"/cases/{case.case_id}", json={})
            for method in ("PUT", "PATCH", "DELETE", "POST")
        ]

    assert {r.status_code for r in responses} == {405}
    assert repo.cases == {case.case_id: case}


async def test_switching_login_switches_role(client: Client) -> None:
    async with client(user="applicant") as http:
        as_applicant = await http.get("/me")
        await login(http, "underwriter")
        as_underwriter = await http.get("/me")

    assert as_applicant.json()["role"] == "applicant"
    assert as_underwriter.json()["role"] == "underwriter"


async def test_the_conflict_comes_from_the_create_not_from_a_read_before_it(
    client: Client,
    repo: InMemoryCaseRepository,
    decided_case: CaseState,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case that appears between a read and the create must still be protected."""
    foreign = repo.seed(derive(decided_case, owner="someone-else"))

    async def stale_read(application_id: str) -> None:
        return None  # the owner check, if done as a separate read, would pass here

    monkeypatch.setattr(repo, "get_current_case", stale_read)
    async with client(user="applicant") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 409
    assert repo.cases == {foreign.case_id: foreign}
