"""What an applicant may see: a status, never the score, factors, trace, reasons or model names."""

from typing import Any

import pytest
from underwriting.api.views import ApplicantCaseView, ApplicantStatus, to_applicant_view

from tests.pipeline_data import RAW, RECOMMENDATION_OUT, RISK_OUT
from tests.unit.api.conftest import APPLICATION, Client, derive
from tests.unit.api.fakes import InMemoryCaseRepository
from underwriting.llm import LLMTruncatedError
from underwriting.models import CaseState, CaseStatus, DecisionOutcome

# The whole applicant response, exactly: a new key must be a deliberate, reviewed decision.
APPLICANT_KEYS = {"case_id", "application_id", "status", "message", "reason", "submitted_at"}

# Strings that exist only in internal fields of the scripted run.
INTERNAL_TEXT = [
    RISK_OUT["summary"],
    RECOMMENDATION_OUT["rationale"],
    RECOMMENDATION_OUT["reasons"][0],
    "UNDISCLOSED_CLAIM",
    "risk_score",
    "escalation_reason",
    "fallback",
    "trace",
]


# -- the mapping -------------------------------------------------------------------------------


def _view(case: CaseState) -> ApplicantCaseView:
    return to_applicant_view(case)


def test_approve_is_approved(decided_case: CaseState) -> None:
    view = _view(derive(decided_case, outcome=DecisionOutcome.APPROVE))

    assert view.status is ApplicantStatus.APPROVED
    assert view.reason is None


def test_deny_is_denied_with_a_plain_language_reason(decided_case: CaseState) -> None:
    case = derive(decided_case, outcome=DecisionOutcome.DENY)
    view = _view(case)

    assert view.status is ApplicantStatus.DENIED
    assert view.reason and view.reason.strip()
    assert case.decision is not None
    assert case.decision.rationale not in view.reason  # the model's reasoning stays internal
    assert "AA-01" not in view.reason


def test_refer_and_escalated_both_read_under_review_and_look_identical(
    decided_case: CaseState,
) -> None:
    referred = _view(derive(decided_case, outcome=DecisionOutcome.REFER_HUMAN))
    escalated = _view(derive(decided_case, escalated="pipeline error: boom"))

    assert referred.status is escalated.status is ApplicantStatus.UNDER_REVIEW
    assert referred.message == escalated.message
    assert "under review" in referred.message.lower()
    assert referred.reason is None and escalated.reason is None


def test_a_case_still_in_flight_is_under_review_never_an_error() -> None:
    case = CaseState(application_id=RAW.application_id, raw_application=RAW)
    assert case.status is CaseStatus.RECEIVED

    assert _view(case).status is ApplicantStatus.UNDER_REVIEW


def test_the_view_has_exactly_the_applicant_keys(decided_case: CaseState) -> None:
    assert set(_view(decided_case).model_dump(mode="json")) == APPLICANT_KEYS


# -- the responses -----------------------------------------------------------------------------


def _assert_applicant_only(body: Any, text: str) -> None:
    items = body if isinstance(body, list) else [body]
    assert items
    for item in items:
        assert set(item) == APPLICANT_KEYS
    for needle in INTERNAL_TEXT:
        assert needle not in text


async def test_posting_returns_the_applicant_view_only(client: Client) -> None:
    async with client(user="applicant") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201
    _assert_applicant_only(response.json(), response.text)
    assert response.json()["status"] == "approved"
    assert response.json()["application_id"] == RAW.application_id


async def test_reading_a_case_returns_the_applicant_view_only(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    case = repo.seed(derive(decided_case, owner="applicant", fallback_models=["gpt-5.5"]))
    async with client(user="applicant") as http:
        response = await http.get(f"/cases/{case.case_id}")

    _assert_applicant_only(response.json(), response.text)
    assert "gpt-5.5" not in response.text


async def test_the_lists_return_the_applicant_view_only(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    repo.seed(derive(decided_case, owner="applicant", fallback_models=["gpt-5.5"]))
    async with client(user="applicant") as http:
        cases = await http.get("/cases")
        history = await http.get(f"/applications/{RAW.application_id}/cases")

    for response in (cases, history):
        assert response.status_code == 200
        _assert_applicant_only(response.json(), response.text)
        assert "gpt-5.5" not in response.text


async def test_a_failed_run_reads_as_under_review_and_hides_why(client: Client) -> None:
    async with client([LLMTruncatedError("hit max_tokens")], user="applicant") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201  # not an error and not an empty result
    assert response.json()["status"] == "under_review"
    assert "max_tokens" not in response.text
    assert "LLMTruncatedError" not in response.text


async def test_a_pipeline_crash_reads_as_under_review_and_hides_why(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def crash(graph: object, case: object) -> object:
        raise RuntimeError("graph exploded")

    monkeypatch.setattr("underwriting.api.app.run_pipeline", crash)
    async with client([], user="applicant") as http:
        response = await http.post("/applications", json=APPLICATION)

    assert response.status_code == 201
    assert response.json()["status"] == "under_review"
    assert "graph exploded" not in response.text


async def test_a_denial_reaches_the_applicant_as_denied(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    case = repo.seed(derive(decided_case, outcome=DecisionOutcome.DENY))
    async with client(user="applicant") as http:
        response = await http.get(f"/cases/{case.case_id}")

    assert response.json()["status"] == "denied"
    assert response.json()["reason"]
