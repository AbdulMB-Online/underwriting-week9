"""What an underwriter sees: every case (referred and escalated first), full detail, the trace."""

from datetime import UTC, datetime, timedelta

import pytest

from tests.api_helpers import login
from tests.unit.api.conftest import APPLICATION, Client, derive
from tests.unit.api.fakes import InMemoryCaseRepository
from underwriting.models import CaseState, DecisionOutcome
from underwriting.tracing import InMemorySpanSink, SpanRecord

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


@pytest.fixture
def seeded(repo: InMemoryCaseRepository, decided_case: CaseState) -> dict[str, CaseState]:
    """Oldest first: approve, deny, refer, escalated, approve (newest)."""
    cases = {
        "approve_old": derive(
            decided_case, application_id="APP-1", created_at=_at(0), owner="applicant"
        ),
        "deny": derive(
            decided_case,
            outcome=DecisionOutcome.DENY,
            application_id="APP-2",
            created_at=_at(1),
            owner="someone-else",
        ),
        "refer": derive(
            decided_case,
            outcome=DecisionOutcome.REFER_HUMAN,
            application_id="APP-3",
            created_at=_at(2),
        ),
        "escalated": derive(
            decided_case,
            escalated="pipeline error: boom",
            application_id="APP-4",
            created_at=_at(3),
        ),
        "approve_new": derive(decided_case, application_id="APP-5", created_at=_at(4)),
    }
    for case in cases.values():
        repo.seed(case)
    return cases


def _ids(*names: str, seeded: dict[str, CaseState]) -> list[str]:
    return [str(seeded[n].case_id) for n in names]


async def test_the_underwriter_lists_every_case_with_referred_and_escalated_first(
    client: Client, seeded: dict[str, CaseState]
) -> None:
    async with client(user="underwriter") as http:
        response = await http.get("/cases")

    assert response.status_code == 200
    # needs-a-human first (newest first), then the rest, newest first
    assert [c["case_id"] for c in response.json()] == _ids(
        "escalated", "refer", "approve_new", "deny", "approve_old", seeded=seeded
    )


async def test_the_list_only_holds_current_cases(
    client: Client, repo: InMemoryCaseRepository, seeded: dict[str, CaseState]
) -> None:
    old = seeded["approve_old"]
    repo.seed(old.model_copy(update={"is_current": False, "superseded_by_case_id": old.case_id}))
    repo.seed(derive(seeded["approve_old"], application_id="APP-1", created_at=_at(9)))
    async with client(user="underwriter") as http:
        listed = (await http.get("/cases")).json()

    assert str(old.case_id) not in [c["case_id"] for c in listed]


async def test_a_summary_row_carries_what_the_list_page_shows(
    client: Client, seeded: dict[str, CaseState]
) -> None:
    async with client(user="underwriter") as http:
        rows = {c["case_id"]: c for c in (await http.get("/cases")).json()}

    refer = rows[str(seeded["refer"].case_id)]
    escalated = rows[str(seeded["escalated"].case_id)]
    approve = rows[str(seeded["approve_old"].case_id)]
    assert refer["outcome"] == "REFER_HUMAN" and refer["needs_review"] is True
    assert escalated["status"] == "ESCALATED" and escalated["needs_review"] is True
    assert escalated["outcome"] is None
    assert approve["outcome"] == "APPROVE" and approve["needs_review"] is False
    assert approve["risk_score"] == seeded["approve_old"].risk.score  # type: ignore[union-attr]
    assert approve["application_id"] == "APP-1"
    assert approve["submitted_by"] == "applicant"
    assert approve["used_fallback"] is False
    assert "created_at" in approve and "risk_tier" in approve


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("ESCALATED", ["escalated"]),
        ("REFER_HUMAN", ["refer"]),
        ("DENY", ["deny"]),
        ("APPROVE", ["approve_new", "approve_old"]),
        ("DECIDED", ["refer", "approve_new", "deny", "approve_old"]),
    ],
)
async def test_the_list_filters_by_status_or_outcome(
    client: Client, seeded: dict[str, CaseState], status: str, expected: list[str]
) -> None:
    async with client(user="underwriter") as http:
        response = await http.get("/cases", params={"status": status})

    assert response.status_code == 200
    assert [c["case_id"] for c in response.json()] == _ids(*expected, seeded=seeded)


@pytest.mark.parametrize("status", ["BOGUS", "escalated", ""])
async def test_an_unknown_status_filter_is_422(client: Client, status: str) -> None:
    async with client(user="underwriter") as http:
        response = await http.get("/cases", params={"status": status})

    assert response.status_code == 422


async def test_the_detail_has_decision_score_factors_enrichment_and_owner(
    client: Client, seeded: dict[str, CaseState]
) -> None:
    case = seeded["approve_old"]
    async with client(user="underwriter") as http:
        detail = (await http.get(f"/cases/{case.case_id}")).json()

    assert detail["decision"]["outcome"] == "APPROVE"
    assert detail["decision"]["rationale"] and detail["decision"]["reasons"]
    assert detail["risk"]["score"] == case.risk.score  # type: ignore[union-attr]
    assert detail["risk"]["factors"]
    assert detail["enrichment"] is not None
    assert detail["submitted_by"] == "applicant"


async def test_the_detail_of_an_escalated_case_gives_the_escalation_reason(
    client: Client, seeded: dict[str, CaseState]
) -> None:
    async with client(user="underwriter") as http:
        detail = (await http.get(f"/cases/{seeded['escalated'].case_id}")).json()

    assert detail["status"] == "ESCALATED"
    assert detail["escalation_reason"] == "pipeline error: boom"


async def test_the_detail_and_the_list_flag_a_case_that_used_the_fallback_model(
    client: Client, repo: InMemoryCaseRepository, decided_case: CaseState
) -> None:
    used = repo.seed(
        derive(
            decided_case, application_id="APP-FB", fallback_models=["gpt-5.5"], created_at=_at(1)
        )
    )
    primary = repo.seed(derive(decided_case, application_id="APP-PR", created_at=_at(0)))
    async with client(user="underwriter") as http:
        detail = (await http.get(f"/cases/{used.case_id}")).json()
        plain = (await http.get(f"/cases/{primary.case_id}")).json()
        rows = {c["case_id"]: c for c in (await http.get("/cases")).json()}

    assert detail["fallback_models"] == ["gpt-5.5"]
    assert plain["fallback_models"] == []
    assert rows[str(used.case_id)]["used_fallback"] is True
    assert rows[str(primary.case_id)]["used_fallback"] is False


async def test_the_trace_shows_each_step_with_its_model_and_fallback_flag(
    client: Client,
    repo: InMemoryCaseRepository,
    sink: InMemorySpanSink,
    decided_case: CaseState,
) -> None:
    case = repo.seed(derive(decided_case, application_id="APP-TR"))
    await sink.write(
        SpanRecord(
            case_id=case.case_id,
            agent_name="intake_agent",
            started_at=_at(0),
            duration_ms=12,
            model="gpt-5.5",
            fallback=True,
        )
    )
    async with client(user="underwriter") as http:
        response = await http.get(f"/cases/{case.case_id}/trace")

    assert response.status_code == 200
    (span,) = response.json()
    assert span["agent_name"] == "intake_agent"
    assert span["model"] == "gpt-5.5" and span["fallback"] is True


async def test_an_underwriter_sees_the_full_story_of_a_case_an_applicant_submitted(
    client: Client,
) -> None:
    async with client(user="applicant") as http:
        posted = (await http.post("/applications", json=APPLICATION)).json()
        await login(http, "underwriter")
        detail = (await http.get(f"/cases/{posted['case_id']}")).json()
        trace = (await http.get(f"/cases/{posted['case_id']}/trace")).json()
        listed = (await http.get("/cases")).json()

    assert detail["status"] == "DECIDED" and detail["submitted_by"] == "applicant"
    assert [s["agent_name"] for s in trace] == [
        "intake_agent",
        "enrichment_agent",
        "risk_scoring_agent",
        "recommendation_agent",
    ]
    assert [c["case_id"] for c in listed] == [posted["case_id"]]
