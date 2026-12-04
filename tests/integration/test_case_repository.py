"""SAN-47: schema, optimistic versioning, re-request supersession, resume. Real Postgres."""

from typing import Any

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from underwriting.db.repository import CaseRepository, StaleCaseError
from underwriting.models import CaseState, CaseStatus, RawApplication

pytestmark = pytest.mark.integration

LINK_FIELDS = {"supersedes_case_id", "superseded_by_case_id", "is_current"}


def _raw(application_id: str = "APP-1", notes: str = "first") -> RawApplication:
    return RawApplication(application_id=application_id, structured={"name": "Ada"}, notes=notes)


def _content(case: CaseState) -> dict[str, Any]:
    return case.model_dump(mode="json", exclude=LINK_FIELDS)


async def test_migration_creates_the_four_tables(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        tables = await conn.run_sync(lambda c: set(inspect(c).get_table_names()))
    assert {"cases", "provider_responses", "trace_spans", "decisions"} <= tables


async def test_create_and_get_roundtrip(repo: CaseRepository) -> None:
    created = await repo.create_case("APP-1", _raw())
    assert created.version == 1
    assert created.is_current
    assert created.status is CaseStatus.RECEIVED
    assert await repo.get_case(created.case_id) == created


async def test_get_unknown_case_returns_none(repo: CaseRepository) -> None:
    from uuid import uuid4

    assert await repo.get_case(uuid4()) is None


async def test_save_bumps_version(repo: CaseRepository) -> None:
    case = await repo.create_case("APP-1", _raw())
    escalated = case.model_copy(
        update={"status": CaseStatus.ESCALATED, "escalation_reason": "vendor down"}
    )
    saved = await repo.save_case(escalated)
    assert saved.version == 2
    assert (await repo.get_case(case.case_id)) == saved


async def test_stale_save_is_rejected(repo: CaseRepository) -> None:
    case = await repo.create_case("APP-1", _raw())
    await repo.save_case(case)  # someone else saves first: stored version is now 2
    with pytest.raises(StaleCaseError):
        await repo.save_case(case)  # still holds version 1
    assert (await repo.get_case(case.case_id)).version == 2  # type: ignore[union-attr]


async def test_rerequest_supersedes_old_case_and_leaves_its_content_alone(
    repo: CaseRepository,
) -> None:
    old = await repo.create_case("APP-1", _raw(notes="first"))
    new = await repo.create_case("APP-1", _raw(notes="corrected"))

    assert new.case_id != old.case_id
    assert new.supersedes_case_id == old.case_id
    assert new.is_current
    assert new.raw_application.notes == "corrected"

    old_after = await repo.get_case(old.case_id)
    assert old_after is not None
    assert not old_after.is_current
    assert old_after.superseded_by_case_id == new.case_id
    assert _content(old_after) == _content(old)  # nothing else changed, version included
    assert (await repo.get_current_case("APP-1")) == new


async def test_rerequest_chain_keeps_exactly_one_current(repo: CaseRepository) -> None:
    first = await repo.create_case("APP-1", _raw())
    second = await repo.create_case("APP-1", _raw())
    third = await repo.create_case("APP-1", _raw())
    assert (await repo.get_current_case("APP-1")) == third
    assert (await repo.get_case(first.case_id)).superseded_by_case_id == second.case_id  # type: ignore[union-attr]
    assert (await repo.get_case(second.case_id)).superseded_by_case_id == third.case_id  # type: ignore[union-attr]


async def test_other_applications_are_untouched(repo: CaseRepository) -> None:
    other = await repo.create_case("APP-2", _raw("APP-2"))
    await repo.create_case("APP-1", _raw())
    await repo.create_case("APP-1", _raw())
    assert (await repo.get_case(other.case_id)) == other


async def test_partial_unique_index_rejects_two_current_cases(
    repo: CaseRepository, engine: AsyncEngine
) -> None:
    await repo.create_case("APP-1", _raw())
    insert = text(
        "INSERT INTO cases (case_id, application_id, version, status, is_current, raw_application)"
        " VALUES (gen_random_uuid(), 'APP-1', 1, 'RECEIVED', true, '{}'::jsonb)"
    )
    with pytest.raises(IntegrityError):
        async with engine.begin() as conn:
            await conn.execute(insert)


async def test_non_current_duplicates_are_allowed_by_the_index(
    repo: CaseRepository, engine: AsyncEngine
) -> None:
    await repo.create_case("APP-1", _raw())
    insert = text(
        "INSERT INTO cases (case_id, application_id, version, status, is_current, raw_application)"
        " VALUES (gen_random_uuid(), 'APP-1', 1, 'RECEIVED', false, '{}'::jsonb)"
    )
    async with engine.begin() as conn:
        await conn.execute(insert)


async def test_provider_responses_store_raw_payload(repo: CaseRepository) -> None:
    case = await repo.create_case("APP-1", _raw())
    payload = {"flood_zone": "AE", "nested": {"x": [1, 2]}}
    await repo.add_provider_response(case.case_id, "flood", payload)
    rows = await repo.list_provider_responses(case.case_id)
    assert [(r.provider, r.payload) for r in rows] == [("flood", payload)]


async def test_resume_keeps_the_same_case_id(repo: CaseRepository, test_db_url: str) -> None:
    """A crash-resume continues the checkpointed thread; it never creates a new case."""
    from typing import TypedDict

    from langgraph.graph import END, START, StateGraph

    from underwriting.db.checkpointer import open_checkpointer, thread_config

    class S(TypedDict):
        steps: list[str]

    calls: list[str] = []

    def a(state: S) -> S:
        calls.append("a")
        return {"steps": [*state["steps"], "a"]}

    def b(state: S) -> S:
        calls.append("b")
        return {"steps": [*state["steps"], "b"]}

    case = await repo.create_case("APP-1", _raw())
    config = thread_config(case.case_id)
    assert config["configurable"]["thread_id"] == str(case.case_id)

    async with open_checkpointer(test_db_url) as saver:
        graph = (
            StateGraph(S)
            .add_node("a", a)
            .add_node("b", b)
            .add_edge(START, "a")
            .add_edge("a", "b")
            .add_edge("b", END)
            .compile(checkpointer=saver, interrupt_before=["b"])
        )
        await graph.ainvoke({"steps": []}, config)  # "crash" before b
        assert calls == ["a"]

    async with open_checkpointer(test_db_url) as saver:  # fresh process, same thread
        graph = (
            StateGraph(S)
            .add_node("a", a)
            .add_node("b", b)
            .add_edge(START, "a")
            .add_edge("a", "b")
            .add_edge("b", END)
            .compile(checkpointer=saver)
        )
        result = await graph.ainvoke(None, config)

    assert calls == ["a", "b"]  # a was not re-run
    assert result["steps"] == ["a", "b"]
    assert (await repo.get_current_case("APP-1")) == case  # same case, no new row


async def test_superseded_case_cannot_be_saved(repo: CaseRepository) -> None:
    from underwriting.db.repository import NotCurrentCaseError

    old = await repo.create_case("APP-1", _raw())
    await repo.create_case("APP-1", _raw())
    with pytest.raises(NotCurrentCaseError):
        await repo.save_case(old)


async def test_concurrent_first_requests_yield_one_current_case(repo: CaseRepository) -> None:
    """Two simultaneous first requests for a new application must not surface an
    IntegrityError: they serialize, so the second one supersedes the first."""
    import asyncio

    results = await asyncio.gather(
        *(repo.create_case("APP-NEW", _raw("APP-NEW", notes=str(i))) for i in range(4))
    )
    current = await repo.get_current_case("APP-NEW")
    assert current is not None
    assert sum(1 for c in results if c.case_id == current.case_id) == 1
    # one chain: every case but the first supersedes another
    assert sum(1 for c in results if c.supersedes_case_id is None) == 1


async def test_save_never_rewrites_raw_application(repo: CaseRepository) -> None:
    case = await repo.create_case("APP-1", _raw(notes="as submitted"))
    tampered = case.model_copy(update={"raw_application": _raw(notes="edited by an agent")})
    saved = await repo.save_case(tampered)
    assert saved.raw_application.notes == "as submitted"
    assert (await repo.get_case(case.case_id)).raw_application.notes == "as submitted"  # type: ignore[union-attr]


async def test_resaving_a_decision_refreshes_decided_at(
    repo: CaseRepository, engine: AsyncEngine
) -> None:
    from underwriting.models import Decision, RiskAssessment
    from underwriting.models.enrichment import EnrichedProfile
    from underwriting.models.intake import (
        Address,
        Applicant,
        CoverageRequest,
        IntakeResult,
        NormalizedApplication,
        PropertyDetails,
    )

    app = NormalizedApplication(
        application_id="APP-1",
        applicant=Applicant(full_name="Ada"),
        property=PropertyDetails(
            address=Address(street="1 Main St", city="Austin", state="TX", zip_code="78701")
        ),
        coverage=CoverageRequest(dwelling_limit=400_000, deductible=2_500),
    )
    case = await repo.create_case("APP-1", _raw())
    decided = case.model_copy(
        update={
            "status": CaseStatus.DECIDED,
            "intake": IntakeResult(application=app, completeness=1.0),
            "enrichment": EnrichedProfile(),
            "risk": RiskAssessment.model_validate(
                {"score": 500, "tier": "MODERATE", "scorecard_version": "1"}
            ),
            "decision": Decision.model_validate({"outcome": "APPROVE", "rationale": "ok"}),
        }
    )
    saved = await repo.save_case(decided)

    async def decided_at() -> Any:
        async with engine.connect() as conn:
            return (await conn.execute(text("SELECT decided_at FROM decisions"))).scalar_one()

    first = await decided_at()
    overridden = saved.model_copy(
        update={"decision": Decision.model_validate({"outcome": "DENY", "rationale": "override"})}
    )
    await repo.save_case(overridden)
    assert await decided_at() > first


async def test_fallback_models_survive_save_and_reload(repo: CaseRepository) -> None:
    case = await repo.create_case("APP-1", _raw())
    assert case.fallback_models == []

    saved = await repo.save_case(case.model_copy(update={"fallback_models": ["fallback-m"]}))

    assert saved.fallback_models == ["fallback-m"]
    assert (await repo.get_case(case.case_id)) == saved
