"""SAN-62: who submitted a case. Real Postgres: the column, the filter and the list order."""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from underwriting.db.repository import CaseRepository
from underwriting.models import CaseState, CaseStatus, RawApplication

pytestmark = pytest.mark.integration


def _raw(application_id: str) -> RawApplication:
    return RawApplication(application_id=application_id, structured={"name": "Ada"})


async def test_the_migration_adds_a_nullable_submitted_by_column(engine: AsyncEngine) -> None:
    async with engine.connect() as conn:
        row = (
            await conn.execute(
                text(
                    "SELECT data_type, is_nullable FROM information_schema.columns "
                    "WHERE table_name = 'cases' AND column_name = 'submitted_by'"
                )
            )
        ).one()

    assert row == ("text", "YES")


async def test_the_submitter_is_stored_and_read_back(repo: CaseRepository) -> None:
    created = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")

    assert created.submitted_by == "applicant"
    fetched = await repo.get_case(created.case_id)
    assert fetched is not None and fetched.submitted_by == "applicant"


async def test_a_case_without_a_submitter_stays_unowned(repo: CaseRepository) -> None:
    created = await repo.create_case("APP-1", _raw("APP-1"))

    assert created.submitted_by is None
    assert (await repo.get_case(created.case_id)) == created


async def test_saving_keeps_the_submitter(repo: CaseRepository) -> None:
    created = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")
    saved = await repo.save_case(created.model_copy(update={"status": CaseStatus.RECEIVED}))

    assert saved.submitted_by == "applicant"


async def test_a_resubmission_is_owned_by_its_own_submitter(repo: CaseRepository) -> None:
    first = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")
    second = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")

    old = await repo.get_case(first.case_id)
    assert old is not None and old.submitted_by == "applicant" and not old.is_current
    assert second.submitted_by == "applicant"


async def test_list_cases_is_newest_first_and_current_only_by_default(
    repo: CaseRepository,
) -> None:
    first = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")
    second = await repo.create_case("APP-2", _raw("APP-2"), submitted_by="other")
    replaced = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")

    current = await repo.list_cases()
    everything = await repo.list_cases(current_only=False)

    assert [c.case_id for c in current] == [replaced.case_id, second.case_id]
    assert [c.case_id for c in everything] == [replaced.case_id, second.case_id, first.case_id]


async def test_list_cases_can_be_limited_to_one_submitter(repo: CaseRepository) -> None:
    mine = await repo.create_case("APP-1", _raw("APP-1"), submitted_by="applicant")
    await repo.create_case("APP-2", _raw("APP-2"), submitted_by="other")
    await repo.create_case("APP-3", _raw("APP-3"))

    listed = await repo.list_cases(submitted_by="applicant")

    assert [c.case_id for c in listed] == [mine.case_id]
    assert all(isinstance(c, CaseState) for c in listed)
