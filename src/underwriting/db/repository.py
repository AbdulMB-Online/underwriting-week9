"""Case-record repository: optimistic versioning and re-request supersession (design.md 3a)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from underwriting.db.tables import CaseRow, DecisionRow, ProviderResponseRow
from underwriting.models import CaseState, CaseStatus, RawApplication


class CaseNotFoundError(LookupError):
    pass


class ApplicationOwnedError(RuntimeError):
    """The application's current case belongs to someone else; submitting would supersede it."""


class StaleCaseError(RuntimeError):
    """The case was saved by someone else since it was read."""


class NotCurrentCaseError(RuntimeError):
    """A superseded case is an audit record and can no longer be written."""


@dataclass(frozen=True)
class ProviderResponse:
    provider: str
    payload: Any
    received_at: datetime


def _to_state(row: CaseRow) -> CaseState:
    return CaseState.model_validate(
        {
            "case_id": row.case_id,
            "application_id": row.application_id,
            "version": row.version,
            "created_at": row.created_at,
            "supersedes_case_id": row.supersedes_case_id,
            "superseded_by_case_id": row.superseded_by_case_id,
            "is_current": row.is_current,
            "raw_application": row.raw_application,
            "intake": row.intake,
            "enrichment": row.enrichment,
            "risk": row.risk,
            "decision": row.decision,
            "status": row.status,
            "escalation_reason": row.escalation_reason,
            "fallback_models": row.fallback_models,
            "submitted_by": row.submitted_by,
        }
    )


def _section(case: CaseState, name: str) -> dict[str, Any] | None:
    value = getattr(case, name)
    return None if value is None else value.model_dump(mode="json")


class CaseRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = session_factory

    async def create_case(
        self,
        application_id: str,
        raw_application: RawApplication,
        submitted_by: str | None = None,
    ) -> CaseState:
        """Create a case. Any current case for the application is superseded in the same
        transaction; its only changes are `is_current` and `superseded_by_case_id`.

        Raises `ApplicationOwnedError` if `submitted_by` is set and the current case is owned by
        a different login. The check shares the transaction and lock with the supersede."""
        async with self._sessions() as session, session.begin():
            # FOR UPDATE locks nothing when the application has no case yet, so serialize
            # all creates for one application on a transaction-scoped advisory lock.
            await session.execute(select(func.pg_advisory_xact_lock(func.hashtext(application_id))))
            previous = (
                await session.execute(
                    select(CaseRow.case_id, CaseRow.submitted_by)
                    .where(CaseRow.application_id == application_id, CaseRow.is_current)
                    .with_for_update()
                )
            ).one_or_none()
            previous_id = None if previous is None else previous.case_id
            # A logged-in submitter may only supersede their own case (a case with no owner
            # counts as someone else's). Callers without a login, such as the batch runner, may.
            if previous is not None and submitted_by not in (None, previous.submitted_by):
                raise ApplicationOwnedError(application_id)
            new = CaseState(
                application_id=application_id,
                raw_application=raw_application,
                supersedes_case_id=previous_id,
                submitted_by=submitted_by,
            )
            # Order matters: free the "one current" slot, insert, then link old -> new
            # (the FK needs the new row to exist).
            if previous_id is not None:
                await session.execute(
                    update(CaseRow).where(CaseRow.case_id == previous_id).values(is_current=False)
                )
            row = CaseRow(
                case_id=new.case_id,
                application_id=new.application_id,
                version=new.version,
                status=new.status.value,
                supersedes_case_id=previous_id,
                is_current=True,
                submitted_by=submitted_by,
                raw_application=raw_application.model_dump(mode="json"),
                created_at=new.created_at,
                updated_at=new.created_at,
            )
            session.add(row)
            await session.flush()
            if previous_id is not None:
                await session.execute(
                    update(CaseRow)
                    .where(CaseRow.case_id == previous_id)
                    .values(superseded_by_case_id=new.case_id)
                )
            return new

    async def get_case(self, case_id: UUID) -> CaseState | None:
        async with self._sessions() as session:
            row = await session.get(CaseRow, case_id)
            return None if row is None else _to_state(row)

    async def list_cases_for_application(self, application_id: str) -> list[CaseState]:
        """Every run of the application, newest first."""
        async with self._sessions() as session:
            rows = await session.scalars(
                select(CaseRow)
                .where(CaseRow.application_id == application_id)
                .order_by(CaseRow.created_at.desc(), CaseRow.case_id)
            )
            return [_to_state(r) for r in rows]

    async def list_cases(
        self, *, submitted_by: str | None = None, current_only: bool = True
    ) -> list[CaseState]:
        """Cases newest first: only current ones by default, optionally one submitter's."""
        query = select(CaseRow).order_by(CaseRow.created_at.desc(), CaseRow.case_id)
        if current_only:
            query = query.where(CaseRow.is_current)
        if submitted_by is not None:
            query = query.where(CaseRow.submitted_by == submitted_by)
        async with self._sessions() as session:
            return [_to_state(r) for r in await session.scalars(query)]

    async def get_current_case(self, application_id: str) -> CaseState | None:
        async with self._sessions() as session:
            row = await session.scalar(
                select(CaseRow).where(CaseRow.application_id == application_id, CaseRow.is_current)
            )
            return None if row is None else _to_state(row)

    async def save_case(self, case: CaseState) -> CaseState:
        """Write the case's sections and status if its version is still the stored one.

        Bumps the version. Link fields and `raw_application` are owned by `create_case` and
        never written here: the original submission is the audit input.
        """
        async with self._sessions() as session, session.begin():
            result = await session.execute(
                update(CaseRow)
                .where(
                    CaseRow.case_id == case.case_id,
                    CaseRow.version == case.version,
                    CaseRow.is_current,
                )
                .values(
                    version=CaseRow.version + 1,
                    status=case.status.value,
                    escalation_reason=case.escalation_reason,
                    fallback_models=case.fallback_models,
                    intake=_section(case, "intake"),
                    enrichment=_section(case, "enrichment"),
                    risk=_section(case, "risk"),
                    decision=_section(case, "decision"),
                    updated_at=func.now(),
                )
                .returning(CaseRow)
            )
            row = result.scalar_one_or_none()
            if row is None:
                await self._explain_failed_save(session, case)
            assert row is not None
            if case.decision is not None and case.status is CaseStatus.DECIDED:
                stmt = pg_insert(DecisionRow).values(
                    case_id=case.case_id,
                    outcome=case.decision.outcome.value,
                    decision=case.decision.model_dump(mode="json"),
                )
                await session.execute(
                    stmt.on_conflict_do_update(
                        index_elements=[DecisionRow.case_id],
                        set_={
                            "outcome": stmt.excluded.outcome,
                            "decision": stmt.excluded.decision,
                            "decided_at": func.now(),
                        },
                    )
                )
            return _to_state(row)

    @staticmethod
    async def _explain_failed_save(session: AsyncSession, case: CaseState) -> None:
        current = await session.get(CaseRow, case.case_id)
        if current is None:
            raise CaseNotFoundError(case.case_id)
        if not current.is_current:
            raise NotCurrentCaseError(f"case {case.case_id} has been superseded")
        raise StaleCaseError(
            f"case {case.case_id}: held version {case.version}, stored {current.version}"
        )

    async def add_provider_response(self, case_id: UUID, provider: str, payload: Any) -> None:
        async with self._sessions() as session, session.begin():
            session.add(ProviderResponseRow(case_id=case_id, provider=provider, payload=payload))

    async def list_provider_responses(self, case_id: UUID) -> list[ProviderResponse]:
        async with self._sessions() as session:
            rows = await session.scalars(
                select(ProviderResponseRow)
                .where(ProviderResponseRow.case_id == case_id)
                .order_by(ProviderResponseRow.id)
            )
            return [ProviderResponse(r.provider, r.payload, r.received_at) for r in rows]
