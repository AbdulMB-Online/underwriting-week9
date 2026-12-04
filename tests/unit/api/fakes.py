"""An in-memory CaseRepository for API unit tests: same contract as the Postgres one, no DB."""

from uuid import UUID

from underwriting.db.repository import ApplicationOwnedError, CaseNotFoundError, CaseRepository
from underwriting.models import CaseState, RawApplication


class InMemoryCaseRepository(CaseRepository):
    def __init__(self) -> None:  # no session factory: nothing here touches a database
        self.cases: dict[UUID, CaseState] = {}

    def seed(self, case: CaseState) -> CaseState:
        """Put a case in as it is, e.g. one owned by another user."""
        self.cases[case.case_id] = case
        return case

    async def create_case(
        self,
        application_id: str,
        raw_application: RawApplication,
        submitted_by: str | None = None,
    ) -> CaseState:
        previous = self._current(application_id)
        if (
            previous is not None
            and submitted_by is not None
            and previous.submitted_by != submitted_by
        ):
            raise ApplicationOwnedError(application_id)
        new = CaseState(
            application_id=application_id,
            raw_application=raw_application,
            supersedes_case_id=None if previous is None else previous.case_id,
            submitted_by=submitted_by,
        )
        if previous is not None:
            self.cases[previous.case_id] = previous.model_copy(
                update={"is_current": False, "superseded_by_case_id": new.case_id}
            )
        self.cases[new.case_id] = new
        return new

    async def get_case(self, case_id: UUID) -> CaseState | None:
        return self.cases.get(case_id)

    def _current(self, application_id: str) -> CaseState | None:
        return next(
            (c for c in self.cases.values() if c.application_id == application_id and c.is_current),
            None,
        )

    async def get_current_case(self, application_id: str) -> CaseState | None:
        return self._current(application_id)

    async def list_cases_for_application(self, application_id: str) -> list[CaseState]:
        own = [c for c in self.cases.values() if c.application_id == application_id]
        return sorted(own, key=lambda c: c.created_at, reverse=True)

    async def list_cases(
        self, *, submitted_by: str | None = None, current_only: bool = True
    ) -> list[CaseState]:
        found = [
            c
            for c in self.cases.values()
            if (submitted_by is None or c.submitted_by == submitted_by)
            and (c.is_current or not current_only)
        ]
        return sorted(found, key=lambda c: c.created_at, reverse=True)

    async def save_case(self, case: CaseState) -> CaseState:
        if case.case_id not in self.cases:
            raise CaseNotFoundError(case.case_id)
        saved = case.model_copy(update={"version": case.version + 1})
        self.cases[case.case_id] = saved
        return saved
