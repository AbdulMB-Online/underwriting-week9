"""Intake contracts: raw application in, normalized application + issues out."""

from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import Field

from underwriting.models.base import Contract


class RawApplication(Contract):
    """The application exactly as received: structured JSON plus free-text notes."""

    application_id: str
    structured: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class Occupancy(StrEnum):
    OWNER_OCCUPIED = "OWNER_OCCUPIED"
    SECONDARY = "SECONDARY"
    RENTAL = "RENTAL"
    VACANT = "VACANT"


class Address(Contract):
    street: str
    city: str
    state: str = Field(min_length=2, max_length=2)
    zip_code: str


class Applicant(Contract):
    full_name: str
    date_of_birth: date | None = None
    email: str | None = None


class PropertyDetails(Contract):
    address: Address
    year_built: int | None = Field(default=None, ge=1600, le=2100)
    square_feet: int | None = Field(default=None, gt=0)
    roof_material: str | None = None
    roof_age_years: int | None = Field(default=None, ge=0)
    construction_type: str | None = None
    occupancy: Occupancy = Occupancy.OWNER_OCCUPIED


class CoverageRequest(Contract):
    dwelling_limit: int = Field(gt=0)
    deductible: int = Field(ge=0)
    wind_hail_deductible_pct: float | None = Field(default=None, ge=0, le=100)


class PriorClaim(Contract):
    year: int
    peril: str
    amount: int = Field(ge=0)


class PriorInsurance(Contract):
    carrier: str | None = None
    lapse_days: int = Field(default=0, ge=0)


class NormalizedApplication(Contract):
    application_id: str
    applicant: Applicant
    property: PropertyDetails
    coverage: CoverageRequest
    prior_insurance: PriorInsurance = Field(default_factory=PriorInsurance)
    self_disclosed_claims: list[PriorClaim] = Field(default_factory=list)


class IssueSeverity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    BLOCKING = "BLOCKING"


class IntakeIssue(Contract):
    field: str
    severity: IssueSeverity
    message: str


class IntakeResult(Contract):
    """Written to `CaseState.intake` by `intake_agent`."""

    application: NormalizedApplication
    completeness: float = Field(ge=0, le=1)
    issues: list[IntakeIssue] = Field(default_factory=list)
