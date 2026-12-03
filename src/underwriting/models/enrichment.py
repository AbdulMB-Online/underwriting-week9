"""Enrichment contracts: vendor findings reconciled against the application."""

from enum import StrEnum

from pydantic import Field

from underwriting.models.base import Contract
from underwriting.models.intake import PriorClaim


class SourceStatus(StrEnum):
    OK = "OK"
    FAILED = "FAILED"
    MISSING = "MISSING"


class SourceProvenance(Contract):
    """Where a piece of enrichment data came from; `response_ref` points at the raw payload."""

    source: str
    status: SourceStatus
    response_ref: str | None = None
    latency_ms: float | None = Field(default=None, ge=0)


class Discrepancy(Contract):
    field: str
    self_reported: str | None
    vendor_value: str | None
    resolution: str


class EnrichedProfile(Contract):
    """Written to `CaseState.enrichment` by `enrichment_agent`."""

    flood_zone: str | None = None
    wildfire_score: int | None = Field(default=None, ge=0, le=100)
    ppc_class: int | None = Field(default=None, ge=1, le=10)
    replacement_cost: int | None = Field(default=None, gt=0)
    vendor_roof_age_years: int | None = Field(default=None, ge=0)
    insurance_score_band: str | None = None
    vendor_claims: list[PriorClaim] = Field(default_factory=list)
    discrepancies: list[Discrepancy] = Field(default_factory=list)
    provenance: list[SourceProvenance] = Field(default_factory=list)
    data_gaps: list[str] = Field(default_factory=list)
