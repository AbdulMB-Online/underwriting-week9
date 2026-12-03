"""Deterministic, versioned scorecard (config/scorecard.yaml). No LLM involvement.

`Scorecard.score` turns the normalized application and enriched profile into per-factor
points and referral triggers. The same inputs and scorecard version always give the same result.
"""

import re
from functools import cache
from pathlib import Path

import yaml
from pydantic import Field, model_validator

from underwriting.models.base import Contract
from underwriting.models.enrichment import EnrichedProfile
from underwriting.models.intake import NormalizedApplication, Occupancy, PriorClaim
from underwriting.models.risk import ReferralTrigger, RiskTier

# repo root = src/underwriting/scorecard.py -> parents[2]
DEFAULT_SCORECARD_PATH = Path(__file__).resolve().parents[2] / "config" / "scorecard.yaml"


_UNSAFE = re.compile(r"[<>\x00-\x1f\x7f]+")


def clean_text(value: str, limit: int = 40) -> str:
    """Make untrusted free text safe to show a model: no tags, no line breaks, bounded length."""
    return _UNSAFE.sub(" ", value).strip()[:limit]


class Band(Contract):
    min: int
    points: int


class ClaimRules(Contract):
    per_claim: int
    large_claim_threshold: int
    large_claim_extra: int
    undisclosed_per_claim: int


class TierRule(Contract):
    min: int
    tier: RiskTier


class Bands(Contract):
    year_built: list[Band]
    roof_age: list[Band]
    wildfire: list[Band]
    ppc_class: list[Band]
    wind_hail: list[Band]


class FactorScore(Contract):
    factor: str
    points: int
    detail: str


class ScorecardResult(Contract):
    """Deterministic output: factor points (before any LLM adjustment) plus triggers."""

    factors: list[FactorScore]
    triggers: list[ReferralTrigger] = Field(default_factory=list)

    @property
    def base_score(self) -> int:
        return sum(f.points for f in self.factors)


class Scorecard(Contract):
    version: str
    max_adjustment: int = Field(ge=0)
    unknown_penalty: int
    default_flood_points: int
    default_insurance_score_points: int
    bands: Bands
    wind_hail_coastal_points: int
    flood_zone: dict[str, int]
    hard_stop_flood_zones: list[str]
    insurance_score: dict[str, int]
    occupancy: dict[Occupancy, int]
    hard_stop_occupancy: list[Occupancy]
    hard_stop_ppc_classes: list[int]
    claims: ClaimRules
    tiers: list[TierRule]

    @model_validator(mode="after")
    def _check_consistency(self) -> "Scorecard":
        if not self.tiers or min(t.min for t in self.tiers) > 0:
            raise ValueError("tiers must be non-empty and include a tier with min 0")
        for name, bands in self.bands.model_dump().items():
            if not bands or min(b["min"] for b in bands) > 0:
                raise ValueError(f"bands.{name} needs a catch-all band with min <= 0")
        unscored = [z for z in self.hard_stop_flood_zones if z.upper() not in self.flood_zone]
        if unscored:
            raise ValueError(f"hard-stop flood zones missing from flood_zone: {unscored}")
        unscored_occ = [o for o in self.hard_stop_occupancy if o not in self.occupancy]
        if unscored_occ:
            raise ValueError(f"hard-stop occupancy missing from occupancy: {unscored_occ}")
        bad_ppc = [c for c in self.hard_stop_ppc_classes if not 1 <= c <= 10]
        if bad_ppc:
            raise ValueError(f"hard_stop_ppc_classes must be PPC classes 1-10, got {bad_ppc}")
        return self

    def tier_rank(self, tier: RiskTier) -> int:
        """Higher = riskier, ordered by each tier's minimum score."""
        return next(r.min for r in self.tiers if r.tier is tier)

    def tier_for(self, score: int) -> RiskTier:
        for rule in sorted(self.tiers, key=lambda r: r.min, reverse=True):
            if score >= rule.min:
                return rule.tier
        return min(self.tiers, key=lambda r: r.min).tier

    def score(self, app: NormalizedApplication, profile: EnrichedProfile) -> ScorecardResult:
        factors: list[FactorScore] = []
        triggers: list[ReferralTrigger] = []

        def add(factor: str, points: int, detail: str) -> None:
            factors.append(FactorScore(factor=factor, points=points, detail=detail))

        prop = app.property
        add("year_built", *self._band(self.bands.year_built, prop.year_built, "year built"))

        roofs = [a for a in (prop.roof_age_years, profile.vendor_roof_age_years) if a is not None]
        add("roof_age", *self._band(self.bands.roof_age, max(roofs) if roofs else None, "roof age"))

        zone = (profile.flood_zone or "").strip().upper() or None
        if zone is None:
            add("flood_zone", self.unknown_penalty, "flood zone unknown")
        else:
            pts = self.flood_zone.get(zone, self.default_flood_points)
            add("flood_zone", pts, f"flood zone {zone}")
            if zone in self.hard_stop_flood_zones:
                triggers.append(
                    ReferralTrigger(
                        code="FLOOD_VELOCITY_ZONE",
                        description=f"Property is in FEMA flood zone {zone}.",
                        hard_stop=True,
                    )
                )

        add("wildfire", *self._band(self.bands.wildfire, profile.wildfire_score, "wildfire score"))
        add("ppc_class", *self._band(self.bands.ppc_class, profile.ppc_class, "PPC class"))
        if profile.ppc_class in self.hard_stop_ppc_classes:
            triggers.append(
                ReferralTrigger(
                    code=f"PPC_CLASS_{profile.ppc_class}",
                    description=(
                        f"ISO PPC class {profile.ppc_class}: no recognised fire protection."
                    ),
                    hard_stop=True,
                )
            )

        wind_pts, wind_detail = self._band(
            self.bands.wind_hail, profile.wind_hail_score, "wind/hail score"
        )
        if profile.wind_hail_coastal:
            wind_pts += self.wind_hail_coastal_points
            wind_detail += ", coastal"
        add("wind_hail", wind_pts, wind_detail)

        band = profile.insurance_score_band
        if band is None:
            add("insurance_score", self.unknown_penalty, "insurance score unknown")
        else:
            default = self.default_insurance_score_points
            add(
                "insurance_score",
                self.insurance_score.get(band.upper(), default),
                f"insurance score {band}",
            )

        prior, undisclosed = self._claims(app, profile)
        rules = self.claims
        claim_pts = sum(
            rules.per_claim
            + (rules.large_claim_extra if c.amount > rules.large_claim_threshold else 0)
            for c in prior
        )
        add("prior_claims", claim_pts, f"{len(prior)} prior claim(s)")
        add(
            "undisclosed_claims",
            rules.undisclosed_per_claim * len(undisclosed),
            f"{len(undisclosed)} vendor claim(s) not on the application",
        )
        if undisclosed:
            listing = ", ".join(
                f"{c.year} {clean_text(c.peril)} ${c.amount:,}" for c in undisclosed
            )
            triggers.append(
                ReferralTrigger(
                    code="UNDISCLOSED_CLAIM",
                    description=f"Vendor claim(s) not on the application: {listing}.",
                )
            )

        add("occupancy", self.occupancy.get(prop.occupancy, 0), f"occupancy {prop.occupancy}")
        if prop.occupancy in self.hard_stop_occupancy:
            triggers.append(
                ReferralTrigger(
                    code=f"{prop.occupancy.value}_OCCUPANCY",
                    description=f"Property occupancy is {prop.occupancy.value}.",
                    hard_stop=True,
                )
            )

        # Gaps on fields scored above already carry the unknown penalty in their own factor.
        gaps = len({g for g in profile.data_gaps if g not in _SCORED_GAP_FIELDS})
        add("data_gaps", gaps * self.unknown_penalty, f"{gaps} other vendor data gap(s)")

        rc = profile.replacement_cost
        if rc is not None and app.coverage.dwelling_limit > rc:
            triggers.append(
                ReferralTrigger(
                    code="COVERAGE_EXCEEDS_REPLACEMENT_COST",
                    description=(
                        f"Dwelling limit ${app.coverage.dwelling_limit:,} is above the "
                        f"estimated replacement cost ${rc:,}."
                    ),
                )
            )
        return ScorecardResult(factors=factors, triggers=triggers)

    def _band(self, bands: list[Band], value: int | None, label: str) -> tuple[int, str]:
        if value is None:
            return self.unknown_penalty, f"{label} unknown"
        for b in sorted(bands, key=lambda b: b.min, reverse=True):
            if value >= b.min:
                return b.points, f"{label} {value}"
        return 0, f"{label} {value}"

    @staticmethod
    def _claims(
        app: NormalizedApplication, profile: EnrichedProfile
    ) -> tuple[list[PriorClaim], list[PriorClaim]]:
        """(all known claims, vendor claims missing from the application)."""

        def key(c: PriorClaim) -> tuple[int, str]:
            return c.year, c.peril.strip().upper()

        def unique(claims: list[PriorClaim]) -> list[PriorClaim]:
            return list({key(c): c for c in reversed(claims)}.values())[::-1]

        vendor_claims = unique(profile.vendor_claims)
        disclosed_claims = unique(app.self_disclosed_claims)
        disclosed = {key(c) for c in disclosed_claims}
        vendor = {key(c) for c in vendor_claims}
        undisclosed = [c for c in vendor_claims if key(c) not in disclosed]
        extra = [c for c in disclosed_claims if key(c) not in vendor]
        return [*vendor_claims, *extra], undisclosed


# Profile fields the scorecard scores directly; a gap in one is penalised in that factor.
_SCORED_GAP_FIELDS = frozenset(
    {"flood_zone", "wildfire_score", "ppc_class", "wind_hail_score", "insurance_score_band"}
)


@cache
def _load(path: Path) -> Scorecard:
    return Scorecard.model_validate(yaml.safe_load(path.read_text()))


def load_scorecard(path: Path | None = None) -> Scorecard:
    """Load the scorecard from `path`, else the repo's config/scorecard.yaml (cached)."""
    return _load(path or DEFAULT_SCORECARD_PATH)
