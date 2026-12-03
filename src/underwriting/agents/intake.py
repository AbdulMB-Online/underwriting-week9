"""intake_agent: normalize and validate a raw application, flag missing or inconsistent data.

LLM step: normalize the address and text fields, extract the typed application, judge
completeness and flag issues. Deterministic parts: schema validation (via the structured
call), the application_id always comes from the input, and a backstop flags rating-critical
fields that are still missing so a model omission cannot hide them.
"""

import json

from underwriting.llm import LLMClient
from underwriting.models.intake import (
    IntakeIssue,
    IntakeResult,
    IssueSeverity,
    NormalizedApplication,
    RawApplication,
)

SYSTEM_PROMPT = """You are the intake step of a homeowner's (HO-3) insurance underwriting pipeline.
You receive a raw application (structured JSON plus free-text notes) and return a normalized one.

Rules:
- Normalize: trim whitespace, proper-case names, streets and cities, 2-letter uppercase US state
  codes, lowercase emails, ISO dates, integers for money, square feet and years.
- Extract only what the application states. Never invent or guess a value; leave it null or
  omit it when it is missing.
- Use the free-text notes for context (and for claims or details they disclose), but do not
  override explicit structured values without raising an issue.
- Report every missing or inconsistent field in `issues`, using dotted field paths such as
  `property.year_built`. Severity: INFO (minor), WARNING (rating-relevant data missing or
  doubtful), BLOCKING (application cannot be underwritten as submitted).
- `completeness` is the fraction (0 to 1) of the information needed to underwrite that is present.
"""

# Fields the downstream scorecard needs; a gap in any of them is always at least a WARNING.
_REQUIRED_FOR_RATING = ("year_built", "square_feet")
# Completeness cap: each missing rating field lowers the ceiling by this much.
_MISSING_PENALTY = 0.1


def _build_prompt(raw: RawApplication) -> str:
    return (
        f"application_id: {raw.application_id}\n\n"
        f"structured:\n{json.dumps(raw.structured, indent=2, sort_keys=True)}\n\n"
        f"notes:\n{raw.notes or '(none)'}\n"
    )


def _backstop(app: NormalizedApplication, result: IntakeResult) -> IntakeResult:
    flagged = {i.field for i in result.issues}
    issues = list(result.issues)
    missing = 0
    for name in _REQUIRED_FOR_RATING:
        if getattr(app.property, name) is None:
            missing += 1
            path = f"property.{name}"
            if path not in flagged:
                issues.append(
                    IntakeIssue(
                        field=path,
                        severity=IssueSeverity.WARNING,
                        message=f"{name} is missing and is needed for rating.",
                    )
                )
    ceiling = 1 - missing * _MISSING_PENALTY
    return result.model_copy(
        update={"issues": issues, "completeness": min(result.completeness, ceiling)}
    )


async def intake_agent(raw: RawApplication, llm: LLMClient) -> IntakeResult:
    """Normalize `raw` with one LLM call and return the validated `IntakeResult`.

    Raises LLMSchemaError if the model output does not match the contract.
    """
    out = await llm.structured(
        system=SYSTEM_PROMPT, prompt=_build_prompt(raw), output_model=IntakeResult
    )
    result = out.parsed
    app = result.application.model_copy(update={"application_id": raw.application_id})
    result = result.model_copy(update={"application": app})
    return _backstop(app, result)
