"""Known input and scripted model outputs shared by the pipeline unit and integration tests."""

from underwriting.models import RawApplication

RAW = RawApplication(
    application_id="APP-UNDISCLOSED-CLAIM",
    structured={
        "applicant": {"full_name": "  jordan RIVERA "},
        "property": {
            "address": {
                "street": "412 maple ridge dr.",
                "city": "columbus",
                "state": "Ohio",
                "zip_code": "43215",
            },
            "year_built": 2005,
            "square_feet": 2100,
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
    },
)

INTAKE_OUT = {
    "application": {
        "application_id": "APP-UNDISCLOSED-CLAIM",
        "applicant": {"full_name": "Jordan Rivera"},
        "property": {
            "address": {
                "street": "412 Maple Ridge Dr",
                "city": "Columbus",
                "state": "OH",
                "zip_code": "43215",
            },
            "year_built": 2005,
            "square_feet": 2100,
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
    },
    "completeness": 1.0,
    "issues": [],
}
ENRICHMENT_OUT = {
    "discrepancies": [
        {
            "field": "claims",
            "self_reported": "none",
            "vendor_value": "2023 WATER $31,000",
            "resolution": "Undisclosed vendor claim; refer.",
        }
    ]
}
RISK_OUT = {
    "factors": [],
    "summary": "Undisclosed 2023 water claim drives the risk.",
    "adjustment": None,
}
RECOMMENDATION_OUT = {
    "outcome": "APPROVE",
    "rationale": "Low risk score; the one undisclosed claim is handled by a condition.",
    "reasons": ["Risk score 180 is in the LOW tier"],
    "conditions": ["Applicant to confirm the 2023 water claim in writing"],
    "adverse_action_codes": [],
}
