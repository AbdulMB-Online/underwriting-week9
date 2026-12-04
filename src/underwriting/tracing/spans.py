"""Span schema: one record per agent step attempt, always keyed by `case_id`."""

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class SpanRecord(BaseModel):
    case_id: UUID  # required: spans are never keyed by application_id (design.md 3a)
    agent_name: str
    input: Any | None = None
    output: Any | None = None
    started_at: datetime
    duration_ms: int = Field(ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    status: SpanStatus = SpanStatus.OK
    attempt: int = Field(default=1, ge=1)
    error: str | None = None
    model: str | None = None  # the model that answered; None when the step made no LLM call
    fallback: bool = False  # True when a fallback model answered any call of the step
