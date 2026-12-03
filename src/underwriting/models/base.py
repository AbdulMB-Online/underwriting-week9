"""Shared base for every agent input/output contract."""

from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    """Strict base: unknown fields are rejected so LLM output drift fails loudly."""

    model_config = ConfigDict(extra="forbid")
