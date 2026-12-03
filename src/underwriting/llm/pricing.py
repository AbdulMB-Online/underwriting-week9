"""Token pricing loaded from config/pricing.yaml. Prices are supplied by the user, never guessed."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from underwriting.llm.client import TokenUsage

DEFAULT_PRICING_PATH = Path("config/pricing.yaml")


class PricingNotConfiguredError(RuntimeError):
    """Raised when a cost is requested but the per-token prices are not filled in."""


class Pricing(BaseModel):
    model: str
    currency: str = "USD"
    input_per_million_tokens: float | None = Field(default=None, ge=0)
    output_per_million_tokens: float | None = Field(default=None, ge=0)

    @property
    def configured(self) -> bool:
        return self.input_per_million_tokens is not None and (
            self.output_per_million_tokens is not None
        )

    def cost(self, usage: TokenUsage) -> float:
        if self.input_per_million_tokens is None or self.output_per_million_tokens is None:
            raise PricingNotConfiguredError(
                "set input_per_million_tokens and output_per_million_tokens in config/pricing.yaml"
            )
        return (
            usage.input_tokens * self.input_per_million_tokens
            + usage.output_tokens * self.output_per_million_tokens
        ) / 1_000_000


def load_pricing(path: Path = DEFAULT_PRICING_PATH) -> Pricing:
    data = yaml.safe_load(path.read_text())
    return Pricing.model_validate(data)
