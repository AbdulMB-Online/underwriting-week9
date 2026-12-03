"""LLM abstraction: protocol, fake, Foundry client, pricing."""

from underwriting.llm.client import LLMClient, StructuredResult, TextResult, TokenUsage
from underwriting.llm.errors import (
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedError,
)
from underwriting.llm.fake import FakeLLM
from underwriting.llm.foundry import FoundryLLMClient
from underwriting.llm.pricing import Pricing, PricingNotConfiguredError, load_pricing

__all__ = [
    "FakeLLM",
    "FoundryLLMClient",
    "LLMClient",
    "LLMError",
    "LLMSchemaError",
    "LLMTimeoutError",
    "LLMTransientError",
    "LLMTruncatedError",
    "Pricing",
    "PricingNotConfiguredError",
    "StructuredResult",
    "TextResult",
    "TokenUsage",
    "load_pricing",
]
