"""LLM abstraction: protocol, fake, Foundry and OpenAI clients, fallback composite, pricing."""

from underwriting.llm.client import LLMClient, StructuredResult, TextResult, TokenUsage
from underwriting.llm.errors import (
    LLMError,
    LLMSchemaError,
    LLMTimeoutError,
    LLMTransientError,
    LLMTruncatedError,
)
from underwriting.llm.factory import build_llm
from underwriting.llm.fake import FakeLLM, OutageLLM
from underwriting.llm.fallback import FallbackLLMClient
from underwriting.llm.foundry import FoundryLLMClient
from underwriting.llm.openai_client import OpenAILLMClient
from underwriting.llm.pricing import Pricing, PricingNotConfiguredError, load_pricing

__all__ = [
    "FakeLLM",
    "FallbackLLMClient",
    "FoundryLLMClient",
    "LLMClient",
    "LLMError",
    "LLMSchemaError",
    "LLMTimeoutError",
    "LLMTransientError",
    "LLMTruncatedError",
    "OpenAILLMClient",
    "OutageLLM",
    "Pricing",
    "PricingNotConfiguredError",
    "StructuredResult",
    "TextResult",
    "TokenUsage",
    "build_llm",
    "load_pricing",
]
