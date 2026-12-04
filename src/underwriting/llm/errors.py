"""LLM error taxonomy. `retryable` drives the retry-then-escalate policy (ticket [17])."""

from underwriting.llm.client import TokenUsage


class LLMError(Exception):
    """Base class. Non-retryable by default (e.g. auth or bad request).

    `usage` is set when the model did answer but the answer was unusable, so tracing and cost
    analysis still count the tokens that were spent. `model` names the model that spent them, and
    `fallback` says the error came from the fallback model, so cost and audit stay correct.
    """

    retryable: bool = False

    def __init__(
        self,
        *args: object,
        usage: TokenUsage | None = None,
        model: str | None = None,
        fallback: bool = False,
    ) -> None:
        super().__init__(*args)
        self.usage = usage
        self.model = model
        self.fallback = fallback


class LLMTransientError(LLMError):
    """Rate limit, 5xx or connection problem: worth retrying."""

    retryable = True


class LLMTimeoutError(LLMTransientError):
    """The call exceeded its time budget."""


class LLMTruncatedError(LLMError):
    """Output hit max_tokens and is incomplete. A retry hits the same limit: not retryable."""


class LLMSchemaError(LLMError):
    """The model's output did not match the requested schema: worth retrying."""

    retryable = True
