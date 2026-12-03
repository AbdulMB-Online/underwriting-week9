"""LLM error taxonomy. `retryable` drives the retry-then-escalate policy (ticket [17])."""


class LLMError(Exception):
    """Base class. Non-retryable by default (e.g. auth or bad request)."""

    retryable: bool = False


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
