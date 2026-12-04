"""The pipeline graph: one node per agent, each a thin traced wrapper over a plain agent function.

State is `CaseState` itself. A node reads the slice its agent needs, runs the agent inside a
tracer span and returns only the fields it owns; LangGraph merges them and, when a checkpointer
is given, snapshots the case after every node (thread_id = case_id).
"""

from collections.abc import Callable, Coroutine
from typing import Any, Protocol, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer

from underwriting.agents.enrichment import enrichment_agent
from underwriting.agents.intake import intake_agent
from underwriting.agents.recommendation import recommendation_agent
from underwriting.agents.risk import risk_scoring_agent
from underwriting.db.checkpointer import thread_config
from underwriting.llm import LLMClient
from underwriting.models import CaseState, CaseStatus
from underwriting.pipeline.resilience import FaultInjector, RetryPolicy
from underwriting.providers import VendorClients
from underwriting.tracing import Tracer
from underwriting.tracing.tracer import ActiveSpan

# Deliberate, see docs/design.md: (1) a node that keeps failing is retried with backoff, then the
# graph routes to `escalate_to_human` (section 6); nothing escapes `run_pipeline`. (2) span inputs
# and outputs hold applicant data in full because the lab requires them and the data is
# synthetic; redaction is a precondition for real data (section 5).
_MAX_REASON_CHARS = 500
type Update = Coroutine[Any, Any, dict[str, Any]]
type Body = Callable[[CaseState, int], Update]


class _Node(Protocol):
    # LangGraph's node protocol names its parameter `state`; a bare Callable would not match.
    def __call__(self, state: CaseState) -> Update: ...


def _fallback_update(state: CaseState, span: ActiveSpan) -> dict[str, Any]:
    """`fallback_models` update for a node whose span used the fallback; empty otherwise."""
    if not span.used_fallback:
        return {}
    return {"fallback_models": sorted({*state.fallback_models, *span.fallback_models})}


type CaseGraph = CompiledStateGraph[CaseState, None, CaseState, CaseState]


def build_graph(
    *,
    llm: LLMClient,
    providers: VendorClients,
    tracer: Tracer,
    checkpointer: Checkpointer = None,
    retry: RetryPolicy | None = None,
    faults: FaultInjector | None = None,
) -> CaseGraph:
    policy = retry or RetryPolicy()
    injector = faults or FaultInjector()

    def guarded(agent: str, body: Body) -> _Node:
        """Run `body` with retry; when it cannot succeed, return the ESCALATED update instead."""

        async def node(state: CaseState) -> dict[str, Any]:
            attempt = 1
            while True:
                try:
                    return await body(state, attempt)
                except Exception as exc:
                    if attempt >= policy.max_attempts or not policy.is_retryable(exc):
                        update: dict[str, Any] = {
                            "status": CaseStatus.ESCALATED,
                            "escalation_reason": _reason(agent, attempt, exc),
                        }
                        model = getattr(exc, "model", None)
                        if model and getattr(exc, "fallback", False):
                            # the fallback spent tokens on this step even though it failed
                            update["fallback_models"] = sorted({*state.fallback_models, model})
                        return update
                    attempt += 1
                    await policy.sleep(policy.delay_before(attempt))

        return node

    async def intake_body(state: CaseState, attempt: int) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "intake_agent",
            input=state.raw_application,
            application_id=state.application_id,
            attempt=attempt,
        ) as span:
            injector.check("intake_agent", state.application_id)
            result = await intake_agent(state.raw_application, span.wrap(llm))
            span.set_output(result)
        return {
            **{"intake": result, "status": CaseStatus.INTAKE_DONE},
            **_fallback_update(state, span),
        }

    async def enrichment_body(state: CaseState, attempt: int) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "enrichment_agent",
            input=state.intake.application if state.intake else None,
            application_id=state.application_id,
            attempt=attempt,
        ) as span:
            injector.check("enrichment_agent", state.application_id)
            if state.intake is None:
                raise ValueError("enrichment is missing the intake result")
            result = await enrichment_agent(state.intake.application, span.wrap(llm), providers)
            span.set_output(result.profile)
        return {
            **{"enrichment": result.profile, "status": CaseStatus.ENRICHED},
            **_fallback_update(state, span),
        }

    async def risk_body(state: CaseState, attempt: int) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "risk_scoring_agent",
            input={
                "application": state.intake.application if state.intake else None,
                "enrichment": state.enrichment,
            },
            application_id=state.application_id,
            attempt=attempt,
        ) as span:
            injector.check("risk_scoring_agent", state.application_id)
            if state.intake is None:
                raise ValueError("risk scoring is missing the intake result")
            if state.enrichment is None:
                raise ValueError("risk scoring is missing the enrichment result")
            result = await risk_scoring_agent(
                state.intake.application, state.enrichment, span.wrap(llm)
            )
            span.set_output(result)
        return {"risk": result, "status": CaseStatus.SCORED, **_fallback_update(state, span)}

    async def recommendation_body(state: CaseState, attempt: int) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "recommendation_agent",
            input={
                "intake": state.intake,
                "enrichment": state.enrichment,
                "risk": state.risk,
            },
            application_id=state.application_id,
            attempt=attempt,
        ) as span:
            injector.check("recommendation_agent", state.application_id)
            if state.intake is None:
                raise ValueError("recommendation is missing the intake result")
            if state.enrichment is None:
                raise ValueError("recommendation is missing the enrichment result")
            if state.risk is None:
                raise ValueError("recommendation is missing the risk result")
            result = await recommendation_agent(
                state.intake, state.enrichment, state.risk, span.wrap(llm)
            )
            span.set_output(result)
        return {
            **{"decision": result, "status": CaseStatus.DECIDED},
            **_fallback_update(state, span),
        }

    async def escalate_node(state: CaseState) -> dict[str, Any]:
        """Terminal step of a failed case: a traced, visible hand-off to a human reviewer."""
        async with tracer.span(
            state.case_id,
            "escalate_to_human",
            input={"status": state.status, "escalation_reason": state.escalation_reason},
            application_id=state.application_id,
        ) as span:
            span.set_output({"queue": "human_review", "reason": state.escalation_reason})
        return {}

    def route(next_node: str) -> Callable[[CaseState], str]:
        def _route(state: CaseState) -> str:
            return "escalate_to_human" if state.status is CaseStatus.ESCALATED else next_node

        return _route

    builder = StateGraph(CaseState)
    builder.add_node("intake", guarded("intake_agent", intake_body))
    builder.add_node("enrichment", guarded("enrichment_agent", enrichment_body))
    builder.add_node("risk", guarded("risk_scoring_agent", risk_body))
    builder.add_node("recommendation", guarded("recommendation_agent", recommendation_body))
    builder.add_node("escalate_to_human", escalate_node)
    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake", route("enrichment"), ["enrichment", "escalate_to_human"]
    )
    builder.add_conditional_edges("enrichment", route("risk"), ["risk", "escalate_to_human"])
    builder.add_conditional_edges(
        "risk", route("recommendation"), ["recommendation", "escalate_to_human"]
    )
    builder.add_conditional_edges("recommendation", route(END), [END, "escalate_to_human"])
    builder.add_edge("escalate_to_human", END)
    return builder.compile(checkpointer=checkpointer)


def _reason(agent: str, attempts: int, exc: Exception) -> str:
    text = " ".join(f"{type(exc).__name__}: {exc}".split())
    if len(text) > _MAX_REASON_CHARS:
        text = text[: _MAX_REASON_CHARS - 1] + "…"
    plural = "attempt" if attempts == 1 else "attempts"
    return f"{agent} failed after {attempts} {plural}: {text}"


def _as_case(values: Any) -> CaseState:
    return values if isinstance(values, CaseState) else CaseState.model_validate(values)


async def run_pipeline(graph: CaseGraph, case: CaseState) -> CaseState:
    """Run `case` through the graph; its checkpoint thread is the case_id.

    Idempotent per case: with a checkpointer, a thread with pending nodes (an earlier run
    failed or was interrupted) resumes from the last completed node, and a finished thread
    returns its stored case. Neither repeats an LLM call that already succeeded. A finished
    case id never reruns, even if the caller passes changed application data; amending an
    application would need a new case version.
    """
    config = cast(RunnableConfig, thread_config(case.case_id))
    if graph.checkpointer is None:
        return _as_case(await graph.ainvoke(case, config=config, version="v1"))

    snapshot = await graph.aget_state(config)
    if snapshot.created_at is None:  # no checkpoint yet: a new case
        return _as_case(await graph.ainvoke(case, config=config, version="v1"))
    if snapshot.next:  # resume after the last completed node
        return _as_case(await graph.ainvoke(None, config=config, version="v1"))
    return _as_case(snapshot.values)
