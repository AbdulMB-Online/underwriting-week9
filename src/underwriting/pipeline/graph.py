"""The pipeline graph: one node per agent, each a thin traced wrapper over a plain agent function.

State is `CaseState` itself. A node reads the slice its agent needs, runs the agent inside a
tracer span and returns only the fields it owns; LangGraph merges them and, when a checkpointer
is given, snapshots the case after every node (thread_id = case_id).
"""

from typing import Any, cast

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
from underwriting.providers import VendorClients
from underwriting.tracing import Tracer

# Deliberate, see docs/design.md: (1) a failing node only raises and records an ERROR span; setting
# ESCALATED and syncing the `cases` row is added with retry-then-escalate (section 6, ticket [17]).
# (2) span inputs and outputs hold applicant data in full because the lab requires them and the
# data is synthetic; redaction is a precondition for real data (section 5).
type CaseGraph = CompiledStateGraph[CaseState, None, CaseState, CaseState]


def build_graph(
    *,
    llm: LLMClient,
    providers: VendorClients,
    tracer: Tracer,
    checkpointer: Checkpointer = None,
) -> CaseGraph:
    async def intake_node(state: CaseState) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "intake_agent",
            input=state.raw_application,
            application_id=state.application_id,
        ) as span:
            result = await intake_agent(state.raw_application, span.wrap(llm))
            span.set_output(result)
        return {"intake": result, "status": CaseStatus.INTAKE_DONE}

    async def enrichment_node(state: CaseState) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "enrichment_agent",
            input=state.intake.application if state.intake else None,
            application_id=state.application_id,
        ) as span:
            if state.intake is None:
                raise ValueError("enrichment is missing the intake result")
            result = await enrichment_agent(state.intake.application, span.wrap(llm), providers)
            span.set_output(result.profile)
        return {"enrichment": result.profile, "status": CaseStatus.ENRICHED}

    async def risk_node(state: CaseState) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "risk_scoring_agent",
            input={
                "application": state.intake.application if state.intake else None,
                "enrichment": state.enrichment,
            },
            application_id=state.application_id,
        ) as span:
            if state.intake is None:
                raise ValueError("risk scoring is missing the intake result")
            if state.enrichment is None:
                raise ValueError("risk scoring is missing the enrichment result")
            result = await risk_scoring_agent(
                state.intake.application, state.enrichment, span.wrap(llm)
            )
            span.set_output(result)
        return {"risk": result, "status": CaseStatus.SCORED}

    async def recommendation_node(state: CaseState) -> dict[str, Any]:
        async with tracer.span(
            state.case_id,
            "recommendation_agent",
            input={
                "intake": state.intake,
                "enrichment": state.enrichment,
                "risk": state.risk,
            },
            application_id=state.application_id,
        ) as span:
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
        return {"decision": result, "status": CaseStatus.DECIDED}

    builder = StateGraph(CaseState)
    builder.add_node("intake", intake_node)
    builder.add_node("enrichment", enrichment_node)
    builder.add_node("risk", risk_node)
    builder.add_node("recommendation", recommendation_node)
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "enrichment")
    builder.add_edge("enrichment", "risk")
    builder.add_edge("risk", "recommendation")
    builder.add_edge("recommendation", END)
    return builder.compile(checkpointer=checkpointer)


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
