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
from underwriting.db.checkpointer import thread_config
from underwriting.llm import LLMClient
from underwriting.models import CaseState, CaseStatus
from underwriting.providers import VendorClients
from underwriting.tracing import Tracer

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
        if state.intake is None:
            raise ValueError("enrichment needs the intake result")
        application = state.intake.application
        async with tracer.span(
            state.case_id,
            "enrichment_agent",
            input=application,
            application_id=state.application_id,
        ) as span:
            result = await enrichment_agent(application, span.wrap(llm), providers)
            span.set_output(result.profile)
        return {"enrichment": result.profile, "status": CaseStatus.ENRICHED}

    builder = StateGraph(CaseState)
    builder.add_node("intake", intake_node)
    builder.add_node("enrichment", enrichment_node)
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "enrichment")
    builder.add_edge("enrichment", END)
    return builder.compile(checkpointer=checkpointer)


async def run_pipeline(graph: CaseGraph, case: CaseState) -> CaseState:
    """Run `case` through the graph; its checkpoint thread is the case_id."""
    config = cast(RunnableConfig, thread_config(case.case_id))
    out = await graph.ainvoke(case, config=config, version="v1")
    return out if isinstance(out, CaseState) else CaseState.model_validate(out)
