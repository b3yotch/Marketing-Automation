from __future__ import annotations

from langgraph.graph import END, StateGraph

from app.agents.research_agent.nodes import (
    bump_retry_node,
    extract_node,
    route_after_scrape,
    route_after_validation,
    scrape_node,
    validate_node,
)
from app.agents.research_agent.state import ResearchState


def _add_extraction_nodes(graph: StateGraph) -> None:
    """The LLM half of Agent 1: extract -> validate -> (bump_retry -> extract)."""
    graph.add_node("extract", extract_node)
    graph.add_node("validate", validate_node)
    graph.add_node("bump_retry", bump_retry_node)
    graph.add_edge("extract", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validation,
        {"done": END, "retry": "bump_retry"},
    )
    graph.add_edge("bump_retry", "extract")


def build_research_graph():
    """
    scrape -+-> extract -> validate -+-> END  (valid, or retries exhausted)
            |                ^                |
            | (scrape failed)|                v
            +------> END     +--- bump_retry <-+ (invalid, retries remain)

    Kept as the single-entry graph for callers that want the whole agent. The
    pipeline invokes the scrape node directly (so Playwright runs outside the GPU
    lease) and then uses `research_extraction_graph` below for the LLM half.
    """
    graph = StateGraph(ResearchState)

    graph.add_node("scrape", scrape_node)
    _add_extraction_nodes(graph)

    graph.set_entry_point("scrape")
    graph.add_conditional_edges(
        "scrape",
        route_after_scrape,
        {"ok": "extract", "failed": END},
    )

    return graph.compile()


def build_research_extraction_graph():
    """Extraction only, entered with an already-scraped `scraped` field.

    This is what `run_product()` runs while it holds the Ollama lease; the
    validate -> bump_retry -> extract loop stays inside that one lease, so a
    retry never races another product for the model.
    """
    graph = StateGraph(ResearchState)
    _add_extraction_nodes(graph)
    graph.set_entry_point("extract")
    return graph.compile()


research_graph = build_research_graph()
research_extraction_graph = build_research_extraction_graph()
