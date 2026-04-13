"""
LangGraph StateGraph definition.

One graph structure, swappable memory node.
Flow: memory_node → llm_node
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from langgraph.graph import StateGraph, END

from memory_benchmark.agents.llm import call_llm as _call_llm
from memory_benchmark.agents.memory_nodes import get_memory_node


# ---------------------------------------------------------------------------
# Agent State
# ---------------------------------------------------------------------------

class AgentState(TypedDict, total=False):
    """State flowing through the graph."""

    # Core conversation state
    conversation_history: list[dict]       # [{user: ..., assistant: ...}, ...]
    current_summary: str                    # running summary (summarization strategy)
    turn_number: int                        # current turn index
    strategy: str                           # "in_context" | "summary" | "rag"
    run_id: str                             # unique run identifier

    # Internal — set by memory node, consumed by LLM node
    llm_messages: list[dict]               # messages formatted for the LLM

    # Output from LLM
    last_response: str                      # latest assistant reply
    total_tokens: int                       # cumulative tokens used
    latency_ms: float                       # cumulative latency

    # Internal bookkeeping
    _summary_turn_count: int
    _rag_indexed_count: int


# ---------------------------------------------------------------------------
# LLM node
# ---------------------------------------------------------------------------

def llm_node(state: dict) -> dict:
    """Call the LLM with the messages prepared by the memory node."""
    messages = state.get("llm_messages", [])
    if not messages:
        return {"last_response": "", "total_tokens": 0, "latency_ms": 0}

    result = _call_llm(messages)

    # Accumulate metrics
    prev_tokens = state.get("total_tokens", 0)
    prev_latency = state.get("latency_ms", 0)

    return {
        "last_response": result["content"],
        "total_tokens": prev_tokens + result["total_tokens"],
        "latency_ms": prev_latency + result["latency_ms"],
    }


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------

def build_graph(
    memory_strategy: Literal["in_context", "summary", "rag"],
) -> Any:
    """
    Build and compile a LangGraph StateGraph with the given memory strategy.

    The graph is:  START → memory → llm → END
    """
    memory_fn = get_memory_node(memory_strategy)

    graph = StateGraph(AgentState)
    graph.add_node("memory", memory_fn)
    graph.add_node("llm", llm_node)

    graph.set_entry_point("memory")
    graph.add_edge("memory", "llm")
    graph.add_edge("llm", END)

    return graph.compile()
