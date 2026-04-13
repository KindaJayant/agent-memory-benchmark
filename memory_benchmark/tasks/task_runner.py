"""
Task runner — emits turns to the agent graph, collects outputs.

Drives a single (strategy, task) combination end-to-end and
returns the full conversation plus run metadata.
"""

from __future__ import annotations

import time
import uuid
from typing import Literal

from memory_benchmark.agents.graph import build_graph
from memory_benchmark.agents.memory_nodes import cleanup_rag


def run_task(
    task: dict,
    strategy: Literal["in_context", "summary", "rag"],
) -> dict:
    """
    Execute a task against a given memory strategy.

    Args:
        task: Task definition dict (from task_definitions.py).
        strategy: Memory strategy name.

    Returns:
        {
            "strategy": str,
            "task_name": str,
            "task_type": str,
            "turns": [{user, assistant}, ...],
            "total_tokens": int,
            "latency_ms": float,
            "turn_count": int,
            "run_id": str,
            "initial_response": str | None,  # for consistency tasks
        }
    """
    run_id = uuid.uuid4().hex[:12]
    graph = build_graph(strategy)

    conversation_history: list[dict] = []
    total_tokens = 0
    total_latency = 0.0
    initial_response = None

    print(f"\n  ▶ Running: {strategy} × {task['name']}")

    for i, turn in enumerate(task["turns"]):
        user_msg = turn["user"]

        # Add user message to history (assistant will be filled after LLM call)
        conversation_history.append({"user": user_msg, "assistant": ""})

        # Build state for this turn
        state = {
            "conversation_history": conversation_history.copy(),
            "current_summary": "",
            "turn_number": i + 1,
            "strategy": strategy,
            "run_id": run_id,
            "total_tokens": 0,
            "latency_ms": 0.0,
            "_summary_turn_count": 0,
            "_rag_indexed_count": 0,
        }

        # Carry forward summary state if applicable
        if strategy == "summary" and i > 0:
            state["current_summary"] = getattr(
                run_task, "_last_summary", ""
            )
            state["_summary_turn_count"] = getattr(
                run_task, "_last_summary_count", 0
            )

        if strategy == "rag" and i > 0:
            state["_rag_indexed_count"] = getattr(
                run_task, "_last_rag_count", 0
            )

        # Invoke the graph
        result = graph.invoke(state)

        assistant_reply = result.get("last_response", "")
        turn_tokens = result.get("total_tokens", 0)
        turn_latency = result.get("latency_ms", 0.0)

        # Update the last history entry with assistant response
        conversation_history[-1]["assistant"] = assistant_reply

        total_tokens += turn_tokens
        total_latency += turn_latency

        # Save state for next turn
        if strategy == "summary":
            run_task._last_summary = result.get("current_summary", "")
            run_task._last_summary_count = result.get("_summary_turn_count", 0)
        if strategy == "rag":
            run_task._last_rag_count = result.get("_rag_indexed_count", 0)

        # Capture initial response for consistency tasks
        if i == 0 and task["type"] == "consistency":
            initial_response = assistant_reply

        print(f"    Turn {i + 1}/{len(task['turns'])} ✓  "
              f"({turn_tokens} tok, {turn_latency:.0f}ms)")

    # Clean up RAG resources
    if strategy == "rag":
        cleanup_rag(run_id)

    # Reset function-level state
    for attr in ("_last_summary", "_last_summary_count", "_last_rag_count"):
        if hasattr(run_task, attr):
            delattr(run_task, attr)

    return {
        "strategy": strategy,
        "task_name": task["name"],
        "task_type": task["type"],
        "turns": conversation_history,
        "total_tokens": total_tokens,
        "latency_ms": round(total_latency, 2),
        "turn_count": len(task["turns"]),
        "run_id": run_id,
        "initial_response": initial_response,
    }
