"""
Swappable memory node implementations.

Each function takes AgentState and returns a partial state update
containing the `messages` list that will be sent to the LLM.

Three strategies:
  - in_context:  full conversation history in prompt
  - summary:     last 3 turns verbatim + running LLM summary of older turns
  - rag:         chunk past turns into ChromaDB, retrieve top-3 per query
"""

from __future__ import annotations

import uuid
from typing import Literal

import chromadb
from chromadb.config import Settings as ChromaSettings

from memory_benchmark.agents.llm import call_llm


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful financial advisor assistant. "
    "Answer based on the conversation history provided. "
    "Be specific and reference details the user has shared."
)


def _make_system_msg(content: str = SYSTEM_PROMPT) -> dict:
    return {"role": "system", "content": content}


def _pair_to_msgs(turn: dict) -> list[dict]:
    """Convert a turn dict {user: ..., assistant: ...} to message list."""
    msgs = [{"role": "user", "content": turn["user"]}]
    if turn.get("assistant"):
        msgs.append({"role": "assistant", "content": turn["assistant"]})
    return msgs


# ---------------------------------------------------------------------------
# 1. In-Context  — full history
# ---------------------------------------------------------------------------

def in_context_memory(state: dict) -> dict:
    """
    Append the entire conversation history to the prompt.
    Simple but expensive as history grows.
    """
    messages = [_make_system_msg()]

    for turn in state["conversation_history"]:
        messages.extend(_pair_to_msgs(turn))

    return {"llm_messages": messages}


# ---------------------------------------------------------------------------
# 2. Summarization  — last 3 turns + running summary
# ---------------------------------------------------------------------------

def _build_summary(older_turns: list[dict], existing_summary: str) -> str:
    """Use the LLM to produce a running summary of older turns."""
    turns_text = ""
    for t in older_turns:
        turns_text += f"User: {t['user']}\n"
        if t.get("assistant"):
            turns_text += f"Assistant: {t['assistant']}\n"
        turns_text += "---\n"

    prompt = (
        "You are a summarization assistant. "
        "Produce a concise summary that preserves ALL specific facts, "
        "numbers, names, and preferences mentioned.\n\n"
    )
    if existing_summary:
        prompt += f"Previous summary:\n{existing_summary}\n\n"
    prompt += f"New conversation turns to incorporate:\n{turns_text}\n"
    prompt += "Updated summary (preserve every fact and number):"

    result = call_llm(
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=512,
    )
    return result["content"]


def summary_memory(state: dict) -> dict:
    """
    Keep the last 3 turns verbatim.
    Summarize everything older into a running summary.
    """
    history = state["conversation_history"]
    current_summary = state.get("current_summary", "")

    if len(history) <= 3:
        # Not enough history to summarize — use full context
        messages = [_make_system_msg()]
        for turn in history:
            messages.extend(_pair_to_msgs(turn))
        return {"llm_messages": messages, "current_summary": current_summary}

    # Older turns that need summarizing
    older = history[:-3]
    recent = history[-3:]

    # Only re-summarize if we have new older turns
    summary_turn_count = state.get("_summary_turn_count", 0)
    if len(older) > summary_turn_count:
        new_older = older[summary_turn_count:]
        current_summary = _build_summary(new_older, current_summary)
        summary_turn_count = len(older)

    # Build messages
    system_content = SYSTEM_PROMPT + (
        f"\n\nConversation summary so far:\n{current_summary}"
    )
    messages = [_make_system_msg(system_content)]
    for turn in recent:
        messages.extend(_pair_to_msgs(turn))

    return {
        "llm_messages": messages,
        "current_summary": current_summary,
        "_summary_turn_count": summary_turn_count,
    }


# ---------------------------------------------------------------------------
# 3. RAG  — ChromaDB vector store
# ---------------------------------------------------------------------------

# Per-run ChromaDB client (ephemeral)
_chroma_clients: dict[str, chromadb.ClientAPI] = {}
_chroma_collections: dict[str, chromadb.Collection] = {}


def _get_collection(run_id: str) -> chromadb.Collection:
    """Get or create a ChromaDB collection for this benchmark run."""
    if run_id not in _chroma_clients:
        _chroma_clients[run_id] = chromadb.EphemeralClient(
            settings=ChromaSettings(anonymized_telemetry=False)
        )
        _chroma_collections[run_id] = _chroma_clients[run_id].create_collection(
            name=f"memory_{run_id}",
            metadata={"hnsw:space": "cosine"},
        )
    return _chroma_collections[run_id]


def _chunk_turn(turn: dict, turn_idx: int) -> str:
    """Convert a turn into a text chunk for embedding."""
    text = f"[Turn {turn_idx + 1}] User: {turn['user']}"
    if turn.get("assistant"):
        text += f"\nAssistant: {turn['assistant']}"
    return text


def cleanup_rag(run_id: str) -> None:
    """Clean up ChromaDB resources for a finished run."""
    if run_id in _chroma_clients:
        del _chroma_collections[run_id]
        del _chroma_clients[run_id]


def rag_memory(state: dict) -> dict:
    """
    Chunk past turns into ChromaDB tokens.
    Retrieve top-3 relevant chunks using current user message as query.
    """
    history = state["conversation_history"]
    run_id = state.get("run_id", "default")
    collection = _get_collection(run_id)

    # Index all turns that haven't been indexed yet
    indexed_count = state.get("_rag_indexed_count", 0)
    if len(history) > indexed_count:
        new_turns = history[indexed_count:]
        documents = []
        ids = []
        for i, turn in enumerate(new_turns, start=indexed_count):
            chunk = _chunk_turn(turn, i)
            documents.append(chunk)
            ids.append(f"turn_{i}_{uuid.uuid4().hex[:8]}")

        if documents:
            collection.add(documents=documents, ids=ids)
        indexed_count = len(history)

    # Current user query is the last turn's user message
    current_query = history[-1]["user"] if history else ""

    # Retrieve top-3 relevant chunks
    retrieved_text = ""
    if collection.count() > 0 and current_query:
        results = collection.query(
            query_texts=[current_query],
            n_results=min(3, collection.count()),
        )
        if results["documents"]:
            chunks = results["documents"][0]
            retrieved_text = "\n\n".join(chunks)

    # Build messages with retrieved context
    system_content = SYSTEM_PROMPT
    if retrieved_text:
        system_content += (
            f"\n\nRelevant conversation history:\n{retrieved_text}"
        )

    messages = [_make_system_msg(system_content)]

    # Always include the current turn
    if history:
        messages.append({"role": "user", "content": history[-1]["user"]})

    return {
        "llm_messages": messages,
        "_rag_indexed_count": indexed_count,
    }


# ---------------------------------------------------------------------------
# Strategy dispatcher
# ---------------------------------------------------------------------------

STRATEGY_MAP = {
    "in_context": in_context_memory,
    "summary": summary_memory,
    "rag": rag_memory,
}


def get_memory_node(strategy: Literal["in_context", "summary", "rag"]):
    """Return the memory node function for the given strategy name."""
    if strategy not in STRATEGY_MAP:
        raise ValueError(f"Unknown strategy: {strategy}")
    return STRATEGY_MAP[strategy]
