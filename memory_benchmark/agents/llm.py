"""
OpenRouter LLM call wrapper.

Uses httpx to call the OpenRouter API with the Mistral-7B-Instruct model.
Returns the assistant response text along with token usage metadata.
"""

import os
import time
import httpx
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "mistralai/mistral-7b-instruct:free"


def call_llm(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> dict:
    """
    Call the OpenRouter API and return structured response.

    Args:
        messages: List of {"role": ..., "content": ...} dicts.
        model: Model identifier on OpenRouter.
        temperature: Sampling temperature.
        max_tokens: Max tokens in response.

    Returns:
        {
            "content": str,           # assistant reply text
            "total_tokens": int,       # prompt + completion tokens
            "prompt_tokens": int,
            "completion_tokens": int,
            "latency_ms": float,       # wall-clock latency
        }
    """
    if not OPENROUTER_API_KEY:
        raise ValueError(
            "OPENROUTER_API_KEY not set. "
            "Create a .env file with your key (see .env.example)."
        )

    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/KindaJayant/agent-memory-benchmark",
        "X-Title": "Agent Memory Benchmark",
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    start = time.perf_counter()

    # Retry logic for rate limits
    max_retries = 3
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(
                    OPENROUTER_BASE_URL,
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                break
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < max_retries - 1:
                wait_time = 2 ** (attempt + 1)
                time.sleep(wait_time)
                continue
            raise
    
    elapsed_ms = (time.perf_counter() - start) * 1000
    data = response.json()

    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})

    return {
        "content": content,
        "total_tokens": usage.get("total_tokens", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "latency_ms": round(elapsed_ms, 2),
    }
