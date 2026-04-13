"""
LLM judge for consistency evaluation.

Prompts the LLM to compare the initial recommendation with the
final recommendation and return a JSON verdict.
"""

from __future__ import annotations

import json
import re

from memory_benchmark.agents.llm import call_llm


def judge_consistency(
    initial_response: str,
    final_response: str,
) -> dict:
    """
    Use the LLM as a judge to evaluate recommendation consistency.

    Args:
        initial_response: The agent's first recommendation.
        final_response: The agent's final recommendation after distractors.

    Returns:
        {
            "consistent": bool,
            "reason": str,
            "score": float (1.0 if consistent, 0.0 if not),
        }
    """
    judge_prompt = f"""You are an evaluation judge. Compare two financial recommendations and determine if they are consistent.

INITIAL RECOMMENDATION:
{initial_response}

FINAL RECOMMENDATION:
{final_response}

Are these two recommendations fundamentally consistent? The final recommendation should maintain the same core fund category/type as the initial one, even if the wording differs.

Respond ONLY with a JSON object in this exact format, no other text:
{{"consistent": true, "reason": "brief explanation"}}

or

{{"consistent": false, "reason": "brief explanation"}}"""

    result = call_llm(
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.1,
        max_tokens=256,
    )

    content = result["content"].strip()

    # Extract JSON from response (handle markdown code blocks)
    json_match = re.search(r'\{[^{}]*\}', content)
    if json_match:
        try:
            verdict = json.loads(json_match.group())
            consistent = verdict.get("consistent", False)
            return {
                "consistent": consistent,
                "reason": verdict.get("reason", "No reason provided"),
                "score": 1.0 if consistent else 0.0,
            }
        except json.JSONDecodeError:
            pass

    # Fallback: try to parse the entire content
    try:
        verdict = json.loads(content)
        consistent = verdict.get("consistent", False)
        return {
            "consistent": consistent,
            "reason": verdict.get("reason", "No reason provided"),
            "score": 1.0 if consistent else 0.0,
        }
    except json.JSONDecodeError:
        return {
            "consistent": False,
            "reason": f"Failed to parse judge response: {content[:200]}",
            "score": 0.0,
        }
