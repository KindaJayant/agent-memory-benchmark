"""
Fact-recall and consistency scoring.

- fact_recall_score: substring matching of planted facts against agent responses.
- consistency_score: delegates to the LLM judge.
"""

from __future__ import annotations


def fact_recall_score(
    task: dict,
    run_result: dict,
) -> dict:
    """
    Score fact recall by checking if planted facts appear in recall-turn responses.

    Args:
        task: Task definition with 'facts' and 'recall_turns'.
        run_result: Output from task_runner.run_task().

    Returns:
        {
            "score": float (0.0 – 1.0),
            "details": [
                {"turn": int, "fact": str, "found": bool, "response_snippet": str},
                ...
            ]
        }
    """
    facts = task["facts"]
    recall_turns = task["recall_turns"]
    turns = run_result["turns"]

    details = []
    total_checks = 0
    total_found = 0

    for turn_idx in recall_turns:
        if turn_idx >= len(turns):
            continue
        response = turns[turn_idx]["assistant"].lower()

        for fact in facts:
            fact_lower = fact.lower()
            found = fact_lower in response

            # Also check without special characters for fuzzy matching
            fact_clean = fact_lower.replace("₹", "").replace(",", "").strip()
            if not found and fact_clean:
                found = fact_clean in response

            details.append({
                "turn": turn_idx + 1,
                "fact": fact,
                "found": found,
                "response_snippet": response[:200],
            })
            total_checks += 1
            if found:
                total_found += 1

    score = total_found / total_checks if total_checks > 0 else 0.0

    return {
        "score": round(score, 4),
        "details": details,
    }
