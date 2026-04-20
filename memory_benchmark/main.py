"""
CLI entry point for the Agent Memory Benchmark.

Runs all three strategies across all tasks, scores them,
prints a comparison table, and persists results to results.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Literal

from tabulate import tabulate

from memory_benchmark.tasks.task_definitions import ALL_TASKS
from memory_benchmark.tasks.task_runner import run_task
from memory_benchmark.eval.scorer import fact_recall_score
from memory_benchmark.eval.judge import judge_consistency

RESULTS_FILE = os.path.join(os.path.dirname(__file__), "results.json")
STRATEGIES: list[Literal["in_context", "summary", "rag"]] = [
    "in_context",
    "summary",
    "rag",
]


def _load_results() -> list[dict]:
    """Load existing results from JSON file."""
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            return json.load(f)
    return []


def _save_results(results: list[dict]) -> None:
    """Append results to JSON file."""
    existing = _load_results()
    existing.extend(results)
    with open(RESULTS_FILE, "w") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)


def _evaluate(task: dict, run_result: dict) -> dict:
    """Run the appropriate evaluator for a task type."""
    if task["type"] == "fact_recall":
        eval_result = fact_recall_score(task, run_result)
        return {
            "score": eval_result["score"],
            "eval_type": "fact_recall",
            "details": eval_result["details"],
        }
    elif task["type"] == "consistency":
        initial = run_result.get("initial_response", "")
        final = run_result["turns"][-1]["assistant"] if run_result["turns"] else ""
        eval_result = judge_consistency(initial, final)
        return {
            "score": eval_result["score"],
            "eval_type": "consistency",
            "consistent": eval_result["consistent"],
            "reason": eval_result["reason"],
        }
    else:
        return {"score": 0.0, "eval_type": "unknown"}


def run_benchmark(
    strategies: list[str] | None = None,
    tasks: list[dict] | None = None,
) -> list[dict]:
    """
    Run the full benchmark suite.

    Args:
        strategies: List of strategy names to run. Defaults to all three.
        tasks: List of task dicts. Defaults to ALL_TASKS.

    Returns:
        List of result dicts.
    """
    if strategies is None:
        strategies = STRATEGIES
    if tasks is None:
        tasks = ALL_TASKS

    all_results = []
    timestamp = datetime.now(timezone.utc).isoformat()

    print("=" * 60)
    print("  AGENT MEMORY BENCHMARK")
    print("=" * 60)

    for task in tasks:
        print(f"\n{'─' * 60}")
        print(f"  Task: {task['name']} ({task['type']})")
        print(f"  Turns: {len(task['turns'])}")
        print(f"{'─' * 60}")

        task_results = []

        for strategy in strategies:
            try:
                run_result = run_task(task, strategy)
                eval_result = _evaluate(task, run_result)

                result = {
                    "timestamp": timestamp,
                    "strategy": strategy,
                    "task": task["name"],
                    "task_type": task["type"],
                    "turn_count": run_result["turn_count"],
                    "score": eval_result["score"],
                    "total_tokens": run_result["total_tokens"],
                    "latency_ms": run_result["latency_ms"],
                    "eval_details": eval_result,
                    "run_id": run_result["run_id"],
                }
                task_results.append(result)
                all_results.append(result)

                print(f"    Score: {eval_result['score']:.2%}")

            except Exception as e:
                print(f"    ✗ ERROR: {e}")
                all_results.append({
                    "timestamp": timestamp,
                    "strategy": strategy,
                    "task": task["name"],
                    "task_type": task["type"],
                    "turn_count": len(task["turns"]),
                    "score": 0.0,
                    "total_tokens": 0,
                    "latency_ms": 0,
                    "eval_details": {"error": str(e)},
                    "run_id": "error",
                })

        # Print comparison table for this task
        if task_results:
            _print_comparison(task, task_results)

    # Save all results
    _save_results(all_results)
    print(f"\n✓ Results saved to {RESULTS_FILE}")

    return all_results


def _print_comparison(task: dict, results: list[dict]) -> None:
    """Print a comparison table for a single task across strategies."""
    print(f"\n  📊 Comparison — {task['name']}")
    print(f"  {'─' * 50}")

    table_data = []
    for r in results:
        row = [
            r["strategy"],
            f"{r['score']:.2%}",
            r["total_tokens"],
            f"{r['latency_ms']:.0f}ms",
            r["turn_count"],
        ]

        # Add eval-specific info
        if r["task_type"] == "consistency":
            details = r["eval_details"]
            row.append(
                f"{'✓' if details.get('consistent') else '✗'} "
                f"{details.get('reason', '')[:40]}"
            )
        else:
            row.append("")

        table_data.append(row)

    headers = ["Strategy", "Score", "Tokens", "Latency", "Turns", "Notes"]
    print(tabulate(table_data, headers=headers, tablefmt="rounded_grid"))


def main():
    """CLI entrypoint."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Agent Memory Benchmark — "
        "Compare in-context, summarization, and RAG memory strategies."
    )
    parser.add_argument(
        "--strategy",
        choices=["in_context", "summary", "rag"],
        nargs="+",
        default=None,
        help="Run specific strategies only (default: all three)",
    )
    parser.add_argument(
        "--task",
        choices=["fact_recall", "consistency"],
        nargs="+",
        default=None,
        help="Run specific task types only (default: all)",
    )
    args = parser.parse_args()

    # Filter tasks if specified
    tasks = ALL_TASKS
    if args.task:
        tasks = [t for t in ALL_TASKS if t["type"] in args.task]

    run_benchmark(strategies=args.strategy, tasks=tasks)


if __name__ == "__main__":
    main()
