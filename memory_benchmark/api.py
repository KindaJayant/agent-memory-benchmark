"""
FastAPI application exposing the /run-benchmark endpoint.

POST /run-benchmark
  Body (optional): {"strategies": ["in_context"], "tasks": ["fact_recall"]}
  Returns: benchmark results as JSON
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from memory_benchmark.main import run_benchmark
from memory_benchmark.tasks.task_definitions import ALL_TASKS

app = FastAPI(
    title="Agent Memory Benchmark",
    description=(
        "Compare three memory strategies — in-context, summarization, and RAG — "
        "on long-horizon agent tasks."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class BenchmarkRequest(BaseModel):
    strategies: Optional[list[str]] = None
    tasks: Optional[list[str]] = None  # filter by task type


class BenchmarkResponse(BaseModel):
    status: str
    results: list[dict]
    summary: dict


@app.get("/")
async def root():
    return {
        "name": "Agent Memory Benchmark",
        "version": "1.0.0",
        "endpoints": {
            "/run-benchmark": "POST — Run the benchmark suite",
            "/health": "GET — Health check",
        },
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.post("/run-benchmark")
async def run_benchmark_endpoint(request: BenchmarkRequest = BenchmarkRequest()):
    """
    Run the memory benchmark with optional filters.

    - strategies: list of strategy names (default: all three)
    - tasks: list of task type names to filter (default: all)
    """
    # Filter tasks if requested
    tasks = ALL_TASKS
    if request.tasks:
        tasks = [t for t in ALL_TASKS if t["type"] in request.tasks]

    results = run_benchmark(
        strategies=request.strategies,
        tasks=tasks,
    )

    # Build summary
    summary = {}
    for r in results:
        strategy = r["strategy"]
        if strategy not in summary:
            summary[strategy] = {
                "avg_score": 0,
                "total_tokens": 0,
                "total_latency_ms": 0,
                "runs": 0,
            }
        s = summary[strategy]
        s["avg_score"] += r["score"]
        s["total_tokens"] += r["total_tokens"]
        s["total_latency_ms"] += r["latency_ms"]
        s["runs"] += 1

    # Compute averages
    for s in summary.values():
        if s["runs"] > 0:
            s["avg_score"] = round(s["avg_score"] / s["runs"], 4)

    return BenchmarkResponse(
        status="completed",
        results=results,
        summary=summary,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
