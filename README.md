# 🧠 Agent Memory Benchmark

**Compare three memory strategies — in-context, summarization, and RAG — on the same long-horizon agent tasks.**

Built with **LangGraph**, **ChromaDB**, **OpenRouter** (Mistral-7B-Instruct), and **FastAPI**.

---

## 🏗️ Architecture

One `StateGraph` with a **swappable memory node**. The graph structure is identical for all three strategies — only the memory node changes.

```
START → [Memory Node] → [LLM Node] → END
```

### Memory Strategies

| Strategy | How it works |
|----------|-------------|
| **In-Context** | Full conversation history appended to every prompt |
| **Summarization** | Last 3 turns verbatim + LLM-generated running summary of older turns |
| **RAG** | Past turns chunked into ChromaDB, top-3 relevant chunks retrieved per query |

### Evaluation Tasks

| Task | What it measures |
|------|-----------------|
| **Fact Recall** | Plant 7 facts in turns 1–3, ask about them in turns 8, 12, 15. Score = facts recalled / facts asked |
| **Consistency** | Agent must maintain a recommendation across 10 turns with distractors. LLM judge evaluates consistency |

---

## 📁 Project Structure

```
memory_benchmark/
  agents/
    graph.py             # LangGraph StateGraph definition
    memory_nodes.py      # in_context, summary, rag implementations
    llm.py               # OpenRouter call wrapper
  eval/
    scorer.py            # Fact recall scoring (substring match)
    judge.py             # LLM judge for consistency
  tasks/
    task_runner.py        # Drives turn-by-turn execution
    task_definitions.py   # Hardcoded benchmark tasks
  api.py                 # FastAPI app (/run-benchmark endpoint)
  main.py                # CLI entry point
  results.json           # Persistent results store
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your OpenRouter API key
```

Get a free key at [openrouter.ai](https://openrouter.ai/) — the default model (`mistralai/mistral-7b-instruct:free`) is on the free tier.

### 3. Run the benchmark (CLI)

```bash
# Run all strategies on all tasks
python -m memory_benchmark.main

# Run a specific strategy
python -m memory_benchmark.main --strategy in_context

# Run a specific task type
python -m memory_benchmark.main --task fact_recall

# Combine filters
python -m memory_benchmark.main --strategy in_context summary --task fact_recall
```

### 4. Run via API

```bash
# Start the server
uvicorn memory_benchmark.api:app --reload

# POST to run benchmark
curl -X POST http://localhost:8000/run-benchmark \
  -H "Content-Type: application/json" \
  -d '{"strategies": ["in_context", "rag"], "tasks": ["fact_recall"]}'
```

---

## 📊 Output

### Console Table
After each task, a comparison table is printed:

```
╭────────────╮──────────╮─────────╮──────────╮───────╮───────╮
│ Strategy   │ Score    │ Tokens  │ Latency  │ Turns │ Notes │
├────────────┼──────────┼─────────┼──────────┼───────┼───────┤
│ in_context │ 85.71%   │ 12,340  │ 45,230ms │ 15    │       │
│ summary    │ 71.43%   │ 8,920   │ 38,100ms │ 15    │       │
│ rag        │ 57.14%   │ 5,100   │ 28,400ms │ 15    │       │
╰────────────╯──────────╯─────────╯──────────╯───────╯───────╯
```

### Results JSON
Each run is appended to `results.json`:

```json
{
  "strategy": "in_context",
  "task": "Financial Advisor Fact Recall",
  "task_type": "fact_recall",
  "turn_count": 15,
  "score": 0.8571,
  "total_tokens": 12340,
  "latency_ms": 45230.5
}
```

---

## 🔧 Configuration

| Env Variable | Default | Description |
|-------------|---------|-------------|
| `OPENROUTER_API_KEY` | — | Your OpenRouter API key (required) |

The default model is `mistralai/mistral-7b-instruct:free` (free tier on OpenRouter).

---

## 📝 License

MIT
