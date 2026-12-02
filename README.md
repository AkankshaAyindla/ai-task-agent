# ai-task-agent

An autonomous tool-calling AI agent that runs a full **think → plan → call tool → observe → finish** loop — entirely offline, with no API key.

Give it a task in plain English and it plans the tool calls, executes them one step at a time under guardrails, observes the results, and answers. Every step is recorded in a JSON trace.

## What it does

- **Agent loop** (`src/ai_task_agent/agent.py`): plans with the LLM, then executes one tool call per step, records each thought, call and observation, and synthesises a final answer.
- **Mock LLM** (`llm.py`): a deterministic, rule-based planner that runs offline. It matches explicit intents in the task (`calculate ...`, `search for ...`, `read the file ...`, `add a todo ...`) and emits an ordered tool-call plan. It is labelled a mock everywhere — it is not a real model, and the demos never pretend otherwise.
- **Tool registry** (`tools.py`): six tools — `calculator` (safe AST evaluation, no `eval`), `read_file` (sandboxed to `data/`), `web_search` (mock over a small synthetic knowledge base, no network), `todo_add`, `todo_list`, `todo_done` (JSON-backed).
- **Guardrails** (`guardrails.py`): max-steps budget (default 10), a tool allowlist, and blocking of shell/network escape patterns. The agent stops with a clear message instead of looping.
- **Interfaces**: a CLI (`python -m ai_task_agent.cli`) and a FastAPI service (`GET /health`, `GET /demos`, `POST /run`).
- **Optional real LLMs**: set `AI_TASK_AGENT_LLM=openai` (with `OPENAI_API_KEY`) or `=anthropic` (with `ANTHROPIC_API_KEY`) to swap the mock planner for a real model. Keys come from environment variables only — never from files, and never required.

## Why this is relevant in 2026

Tool-calling agents are how LLM applications do real work now: the model does not just answer, it plans, calls tools, reads the results and adapts. This project demonstrates the core pattern hiring teams look for in AI/GenAI engineering roles — the ReAct-style loop, a tool registry with a clear contract, guardrails that bound what an agent may do, and full observability through step traces — without depending on any vendor API. The guardrails matter as much as the loop: an agent that can act needs a step budget, an allowlist and a sandbox, or it is a liability.

## Architecture

![Architecture diagram](docs/architecture.svg)

```text
CLI / FastAPI  →  Agent Loop (think → plan → call tool → observe → finish)
                      │  checks Guardrails (max steps, allowlist, no shell/network)
                      ├→ LLM Provider: MockLLM (offline, default) or OpenAI / Claude
                      └→ Tool Registry: calculator · read_file · web_search (mock)
                                          todo_add / todo_list / todo_done
                      →  step trace saved as JSON in output/
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes the src/ package importable

# Run all three demo tasks end-to-end (offline, traces saved to output/)
python -m ai_task_agent.cli --demo

# Run a single task
python -m ai_task_agent.cli --task "calculate 12 * 8"

# List the demo tasks
python -m ai_task_agent.cli --list-demos

# Start the API
uvicorn ai_task_agent.api:app --reload
curl -X POST localhost:8000/run -H 'Content-Type: application/json' \
  -d '{"task": "calculate 12 * 8"}'

# Run the tests
pytest
```

Optional real LLM (keys via environment only):

```bash
AI_TASK_AGENT_LLM=openai OPENAI_API_KEY=... python -m ai_task_agent.cli --demo
AI_TASK_AGENT_LLM=anthropic ANTHROPIC_API_KEY=... python -m ai_task_agent.cli --demo
```

## Sample output

`python -m ai_task_agent.cli --demo` (actual output, 1 December 2026):

```text
=== demo-1-cost-and-todo: Cost calculation + todo ===
Task: Calculate the total cost of 3 laptops at $899 each plus 8% tax, and add a todo to review the quote.
Completed: True | Steps used: 2 | Tools called: calculator, todo_add
Answer:
Here is what I found and did:
- calculator: 3 * 899 * (1 + 8/100) = 2912.76
- todo_add: added todo #1: 'review the quote'
Trace saved to: output/demo-1-cost-and-todo.json

=== demo-2-search-and-read: Mock web search + file read ===
Task: Search for the capital of France and read the file notes/synthetic_brief.txt, then summarize both findings.
Completed: True | Steps used: 2 | Tools called: web_search, read_file
Answer:
Here is what I found and did:
- web_search: 'capital of France' -> Paris is the capital of France (synthetic mock result).
- read_file: notes/synthetic_brief.txt:
  Project: Aurora (synthetic example) — Status: on track. Milestone 2 of 4 is complete. ...

=== demo-3-plan-day: Plan the day: todos + calculation ===
Completed: True | Steps used: 5 | Tools called: todo_add, todo_add, todo_add, todo_list, calculator
Answer:
Here is what I found and did:
- todo_add: added todo #1: 'review report'
- todo_add: added todo #2: 'email team'
- todo_add: added todo #3: 'prepare slides'
- todo_list:
  1. [ ] review report
  2. [ ] email team
  3. [ ] prepare slides
- calculator: 45 * 3 = 135.0
```

Full step traces (every thought, tool call and observation) are in `output/demo-1-cost-and-todo.json`, `output/demo-2-search-and-read.json` and `output/demo-3-plan-day.json`.

## Measured results

Measured on this machine (Python 3.12, offline mock LLM). These are observed runs, not estimates or benchmarks against a real model.

| Demo | Task | Completed | Steps used | Tools called |
| --- | --- | --- | --- | --- |
| demo-1 | Cost of 3 laptops at $899 + 8% tax, add todo | ✅ | 2 | calculator, todo_add |
| demo-2 | Capital of France + read synthetic brief | ✅ | 2 | web_search, read_file |
| demo-3 | Add 3 todos, list them, calculate 45 × 3 | ✅ | 5 | todo_add ×3, todo_list, calculator |
| **Total** | 3 demo tasks | **3 / 3** | **9 tool calls** | — |

Verified results from the runs:

- Demo 1 total: **$2,912.76** (`3 * 899 * 1.08`), todo "review the quote" added.
- Demo 2: mock search returned **Paris**; the sandboxed file read returned the synthetic "Aurora" briefing note.
- Demo 3: **3 todos** added and listed, `45 * 3 = 135.0`.
- Guardrail check (tested): with `max_steps=2`, demo 3 stops after 2 tool calls with a "Step budget exhausted" error instead of looping.
- API smoke test: `GET /health` → `{"status": "ok"}`; `POST /run {"task": "calculate 12 * 8"}` → answer `12 * 8 = 96.0`, 1 step.

Tests: **23 passed** (`pytest`, 4 test files — tools, guardrails, agent loop, API).

## Tech stack

- Python 3.10+ (typed, docstrings throughout)
- FastAPI + Pydantic + Uvicorn (API service)
- httpx (optional real OpenAI/Anthropic providers)
- pytest (tests), matplotlib (architecture diagram)

## Project structure

```text
ai-task-agent/
├── src/ai_task_agent/
│   ├── __init__.py      # package exports
│   ├── agent.py         # agent loop + step trace (Agent, AgentResult)
│   ├── cli.py           # CLI: --task / --demo / --list-demos
│   ├── api.py           # FastAPI: GET /health, GET /demos, POST /run
│   ├── config.py        # settings from env vars (no secrets in files)
│   ├── demos.py         # the 3 demo tasks
│   ├── guardrails.py    # max steps, tool allowlist, shell/network blocking
│   ├── llm.py           # MockLLM (offline) + optional OpenAI/Anthropic
│   └── tools.py         # tool registry: calculator, read_file, web_search, todos
├── tests/               # pytest: test_tools, test_guardrails, test_agent, test_api
├── data/notes/          # synthetic briefing note used by demo 2 (labelled synthetic)
├── docs/architecture.svg
├── output/              # sample step traces from the demo runs (JSON)
├── scripts/make_diagram.py   # regenerates docs/architecture.svg with matplotlib
├── requirements.txt
├── pyproject.toml
├── LICENSE              # MIT © Akanksha Ayindla 2026
└── README.md
```

## Notes

- All demo data is synthetic and labelled as such (the "Aurora" briefing, the mock search answers). No real personal data, no location, phone or address anywhere in the repo.
- No API keys are required or stored. The default run is fully offline.
- `data/todos.json` (runtime todo state) and `__pycache__` / `.venv` are git-ignored; the sample traces in `output/` are kept intentionally.
- The mock LLM is intentionally simple: it plans from explicit intents in the task text. Swap in a real provider (see above) for free-form planning.
