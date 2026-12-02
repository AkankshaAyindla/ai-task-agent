"""Demo tasks for ai-task-agent.

Each demo is a single natural-language task that exercises the full
agent loop end-to-end, offline, with the mock LLM. All data is synthetic
and labelled as such. Run them with::

    python -m ai_task_agent.cli --demo
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DemoTask:
    """One demo task: an id, a human-readable name, and the task text."""

    id: str
    name: str
    task: str


DEMO_TASKS: list[DemoTask] = [
    DemoTask(
        id="demo-1-cost-and-todo",
        name="Cost calculation + todo",
        task=(
            "Calculate the total cost of 3 laptops at $899 each plus 8% tax, "
            "and add a todo to review the quote."
        ),
    ),
    DemoTask(
        id="demo-2-search-and-read",
        name="Mock web search + file read",
        task=(
            "Search for the capital of France and read the file "
            "notes/synthetic_brief.txt, then summarize both findings."
        ),
    ),
    DemoTask(
        id="demo-3-plan-day",
        name="Plan the day: todos + calculation",
        task=(
            "Plan my day: add three todos (review report, email team, "
            "prepare slides), list them, and calculate 45 * 3."
        ),
    ),
]
