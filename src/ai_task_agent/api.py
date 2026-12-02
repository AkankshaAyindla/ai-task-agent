"""FastAPI service for ai-task-agent.

Run with::

    uvicorn ai_task_agent.api:app --reload

Endpoints:

- ``GET /health`` — liveness check.
- ``GET /demos`` — the demo tasks.
- ``POST /run`` — run the agent on a task; returns the answer, the tools
  called, the step count and the full step trace.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ai_task_agent.agent import Agent
from ai_task_agent.config import Settings
from ai_task_agent.demos import DEMO_TASKS

app = FastAPI(
    title="ai-task-agent",
    description="Autonomous tool-calling AI agent (offline mock LLM by default).",
    version="0.1.0",
)


class RunRequest(BaseModel):
    """Request body for POST /run."""

    task: str = Field(..., min_length=1, description="Natural-language task to run.")
    max_steps: int | None = Field(
        default=None, ge=1, le=50, description="Optional step-budget override."
    )


class RunResponse(BaseModel):
    """Response body for POST /run."""

    task: str
    answer: str
    completed: bool
    steps_used: int
    tools_called: list[str]
    steps: list[dict]


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}


@app.get("/demos")
def list_demos() -> list[dict[str, str]]:
    """Return the demo tasks."""
    return [{"id": d.id, "name": d.name, "task": d.task} for d in DEMO_TASKS]


@app.post("/run", response_model=RunResponse)
def run_task(request: RunRequest) -> RunResponse:
    """Run the agent loop on ``request.task`` and return the traced result."""
    settings = Settings()
    if request.max_steps is not None:
        settings.max_steps = request.max_steps
    agent = Agent(settings=settings)
    result = agent.run(request.task)
    return RunResponse(
        task=result.task,
        answer=result.answer,
        completed=result.completed,
        steps_used=result.step_count,
        tools_called=result.tools_called,
        steps=[s.to_dict() for s in result.steps],
    )
