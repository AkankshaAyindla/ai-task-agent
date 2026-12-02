"""The agent loop: think -> plan -> call tool -> observe -> finish.

:class:`Agent` drives the loop:

1. **Think/plan** — the LLM turns the task into an ordered list of
   planned tool calls.
2. **Act** — for each planned action, the guardrails are checked
   (step budget, allowlist, shell/network blocking), the tool is called,
   and the result is recorded as an observation.
3. **Finish** — the LLM synthesises a final answer from the observations.

Every step is recorded in the trace, which can be serialised to JSON
(:meth:`AgentResult.to_dict`) and saved by the CLI under ``output/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from ai_task_agent.config import Settings
from ai_task_agent.guardrails import GuardrailError, Guardrails
from ai_task_agent.llm import LLMProvider, build_llm
from ai_task_agent.tools import ToolRegistry


class StepKind(str, Enum):
    """The kind of a step in the agent trace."""

    THINK = "think"
    TOOL_CALL = "tool_call"
    OBSERVATION = "observation"
    FINISH = "finish"
    ERROR = "error"


@dataclass
class AgentStep:
    """One recorded step of the agent loop."""

    kind: StepKind
    content: str
    tool: str | None = None
    args: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise the step for the JSON trace."""
        data: dict[str, Any] = {"kind": self.kind.value, "content": self.content}
        if self.tool is not None:
            data["tool"] = self.tool
        if self.args is not None:
            data["args"] = self.args
        return data


@dataclass
class AgentResult:
    """The outcome of one :meth:`Agent.run` call."""

    task: str
    answer: str
    steps: list[AgentStep] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    completed: bool = True
    error: str | None = None

    @property
    def step_count(self) -> int:
        """Number of tool calls executed (the 'steps used' metric)."""
        return len(self.tools_called)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the full result (used for the JSON trace files)."""
        return {
            "task": self.task,
            "answer": self.answer,
            "completed": self.completed,
            "error": self.error,
            "steps_used": self.step_count,
            "tools_called": self.tools_called,
            "steps": [s.to_dict() for s in self.steps],
        }


class Agent:
    """Autonomous tool-calling agent with guardrails and a step trace."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: LLMProvider | None = None,
        registry: ToolRegistry | None = None,
        guardrails: Guardrails | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.settings.validate()
        self.llm = llm or build_llm(self.settings)
        self.registry = registry or ToolRegistry(
            data_dir=Path(self.settings.data_dir),
            todo_path=Path(self.settings.todo_path),
        )
        self.guardrails = guardrails or Guardrails(
            max_steps=self.settings.max_steps,
            allowed_tools=set(self.registry.names()),
        )

    def run(self, task: str) -> AgentResult:
        """Run the agent loop on ``task`` and return the traced result."""
        self.guardrails.reset()
        steps: list[AgentStep] = []
        tools_called: list[str] = []
        observations: list[str] = []

        plan = self.llm.plan(task, self.registry.names())
        steps.append(AgentStep(kind=StepKind.THINK, content=plan.summary))

        for action in plan.actions:
            try:
                self.guardrails.check_step_budget()
                self.guardrails.check_tool(action.tool, action.args)
            except GuardrailError as exc:
                steps.append(AgentStep(kind=StepKind.ERROR, content=str(exc)))
                return AgentResult(
                    task=task,
                    answer=f"Stopped by a guardrail: {exc}",
                    steps=steps,
                    tools_called=tools_called,
                    completed=False,
                    error=str(exc),
                )
            steps.append(
                AgentStep(
                    kind=StepKind.TOOL_CALL,
                    content=action.reasoning or f"Calling {action.tool}.",
                    tool=action.tool,
                    args=action.args,
                )
            )
            try:
                observation = self.registry.call(action.tool, action.args)
            except Exception as exc:  # tool errors are observations, not crashes
                observation = f"{action.tool} failed: {exc}"
                steps.append(AgentStep(kind=StepKind.ERROR, content=observation))
            else:
                steps.append(
                    AgentStep(
                        kind=StepKind.OBSERVATION,
                        content=observation,
                        tool=action.tool,
                    )
                )
            self.guardrails.record_step()
            tools_called.append(action.tool)
            observations.append(observation)

        answer = self.llm.synthesise(task, observations)
        steps.append(AgentStep(kind=StepKind.FINISH, content=answer))
        return AgentResult(
            task=task, answer=answer, steps=steps, tools_called=tools_called
        )
