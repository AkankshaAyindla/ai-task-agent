"""Guardrails for ai-task-agent.

The guardrails sit between the agent loop and the tool registry and
enforce three hard limits:

1. **Max steps** — the agent stops after ``max_steps`` tool calls and
   reports that the budget ran out instead of looping forever.
2. **Tool allowlist** — only tools on the allowlist may be called. The
   default allowlist is every registered tool; callers can narrow it
   (e.g. a read-only run that excludes ``todo_add``).
3. **No shell / no network** — there is no shell tool and no network tool
   in the registry, and the guardrails additionally reject any tool call
   whose name or arguments look like a shell or network escape attempt
   (``subprocess``, ``os.system``, ``curl``, ``http://``, ...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BLOCKED_PATTERNS = (
    re.compile(r"\b(subprocess|os\.system|eval|exec|__import__|open\(|socket|urllib|requests)\b"),
    re.compile(r"\b(curl|wget|bash|sh\s+-c|powershell)\b"),
    re.compile(r"https?://"),
)


class GuardrailError(Exception):
    """Raised when a planned action violates a guardrail."""


@dataclass
class Guardrails:
    """Enforces step budget, tool allowlist and shell/network blocking."""

    max_steps: int = 10
    allowed_tools: set[str] | None = None  # None = all registered tools
    steps_used: int = field(default=0, init=False)

    def check_step_budget(self) -> None:
        """Raise if the step budget is exhausted. Call before each step."""
        if self.steps_used >= self.max_steps:
            raise GuardrailError(
                f"Step budget exhausted: {self.steps_used}/{self.max_steps} steps used. "
                "Stopping instead of looping."
            )

    def record_step(self) -> None:
        """Count one executed step against the budget."""
        self.steps_used += 1

    def check_tool(self, name: str, args: dict) -> None:
        """Raise if the tool is not allowlisted or looks like an escape."""
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise GuardrailError(
                f"Tool {name!r} is not on the allowlist: {sorted(self.allowed_tools)}."
            )
        haystack = name + " " + " ".join(str(v) for v in args.values())
        for pattern in _BLOCKED_PATTERNS:
            if pattern.search(haystack):
                raise GuardrailError(
                    f"Blocked pattern {pattern.pattern!r} in tool call {name!r}: "
                    "shell and network access are not allowed."
                )

    def reset(self) -> None:
        """Reset the step counter (e.g. between independent tasks)."""
        self.steps_used = 0
