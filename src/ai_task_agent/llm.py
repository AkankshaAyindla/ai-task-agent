"""LLM providers for ai-task-agent.

The default provider is :class:`MockLLM`: a deterministic, rule-based
planner that runs fully offline. It does not pretend to be a real model —
it decomposes a task into tool calls by matching explicit intents in the
task text (``calculate ...``, ``search for ...``, ``read the file ...``,
``add a todo ...``). That is enough to demonstrate the agent loop
end-to-end without an API key, and every demo in this repo uses it.

Real providers (:class:`OpenAIProvider`, :class:`AnthropicProvider`) are
optional. They are only used when the user explicitly selects them with
``AI_TASK_AGENT_LLM=openai|anthropic`` and supplies the matching API key
via an environment variable. They call the provider's HTTP API with
``httpx`` and ask the model to reply with a JSON tool-call plan.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


@dataclass
class PlannedAction:
    """One tool call the LLM wants the agent to execute."""

    tool: str
    args: dict[str, Any]
    reasoning: str = ""


@dataclass
class Plan:
    """The ordered list of tool calls for a task, plus a short summary."""

    actions: list[PlannedAction] = field(default_factory=list)
    summary: str = ""


class LLMProvider(Protocol):
    """Interface every LLM provider must implement."""

    name: str

    def plan(self, task: str, tool_names: list[str]) -> Plan:
        """Turn a task into an ordered list of tool calls."""
        ...

    def synthesise(self, task: str, observations: list[str]) -> str:
        """Compose the final answer from the tool observations."""
        ...


# ---------------------------------------------------------------------------
# Mock LLM (offline, deterministic)
# ---------------------------------------------------------------------------

_CALC_RE = re.compile(
    r"calculate\s+(?P<expr>[0-9][0-9\.\s\+\-\*/\(\)x×%]*[0-9\)%])", re.IGNORECASE
)
_SEARCH_RE = re.compile(r"search for\s+(?P<query>[^,.;]+)", re.IGNORECASE)
_CAPITAL_RE = re.compile(
    r"capital of\s+(?P<place>[A-Za-z ]+?)(?:\s+and|\s*,|\s*\.|\s*$)", re.IGNORECASE
)
_READ_RE = re.compile(r"read (?:the )?file\s+(?P<path>[\w\-/\.\_]+)", re.IGNORECASE)
_TODO_ADD_RE = re.compile(r"add (?:a )?todo (?:to|for)?\s*(?P<item>[^,.;]+)", re.IGNORECASE)
_TODO_MULTI_RE = re.compile(
    r"add (?:three|3) todos?\s*\((?P<items>[^)]+)\)", re.IGNORECASE
)
_LIST_RE = re.compile(r"\blist (?:them|the todos|my todos|todos)\b", re.IGNORECASE)
# "3 laptops at $899 each plus 8% tax" -> 3 * 899 * (1 + 8/100)
_COST_RE = re.compile(
    r"(?P<n>\d+)\s+\w+ at \$(?P<price>[\d\.]+) each plus (?P<tax>[\d\.]+)% tax",
    re.IGNORECASE,
)


class MockLLM:
    """Deterministic rule-based planner. No network, no API key, no model.

    The planner scans the task for explicit intents, in the order they
    appear in the text, and emits one :class:`PlannedAction` per intent.
    Tasks with no recognised intent produce an empty plan and the agent
    answers directly (see :meth:`synthesise`).
    """

    name = "mock"

    def plan(self, task: str, tool_names: list[str]) -> Plan:
        actions: list[PlannedAction] = []
        # Collect (position, action) pairs so the plan follows task order.
        found: list[tuple[int, PlannedAction]] = []

        for m in _TODO_MULTI_RE.finditer(task):
            items = [i.strip() for i in m.group("items").split(",") if i.strip()]
            for item in items:
                found.append(
                    (
                        m.start(),
                        PlannedAction(
                            tool="todo_add",
                            args={"item": item},
                            reasoning=f"Task asks to add a todo: {item!r}.",
                        ),
                    )
                )
        for m in _TODO_ADD_RE.finditer(task):
            # Skip items already captured by the multi-todo pattern.
            if any(m.start() >= s and m.start() < s + 200 for s, _ in found):
                continue
            found.append(
                (
                    m.start(),
                    PlannedAction(
                        tool="todo_add",
                        args={"item": m.group("item").strip()},
                        reasoning=f"Task asks to add a todo: {m.group('item').strip()!r}.",
                    ),
                )
            )
        for m in _COST_RE.finditer(task):
            n, price, tax = m.group("n"), m.group("price"), m.group("tax")
            expr = f"{n} * {price} * (1 + {tax}/100)"
            found.append(
                (
                    m.start(),
                    PlannedAction(
                        tool="calculator",
                        args={"expression": expr},
                        reasoning=(
                            f"Task asks for the total cost of {n} items at "
                            f"${price} each plus {tax}% tax."
                        ),
                    ),
                )
            )
        for m in _CALC_RE.finditer(task):
            expr = m.group("expr").strip().rstrip(".")
            found.append(
                (
                    m.start(),
                    PlannedAction(
                        tool="calculator",
                        args={"expression": expr},
                        reasoning=f"Task asks to calculate {expr!r}.",
                    ),
                )
            )
        for m in _CAPITAL_RE.finditer(task):
            place = m.group("place").strip()
            found.append(
                (
                    m.start(),
                    PlannedAction(
                        tool="web_search",
                        args={"query": f"capital of {place}"},
                        reasoning=f"Task asks for the capital of {place}.",
                    ),
                )
            )
        for m in _SEARCH_RE.finditer(task):
            if any(a.tool == "web_search" for _, a in found):
                continue
            found.append(
                (
                    m.start(),
                    PlannedAction(
                        tool="web_search",
                        args={"query": m.group("query").strip()},
                        reasoning=f"Task asks to search for {m.group('query').strip()!r}.",
                    ),
                )
            )
        for m in _READ_RE.finditer(task):
            found.append(
                (
                    m.start(),
                    PlannedAction(
                        tool="read_file",
                        args={"path": m.group("path").strip()},
                        reasoning=f"Task asks to read file {m.group('path').strip()!r}.",
                    ),
                )
            )
        if _LIST_RE.search(task):
            found.append(
                (
                    task.lower().find("list"),
                    PlannedAction(
                        tool="todo_list",
                        args={},
                        reasoning="Task asks to list the todos.",
                    ),
                )
            )

        found.sort(key=lambda pair: pair[0])
        # De-duplicate identical consecutive actions.
        for _, action in found:
            if actions and actions[-1].tool == action.tool and actions[-1].args == action.args:
                continue
            if action.tool in tool_names:
                actions.append(action)

        summary = (
            f"Plan: {len(actions)} tool call(s) — "
            + (", ".join(a.tool for a in actions) if actions else "no tool needed")
            + "."
        )
        return Plan(actions=actions, summary=summary)

    def synthesise(self, task: str, observations: list[str]) -> str:
        """Compose the final answer from the tool observations."""
        if not observations:
            return (
                "I could not identify any tool action for this task, so I did not "
                "call any tools. Try phrasing the task with an explicit action, "
                "e.g. 'calculate 2 + 2', 'search for ...', 'read the file ...' or "
                "'add a todo to ...'."
            )
        lines = ["Here is what I found and did:"]
        for obs in observations:
            lines.append(f"- {obs}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Real providers (optional, env-var keys only)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are the planner for a tool-calling agent. Reply with JSON only:
{"actions": [{"tool": "<name>", "args": {...}, "reasoning": "<why>"}], "summary": "<one line>"}
Only use tools from this list: {tools}. If no tool is needed, reply with an empty actions list.
"""


def _extract_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end <= start:
        raise ValueError(f"Model reply was not JSON: {text[:200]!r}")
    return json.loads(text[start:end])


class OpenAIProvider:
    """OpenAI chat-completions provider. Requires OPENAI_API_KEY."""

    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        self.api_key = api_key
        self.model = model

    def _chat(self, prompt: str) -> str:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])

    def plan(self, task: str, tool_names: list[str]) -> Plan:
        prompt = _SYSTEM_PROMPT.format(tools=", ".join(tool_names))
        prompt += f"\nTask: {task}"
        data = _extract_json(self._chat(prompt))
        actions = [
            PlannedAction(tool=str(a["tool"]), args=dict(a.get("args", {})),
                          reasoning=str(a.get("reasoning", "")))
            for a in data.get("actions", [])
        ]
        return Plan(actions=actions, summary=str(data.get("summary", "")))

    def synthesise(self, task: str, observations: list[str]) -> str:
        prompt = (
            f"Task: {task}\nObservations:\n" + "\n".join(f"- {o}" for o in observations)
            + "\nWrite a short final answer summarising the observations."
        )
        return self._chat(prompt)


class AnthropicProvider:
    """Anthropic messages provider. Requires ANTHROPIC_API_KEY."""

    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-3-5-haiku-latest") -> None:
        self.api_key = api_key
        self.model = model

    def _chat(self, prompt: str) -> str:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            json={
                "model": self.model,
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=60,
        )
        resp.raise_for_status()
        blocks = resp.json()["content"]
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    def plan(self, task: str, tool_names: list[str]) -> Plan:
        prompt = _SYSTEM_PROMPT.format(tools=", ".join(tool_names))
        prompt += f"\nTask: {task}"
        data = _extract_json(self._chat(prompt))
        actions = [
            PlannedAction(tool=str(a["tool"]), args=dict(a.get("args", {})),
                          reasoning=str(a.get("reasoning", "")))
            for a in data.get("actions", [])
        ]
        return Plan(actions=actions, summary=str(data.get("summary", "")))

    def synthesise(self, task: str, observations: list[str]) -> str:
        prompt = (
            f"Task: {task}\nObservations:\n" + "\n".join(f"- {o}" for o in observations)
            + "\nWrite a short final answer summarising the observations."
        )
        return self._chat(prompt)


def build_llm(settings) -> LLMProvider:
    """Build the provider selected in ``settings`` (mock by default)."""
    if settings.llm_provider == "openai":
        return OpenAIProvider(api_key=settings.openai_api_key, model=settings.openai_model)
    if settings.llm_provider == "anthropic":
        return AnthropicProvider(
            api_key=settings.anthropic_api_key, model=settings.anthropic_model
        )
    return MockLLM()
