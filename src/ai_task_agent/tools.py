"""Tool registry for ai-task-agent.

Every capability the agent has is a :class:`Tool`: a named function with
a JSON-schema-like argument spec. The agent can only call tools that are
registered, and the guardrails layer enforces an allowlist on top.

Safety rules enforced here:
- ``calculator`` evaluates arithmetic with a restricted AST — no names,
  no attribute access, no function calls, no imports.
- ``read_file`` can only read files inside the configured data directory
  (path-traversal attempts are rejected).
- ``web_search`` is a MOCK: it answers from a small built-in synthetic
  knowledge base and never touches the network.
- ``todo_*`` tools persist to a JSON file inside the data directory.
- There is deliberately no shell tool and no network tool.
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Synthetic knowledge base for the mock web search. Labelled synthetic so
# demo output is never mistaken for real search results.
_MOCK_WEB: dict[str, str] = {
    "capital of france": "Paris is the capital of France (synthetic mock result).",
    "capital of japan": "Tokyo is the capital of Japan (synthetic mock result).",
    "capital of germany": "Berlin is the capital of Germany (synthetic mock result).",
    "python": (
        "Python is a high-level programming language created by Guido van Rossum "
        "(synthetic mock result)."
    ),
    "fastapi": (
        "FastAPI is a modern Python web framework for building APIs "
        "(synthetic mock result)."
    ),
}

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expression: str) -> float:
    """Evaluate an arithmetic expression safely (AST whitelist, no names).

    Only numbers and ``+ - * / % ** //`` plus parentheses are allowed.
    Anything else (names, calls, attributes, imports) raises ValueError.
    """
    tree = ast.parse(expression, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARYOPS:
            return _UNARYOPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported expression element: {ast.dump(node)[:80]}")

    return _eval(tree)


@dataclass
class Tool:
    """A single callable tool with a name, description and argument spec."""

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., str]


@dataclass
class ToolRegistry:
    """Holds the tools and dispatches calls by name."""

    data_dir: Path = Path("data")
    todo_path: Path = Path("data/todos.json")
    tools: dict[str, Tool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.todo_path = Path(self.todo_path)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._register_defaults()

    # -- registration ------------------------------------------------------
    def register(self, tool: Tool) -> None:
        """Register (or replace) a tool by name."""
        self.tools[tool.name] = tool

    def names(self) -> list[str]:
        """Names of all registered tools, in registration order."""
        return list(self.tools)

    def describe(self) -> list[dict[str, Any]]:
        """JSON-friendly description of every tool (for the LLM prompt)."""
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self.tools.values()
        ]

    def call(self, name: str, args: dict[str, Any]) -> str:
        """Call a registered tool. Raises KeyError for unknown tools."""
        if name not in self.tools:
            raise KeyError(f"Unknown tool: {name!r}")
        return self.tools[name].func(**args)

    # -- default tools -----------------------------------------------------
    def _register_defaults(self) -> None:
        self.register(
            Tool(
                name="calculator",
                description="Evaluate an arithmetic expression, e.g. '3 * 899 * 1.08'.",
                parameters={
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
                func=lambda expression: (
                    f"calculator: {expression} = {safe_eval(expression)}"
                ),
            )
        )
        self.register(
            Tool(
                name="read_file",
                description="Read a text file inside the sandboxed data directory.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
                func=self._read_file,
            )
        )
        self.register(
            Tool(
                name="web_search",
                description=(
                    "Mock web search over a small synthetic knowledge base. "
                    "Offline only; results are labelled synthetic."
                ),
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
                func=self._web_search,
            )
        )
        self.register(
            Tool(
                name="todo_add",
                description="Add an item to the todo list.",
                parameters={
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                },
                func=self._todo_add,
            )
        )
        self.register(
            Tool(
                name="todo_list",
                description="List all current todo items.",
                parameters={"type": "object", "properties": {}},
                func=self._todo_list,
            )
        )
        self.register(
            Tool(
                name="todo_done",
                description="Mark a todo item done by its 1-based number.",
                parameters={
                    "type": "object",
                    "properties": {"number": {"type": "integer"}},
                    "required": ["number"],
                },
                func=self._todo_done,
            )
        )

    # -- tool implementations ----------------------------------------------
    def _read_file(self, path: str) -> str:
        """Read ``path`` only if it stays inside the data directory."""
        target = (self.data_dir / path).resolve()
        root = self.data_dir.resolve()
        if not target.is_relative_to(root):
            raise ValueError(f"Access denied: {path!r} is outside the data directory.")
        if not target.is_file():
            raise FileNotFoundError(f"File not found in data directory: {path!r}")
        return f"read_file: {path}:\n{target.read_text(encoding='utf-8')}"

    def _web_search(self, query: str) -> str:
        """Answer from the synthetic knowledge base; never hits the network."""
        key = query.strip().lower()
        if key in _MOCK_WEB:
            return f"web_search: {query!r} -> {_MOCK_WEB[key]}"
        known = ", ".join(sorted(_MOCK_WEB))
        return (
            f"web_search: no mock result for {query!r}. "
            f"Known synthetic topics: {known}."
        )

    def _load_todos(self) -> list[dict[str, Any]]:
        if not self.todo_path.exists():
            return []
        return json.loads(self.todo_path.read_text(encoding="utf-8"))

    def _save_todos(self, todos: list[dict[str, Any]]) -> None:
        self.todo_path.parent.mkdir(parents=True, exist_ok=True)
        self.todo_path.write_text(json.dumps(todos, indent=2), encoding="utf-8")

    def _todo_add(self, item: str) -> str:
        todos = self._load_todos()
        todos.append({"item": item, "done": False})
        self._save_todos(todos)
        return f"todo_add: added todo #{len(todos)}: {item!r}"

    def _todo_list(self) -> str:
        todos = self._load_todos()
        if not todos:
            return "todo_list: no todos yet."
        lines = [
            f"{i}. [{'x' if t['done'] else ' '}] {t['item']}"
            for i, t in enumerate(todos, start=1)
        ]
        return "todo_list:\n" + "\n".join(lines)

    def _todo_done(self, number: int) -> str:
        todos = self._load_todos()
        if number < 1 or number > len(todos):
            raise ValueError(f"No todo #{number}; there are {len(todos)} todos.")
        todos[number - 1]["done"] = True
        self._save_todos(todos)
        return f"todo_done: marked todo #{number} done: {todos[number - 1]['item']!r}"
