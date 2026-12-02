"""Tests for the tool registry: calculator, file reader, mock search, todos."""

from __future__ import annotations

import pytest

from ai_task_agent.tools import ToolRegistry, safe_eval


def test_calculator_arithmetic(tmp_registry: ToolRegistry) -> None:
    """Basic arithmetic evaluates correctly."""
    assert "2912.76" in tmp_registry.call("calculator", {"expression": "3 * 899 * 1.08"})
    assert "135" in tmp_registry.call("calculator", {"expression": "45 * 3"})


def test_calculator_rejects_code_execution() -> None:
    """Names, calls and imports are rejected by the safe evaluator."""
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        safe_eval("x + 1")


def test_read_file_inside_sandbox(tmp_registry: ToolRegistry) -> None:
    """Reading a file inside the data directory works."""
    note = tmp_registry.data_dir / "notes" / "brief.txt"
    note.parent.mkdir(parents=True)
    note.write_text("synthetic note", encoding="utf-8")
    assert "synthetic note" in tmp_registry.call(
        "read_file", {"path": "notes/brief.txt"}
    )


def test_read_file_blocks_path_traversal(tmp_registry: ToolRegistry) -> None:
    """'../' escapes from the data directory are rejected."""
    with pytest.raises(ValueError, match="outside the data directory"):
        tmp_registry.call("read_file", {"path": "../secret.txt"})
    with pytest.raises(FileNotFoundError):
        tmp_registry.call("read_file", {"path": "missing.txt"})


def test_web_search_mock_is_synthetic(tmp_registry: ToolRegistry) -> None:
    """The mock search answers from its canned base and never uses the network."""
    result = tmp_registry.call("web_search", {"query": "capital of France"})
    assert "Paris" in result and "synthetic" in result
    unknown = tmp_registry.call("web_search", {"query": "capital of Mars"})
    assert "no mock result" in unknown


def test_todo_add_list_done(tmp_registry: ToolRegistry) -> None:
    """Todo add/list/done round-trips through the JSON store."""
    tmp_registry.call("todo_add", {"item": "review report"})
    tmp_registry.call("todo_add", {"item": "email team"})
    listing = tmp_registry.call("todo_list", {})
    assert "review report" in listing and "email team" in listing
    done = tmp_registry.call("todo_done", {"number": 1})
    assert "marked todo #1 done" in done
    assert "[x] review report" in tmp_registry.call("todo_list", {})
    with pytest.raises(ValueError):
        tmp_registry.call("todo_done", {"number": 99})


def test_unknown_tool_raises(tmp_registry: ToolRegistry) -> None:
    """Calling an unregistered tool raises KeyError."""
    with pytest.raises(KeyError):
        tmp_registry.call("shell", {"command": "ls"})
