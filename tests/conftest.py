"""Shared pytest fixtures for ai-task-agent tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the src layout importable without an install step.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_task_agent.agent import Agent  # noqa: E402
from ai_task_agent.config import Settings  # noqa: E402
from ai_task_agent.tools import ToolRegistry  # noqa: E402


@pytest.fixture()
def tmp_registry(tmp_path: Path) -> ToolRegistry:
    """A tool registry sandboxed to a temporary directory."""
    return ToolRegistry(data_dir=tmp_path / "data", todo_path=tmp_path / "data" / "todos.json")


@pytest.fixture()
def agent(tmp_registry: ToolRegistry) -> Agent:
    """An agent wired to the mock LLM and a sandboxed registry."""
    settings = Settings(data_dir=str(tmp_registry.data_dir),
                        todo_path=str(tmp_registry.todo_path))
    return Agent(settings=settings, registry=tmp_registry)
