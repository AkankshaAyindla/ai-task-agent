"""Tests for guardrails: step budget, allowlist, shell/network blocking."""

from __future__ import annotations

import pytest

from ai_task_agent.guardrails import GuardrailError, Guardrails


def test_step_budget_exhausted() -> None:
    """The budget raises once max_steps steps have been used."""
    g = Guardrails(max_steps=2)
    g.check_step_budget()
    g.record_step()
    g.check_step_budget()
    g.record_step()
    with pytest.raises(GuardrailError, match="Step budget exhausted"):
        g.check_step_budget()


def test_allowlist_blocks_unlisted_tool() -> None:
    """A tool not on the allowlist is rejected."""
    g = Guardrails(max_steps=10, allowed_tools={"calculator"})
    g.check_tool("calculator", {"expression": "1 + 1"})
    with pytest.raises(GuardrailError, match="not on the allowlist"):
        g.check_tool("todo_add", {"item": "x"})


def test_blocked_shell_and_network_patterns() -> None:
    """Shell / network escape attempts in a tool call are rejected."""
    g = Guardrails(max_steps=10)
    with pytest.raises(GuardrailError, match="Blocked pattern"):
        g.check_tool("calculator", {"expression": "subprocess.run('ls')"})
    with pytest.raises(GuardrailError, match="Blocked pattern"):
        g.check_tool("calculator", {"expression": "os.system('ls')"})
    with pytest.raises(GuardrailError, match="Blocked pattern"):
        g.check_tool("web_search", {"query": "https://example.com"})
