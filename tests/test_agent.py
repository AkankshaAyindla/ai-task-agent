"""Tests for the agent loop and the mock LLM planner."""

from __future__ import annotations

from ai_task_agent.agent import Agent, StepKind
from ai_task_agent.demos import DEMO_TASKS
from ai_task_agent.llm import MockLLM


def test_mock_llm_plans_cost_task() -> None:
    """The mock planner turns a cost task into calculator + todo_add."""
    plan = MockLLM().plan(DEMO_TASKS[0].task, ["calculator", "todo_add"])
    assert [a.tool for a in plan.actions] == ["calculator", "todo_add"]
    assert plan.actions[0].args["expression"] == "3 * 899 * (1 + 8/100)"


def test_mock_llm_plans_search_and_read() -> None:
    """The mock planner turns a research task into web_search + read_file."""
    plan = MockLLM().plan(
        DEMO_TASKS[1].task, ["web_search", "read_file", "calculator"]
    )
    assert [a.tool for a in plan.actions] == ["web_search", "read_file"]


def test_mock_llm_empty_plan_for_unknown_task() -> None:
    """A task with no recognised intent produces an empty plan."""
    plan = MockLLM().plan("tell me a joke", ["calculator"])
    assert plan.actions == []


def test_agent_demo_1_cost_and_todo(agent: Agent) -> None:
    """Demo 1: calculator + todo_add, correct total, completed."""
    result = agent.run(DEMO_TASKS[0].task)
    assert result.completed
    assert result.tools_called == ["calculator", "todo_add"]
    assert result.step_count == 2
    assert "2912.76" in result.answer
    assert "review the quote" in result.answer


def test_agent_demo_2_search_and_read(agent: Agent, tmp_registry) -> None:
    """Demo 2: web_search + read_file over the synthetic brief."""
    note = tmp_registry.data_dir / "notes" / "synthetic_brief.txt"
    note.parent.mkdir(parents=True)
    note.write_text("Project: Aurora (synthetic example)", encoding="utf-8")
    result = agent.run(DEMO_TASKS[1].task)
    assert result.completed
    assert result.tools_called == ["web_search", "read_file"]
    assert "Paris" in result.answer
    assert "Aurora" in result.answer


def test_agent_demo_3_plan_day(agent: Agent) -> None:
    """Demo 3: three todo_adds, a todo_list and a calculation."""
    result = agent.run(DEMO_TASKS[2].task)
    assert result.completed
    assert result.tools_called == [
        "todo_add", "todo_add", "todo_add", "todo_list", "calculator",
    ]
    assert result.step_count == 5
    assert "135" in result.answer


def test_agent_trace_has_all_kinds(agent: Agent) -> None:
    """The trace records think, tool_call, observation and finish steps."""
    result = agent.run("calculate 2 + 2")
    kinds = {s.kind for s in result.steps}
    assert {StepKind.THINK, StepKind.TOOL_CALL, StepKind.OBSERVATION,
            StepKind.FINISH} <= kinds


def test_agent_stops_at_step_budget(tmp_registry) -> None:
    """An agent with max_steps=2 stops after two tool calls."""
    from ai_task_agent.config import Settings
    from ai_task_agent.guardrails import Guardrails

    settings = Settings(data_dir=str(tmp_registry.data_dir),
                        todo_path=str(tmp_registry.todo_path), max_steps=2)
    limited = Agent(
        settings=settings, registry=tmp_registry,
        guardrails=Guardrails(max_steps=2, allowed_tools=set(tmp_registry.names())),
    )
    result = limited.run(DEMO_TASKS[2].task)  # needs 5 tool calls
    assert not result.completed
    assert result.step_count == 2
    assert "guardrail" in result.answer.lower()


def test_agent_unknown_intent_completes_without_tools(agent: Agent) -> None:
    """A task with no tool intent completes with no tool calls."""
    result = agent.run("tell me a joke")
    assert result.completed
    assert result.tools_called == []
