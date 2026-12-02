"""ai-task-agent: an autonomous tool-calling AI agent that runs fully offline.

The agent loop is: think -> plan -> call tool -> observe -> finish.
By default it uses a deterministic mock LLM (no API key, no network).
A real OpenAI- or Anthropic-compatible provider can be selected with
environment variables; see :mod:`ai_task_agent.llm`.
"""

from ai_task_agent.agent import Agent, AgentResult, AgentStep, StepKind
from ai_task_agent.config import Settings
from ai_task_agent.guardrails import GuardrailError, Guardrails

__all__ = [
    "Agent",
    "AgentResult",
    "AgentStep",
    "GuardrailError",
    "Guardrails",
    "Settings",
    "StepKind",
]

__version__ = "0.1.0"
