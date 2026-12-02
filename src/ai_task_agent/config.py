"""Configuration for ai-task-agent.

All settings come from constructor arguments or environment variables.
No secrets are read from files and no API key is ever required: the
default provider is the offline mock LLM.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    """Runtime settings for the agent, API server and CLI."""

    # LLM provider: "mock" (default, offline), "openai" or "anthropic".
    llm_provider: str = field(
        default_factory=lambda: os.environ.get("AI_TASK_AGENT_LLM", "mock").lower()
    )
    # API keys are only read from the environment, never from files.
    openai_api_key: str | None = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY")
    )
    anthropic_api_key: str | None = field(
        default_factory=lambda: os.environ.get("ANTHROPIC_API_KEY")
    )
    openai_model: str = field(
        default_factory=lambda: os.environ.get("AI_TASK_AGENT_OPENAI_MODEL", "gpt-4o-mini")
    )
    anthropic_model: str = field(
        default_factory=lambda: os.environ.get(
            "AI_TASK_AGENT_ANTHROPIC_MODEL", "claude-3-5-haiku-latest"
        )
    )
    # Guardrails.
    max_steps: int = field(
        default_factory=lambda: int(os.environ.get("AI_TASK_AGENT_MAX_STEPS", "10"))
    )
    # Directory the read_file tool is allowed to read from (sandbox root).
    data_dir: str = field(
        default_factory=lambda: os.environ.get("AI_TASK_AGENT_DATA_DIR", "data")
    )
    # Where the todo tool persists its JSON state.
    todo_path: str = field(
        default_factory=lambda: os.environ.get("AI_TASK_AGENT_TODO_PATH", "data/todos.json")
    )
    # Where CLI demo traces are written.
    output_dir: str = field(
        default_factory=lambda: os.environ.get("AI_TASK_AGENT_OUTPUT_DIR", "output")
    )

    def validate(self) -> None:
        """Raise ValueError if the settings are inconsistent."""
        if self.llm_provider not in {"mock", "openai", "anthropic"}:
            raise ValueError(
                f"Unknown LLM provider {self.llm_provider!r}; "
                "expected 'mock', 'openai' or 'anthropic'."
            )
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when AI_TASK_AGENT_LLM=openai.")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is required when AI_TASK_AGENT_LLM=anthropic."
            )
        if self.max_steps < 1:
            raise ValueError("max_steps must be at least 1.")
