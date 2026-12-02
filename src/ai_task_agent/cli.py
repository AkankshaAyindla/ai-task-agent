"""Command-line interface for ai-task-agent.

Usage::

    # Run a single task
    python -m ai_task_agent.cli run --task "calculate 12 * 8"

    # Run all demo tasks end-to-end and save traces to output/
    python -m ai_task_agent.cli --demo

    # List the demo tasks
    python -m ai_task_agent.cli --list-demos

Traces are written as JSON files (one per task) under ``output/`` by
default; override with ``--output-dir`` or ``AI_TASK_AGENT_OUTPUT_DIR``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_task_agent.agent import Agent
from ai_task_agent.config import Settings
from ai_task_agent.demos import DEMO_TASKS


def _save_trace(result, output_dir: Path, name: str) -> Path:
    """Write a result's JSON trace to ``output_dir/<name>.json``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.json"
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path


def _print_result(result, trace_path: Path | None = None) -> None:
    """Print a human-readable summary of a run to stdout."""
    print(f"Task: {result.task}")
    print(f"Completed: {result.completed} | Steps used: {result.step_count} | "
          f"Tools called: {', '.join(result.tools_called) or 'none'}")
    print("Answer:")
    print(result.answer)
    if trace_path is not None:
        print(f"Trace saved to: {trace_path}")


def _run_task(agent: Agent, task: str, output_dir: Path, name: str) -> int:
    result = agent.run(task)
    trace_path = _save_trace(result, output_dir, name)
    _print_result(result, trace_path)
    return 0 if result.completed else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ai-task-agent",
        description="Autonomous tool-calling AI agent (offline mock LLM by default).",
    )
    parser.add_argument("--demo", action="store_true",
                        help="Run all demo tasks end-to-end and save traces.")
    parser.add_argument("--list-demos", action="store_true",
                        help="List the demo tasks and exit.")
    parser.add_argument("--task", help="Run a single task.")
    parser.add_argument("--output-dir", default=None,
                        help="Directory for JSON traces (default: output/).")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Override the guardrail step budget (default: 10).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    settings = Settings()
    if args.max_steps is not None:
        settings.max_steps = args.max_steps
    output_dir = Path(args.output_dir or settings.output_dir)

    if args.list_demos:
        for demo in DEMO_TASKS:
            print(f"{demo.id}: {demo.name}\n  {demo.task}")
        return 0

    agent = Agent(settings=settings)

    if args.demo:
        exit_code = 0
        for demo in DEMO_TASKS:
            # Demos are reproducible: start each one from an empty todo
            # store so the traces do not depend on earlier runs.
            todo_file = Path(settings.todo_path)
            if todo_file.exists():
                todo_file.unlink()
            print(f"\n=== {demo.id}: {demo.name} ===")
            code = _run_task(agent, demo.task, output_dir, demo.id)
            exit_code = max(exit_code, code)
        print(f"\nAll {len(DEMO_TASKS)} demo tasks finished. Traces in {output_dir}/")
        return exit_code

    if args.task:
        return _run_task(agent, args.task, output_dir, "task")

    print("Nothing to do. Use --task '...' or --demo. See --help.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
