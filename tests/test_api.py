"""Tests for the FastAPI service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from ai_task_agent.api import app

client = TestClient(app)


def test_health() -> None:
    """GET /health returns ok."""
    assert client.get("/health").json() == {"status": "ok"}


def test_list_demos() -> None:
    """GET /demos returns the three demo tasks."""
    demos = client.get("/demos").json()
    assert len(demos) == 3
    assert demos[0]["id"] == "demo-1-cost-and-todo"


def test_run_endpoint_calculates() -> None:
    """POST /run executes the agent loop and returns the trace."""
    resp = client.post("/run", json={"task": "calculate 12 * 8"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["completed"] is True
    assert body["tools_called"] == ["calculator"]
    assert body["steps_used"] == 1
    assert "96" in body["answer"]


def test_run_endpoint_rejects_empty_task() -> None:
    """POST /run validates that the task is non-empty."""
    assert client.post("/run", json={"task": ""}).status_code == 422
