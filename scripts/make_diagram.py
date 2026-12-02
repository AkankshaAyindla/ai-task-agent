"""Generate docs/architecture.svg with matplotlib (no external tools)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(10.0, 7.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7.0)
ax.axis("off")

NAVY = "#1f3864"
TEAL = "#0e7c7b"
LIGHT = "#e8f0f8"
AMBER = "#f2b705"
GREY = "#5a6b7c"


def box(x, y, w, h, title, body, face=LIGHT, edge=NAVY):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            facecolor=face, edgecolor=edge, linewidth=1.4,
        )
    )
    ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top",
            fontsize=10, fontweight="bold", color=NAVY)
    if body:
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top",
                fontsize=8, color="#222222", linespacing=1.5)


def arrow(x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                        mutation_scale=13, color=NAVY, linewidth=1.3)
    )


ax.text(5, 6.85, "ai-task-agent — Architecture", ha="center", va="top",
        fontsize=15, fontweight="bold", color=NAVY)

# Entry points (left column)
box(0.2, 5.35, 2.4, 1.05, "CLI", "python -m ai_task_agent.cli\n--demo  ·  --task ...")
box(0.2, 3.95, 2.4, 1.05, "FastAPI", "uvicorn ai_task_agent.api:app\nGET /health  ·  POST /run")

# Agent loop (centre)
ax.add_patch(
    FancyBboxPatch(
        (2.9, 2.55), 4.4, 3.9,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#fff7dd", edgecolor=AMBER, linewidth=1.6,
    )
)
ax.text(5.1, 6.22, "Agent Loop", ha="center", va="top",
        fontsize=11, fontweight="bold", color=NAVY)
ax.text(5.1, 5.92, "think → plan → act → observe → finish", ha="center", va="top",
        fontsize=8.5, color=GREY)
loop_steps = ["1  Think / plan", "2  Call tool", "3  Observe result",
              "4  Finish & answer"]
for i, step in enumerate(loop_steps):
    y = 5.45 - i * 0.68
    ax.add_patch(
        FancyBboxPatch(
            (3.3, y - 0.26), 3.6, 0.52,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor="white", edgecolor=TEAL, linewidth=1.1,
        )
    )
    ax.text(5.1, y, step, ha="center", va="center", fontsize=9.5, color="#222222")
    if i < len(loop_steps) - 1:
        ax.add_patch(FancyArrowPatch((5.1, y - 0.28), (5.1, y - 0.40),
                                     arrowstyle="-|>", mutation_scale=10,
                                     color=TEAL, linewidth=1.1))

arrow(2.6, 5.87, 2.9, 5.87)
arrow(2.6, 4.47, 2.9, 4.47)

# Guardrails + LLM (right column)
box(7.6, 5.35, 2.2, 1.05, "Guardrails", "max steps · allowlist\nno shell / no network",
    face="#fdecea", edge="#b3261e")
box(7.6, 3.95, 2.2, 1.05, "LLM Provider", "MockLLM (offline, default)\nOpenAI / Claude via env var",
    face="#e6f4ea", edge=TEAL)
arrow(7.3, 5.87, 7.6, 5.87)
arrow(7.3, 4.47, 7.6, 4.47)

# Tool registry (bottom centre)
box(2.9, 0.95, 4.4, 1.15, "Tool Registry",
    "calculator  ·  read_file (sandboxed)\nweb_search (mock)  ·  todo_add / list / done",
    face=LIGHT)
arrow(5.1, 2.55, 5.1, 2.12)

# Trace output (bottom right)
box(7.6, 0.95, 2.2, 1.15, "Trace / Output", "step trace → JSON\noutput/demo-*.json",
    face="#e6f4ea", edge=TEAL)
arrow(7.3, 1.52, 7.6, 1.52)

ax.text(5, 0.45, "Runs fully offline by default — no API key, no network. All demo data is synthetic.",
        ha="center", va="bottom", fontsize=8.5, color=GREY, style="italic")

fig.savefig("docs/architecture.svg", format="svg", bbox_inches="tight")
print("saved docs/architecture.svg")
