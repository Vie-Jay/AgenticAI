from __future__ import annotations

from .typing import ResearchPlan
from ..agents import run_research_sync


def _draft_build_plan(topic: str, research_summary: str) -> ResearchPlan:
    """
    Super simple post-processing step that converts free-form research into a
    lightweight "plan" structure. In a real app you might have a dedicated
    planning agent here instead of this rule-based logic.
    """
    steps: list[str] = [
        f"Define the concrete user task for: {topic}",
        "List the tools (APIs, files, services) the agent will need.",
        "Design an interaction loop (inputs, outputs, memory).",
        "Start with a single-agent workflow and only add more agents if needed.",
    ]

    return ResearchPlan(
        topic=topic,
        research_summary=research_summary,
        suggested_steps=steps,
    )


def run_research_workflow(topic: str) -> str:
    """
    Entry point used by the CLI.

    - Calls the ResearchAgent to get a summary.
    - Wraps it into a simple build plan.
    - Returns a human-readable string.
    """
    research_summary = run_research_sync(topic)
    plan = _draft_build_plan(topic, research_summary)

    steps_block = "\n".join(f"- {step}" for step in plan.suggested_steps)
    return (
        f"# Research summary for: {plan.topic}\n\n"
        f"{plan.research_summary}\n\n"
        f"## Suggested build steps\n\n"
        f"{steps_block}\n"
    )


