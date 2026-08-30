"""Measured provenance derived from one completed Math WorkflowResult."""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime, timezone

from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.workflows.config import WorkflowConfig
from alphaapollo.workflows.records import WorkflowResult


def unique_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def codex_version() -> str:
    executable = shutil.which("codex")
    if executable is None:
        raise RuntimeError("codex is not on PATH")
    completed = subprocess.run(
        [executable, "--version"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    version = completed.stdout.strip()
    if not version:
        raise RuntimeError("codex --version returned no version text")
    return version


def feedback_round_budget(config: WorkflowConfig) -> int:
    revision_edges = [
        transition
        for transition in config.transitions
        if transition.source == "evaluate" and transition.target == "revise"
    ]
    if len(revision_edges) != 1 or revision_edges[0].max_iterations is None:
        raise RuntimeError("feedback workflow must have one bounded evaluate-to-revise transition")
    return revision_edges[0].max_iterations + 1


def agent_results(result: WorkflowResult) -> tuple[AgentResult, ...]:
    return tuple(step.output for step in result.steps if isinstance(step.output, AgentResult))


def usage(results: tuple[AgentResult, ...]) -> dict[str, int]:
    totals = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    for result in results:
        for turn in result.turns:
            raw = turn.generation_response.usage
            if not isinstance(raw, dict):
                raw = dict(raw)
            for key in totals:
                value = raw.get(key, 0)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    totals[key] += value
    return totals


def tool_call_count(results: tuple[AgentResult, ...]) -> int:
    return sum(
        len(turn.generation_response.tool_calls) for result in results for turn in result.turns
    )


def agent_seconds(results: tuple[AgentResult, ...]) -> float:
    """Sum Runtime-owned wall times without inventing missing measurements."""

    total = 0.0
    for result in results:
        value = result.metadata.get("runtime_seconds")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            total += float(value)
    return total
