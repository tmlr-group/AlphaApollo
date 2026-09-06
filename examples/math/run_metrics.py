"""Measured provenance derived from one completed Math WorkflowResult."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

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
            aliases = {
                "input_tokens": ("input_tokens", "prompt_tokens"),
                "output_tokens": ("output_tokens", "completion_tokens"),
                "cached_input_tokens": ("cached_input_tokens",),
            }
            for key, names in aliases.items():
                value = next((raw[name] for name in names if name in raw), 0)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    totals[key] += value
            details = raw.get("prompt_tokens_details")
            if "cached_input_tokens" not in raw and isinstance(details, dict):
                cached = details.get("cached_tokens", 0)
                if isinstance(cached, int) and not isinstance(cached, bool) and cached >= 0:
                    totals["cached_input_tokens"] += cached
    return totals


def tool_call_count(results: tuple[AgentResult, ...]) -> int:
    """Count model-emitted tool-call attempts, including policy refusals."""

    return sum(
        len(turn.generation_response.tool_calls) for result in results for turn in result.turns
    )


def tool_call_activity(results: tuple[AgentResult, ...]) -> tuple[dict[str, int], ...]:
    """Measure attempted versus actually executed tool calls for each Agent run.

    A generation-level ``tool_call`` proves only that the model requested a
    call. The Environment transition is the authority for whether policy
    refused it, the executor ran it, and the execution succeeded. Keeping the
    counts separate prevents a budget refusal from being reported as a real
    external-tool invocation.
    """

    activity: list[dict[str, int]] = []
    for iteration, result in enumerate(results, start=1):
        counts = {
            "iteration": iteration,
            "tool_call_attempts": 0,
            "executed_tool_calls": 0,
            "successful_tool_calls": 0,
            "failed_tool_calls": 0,
            "refused_tool_calls": 0,
            "unmatched_tool_calls": 0,
        }
        for turn in result.turns:
            calls = tuple(turn.generation_response.tool_calls)
            counts["tool_call_attempts"] += len(calls)
            if not calls:
                continue
            metadata = turn.environment_transition.metadata
            request = metadata.get("tool_request")
            record = metadata.get("tool_record")
            if isinstance(request, Mapping) and isinstance(record, Mapping):
                matched = sum(_matches_tool_execution(call, request, record) for call in calls)
                counts["executed_tool_calls"] += matched
                exit_code = record.get("exit_code")
                if matched == 1 and exit_code == 0:
                    counts["successful_tool_calls"] += 1
                elif matched == 1:
                    counts["failed_tool_calls"] += 1
                counts["unmatched_tool_calls"] += len(calls) - matched
            elif metadata.get("tool_refused") is not None:
                counts["refused_tool_calls"] += len(calls)
            else:
                counts["unmatched_tool_calls"] += len(calls)
        activity.append(counts)
    return tuple(activity)


def _matches_tool_execution(
    call: Any,
    request: Mapping[str, Any],
    record: Mapping[str, Any],
) -> bool:
    tool_name = getattr(call, "name", None)
    return (
        request.get("call_id") == getattr(call, "id", None)
        and request.get("tool_id") == tool_name
        and record.get("tool_id") == tool_name
    )


def agent_seconds(results: tuple[AgentResult, ...]) -> float | None:
    """Sum Runtime-owned wall times only when every invocation measured one."""

    values: list[float] = []
    for result in results:
        value = result.metadata.get("runtime_seconds")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            values.append(float(value))
    return sum(values) if len(values) == len(results) else None
