"""Honest JSON projections and summaries for unified Math evaluations."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.records import WorkflowResult
from examples.math.run_metrics import tool_call_activity, tool_call_count

_SUMMARY_STATUSES = (
    "completed",
    "inconclusive",
    "incomplete",
    "pending",
    "blocked",
    "error",
    "timeout",
    "cancelled",
    "not_run",
    "unknown",
)


def plain_json(value: Any) -> Any:
    """Project supported immutable records onto ordinary JSON-compatible values."""

    if isinstance(value, Enum):
        return plain_json(value.value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: plain_json(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_json(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [plain_json(item) for item in sorted(value, key=repr)]
    raise TypeError(f"cannot project {type(value).__name__} as plain JSON")


def project_result(result: WorkflowResult) -> dict[str, Any]:
    """Project one native result without copying its full candidate text."""

    if not isinstance(result, WorkflowResult):
        raise TypeError("result must be a WorkflowResult")
    final = result.output if isinstance(result.output, VerificationResult) else None
    if result.status != "completed" or final is None:
        status = "incomplete"
    elif final.verdict == "inconclusive":
        status = "inconclusive"
    else:
        status = "completed"

    details = plain_json(final.details) if final is not None else None
    detail_mapping = details if isinstance(details, dict) else {}
    agents = _agent_results(result)
    decisive_agents = _decisive_agents(final, agents)
    runtime_failure = _runtime_failure(decisive_agents)
    if runtime_failure is not None:
        status, runtime_error = runtime_failure
    else:
        runtime_error = None
    activity = tool_call_activity(agents)
    return {
        "status": status,
        "verdict": None if final is None else final.verdict,
        "valid": _optional_bool(detail_mapping.get("valid")),
        "benchmark_success": _optional_bool(detail_mapping.get("benchmark_success")),
        "raw_score": detail_mapping.get("raw_score"),
        "score": detail_mapping.get("score"),
        "metrics": detail_mapping.get("metrics"),
        "details": details,
        "feedback": None if final is None else final.feedback,
        "error": runtime_error or _inconclusive_error(final, detail_mapping),
        "verification_history": [
            {
                "iteration": step.iteration,
                "step_id": step.step_id,
                "branch": step.branch_index,
                "verdict": step.output.verdict,
                "details": plain_json(step.output.details),
            }
            for step in result.steps
            if isinstance(step.output, VerificationResult)
        ],
        "agent_failures": _agent_failures(agents, decisive_agents),
        "models": _reported_models(agents),
        "tool_calls": {
            "attempted": tool_call_count(agents),
            "executed": sum(row["executed_tool_calls"] for row in activity),
            "unmatched": sum(row["unmatched_tool_calls"] for row in activity),
        },
        "tokens": _reported_tokens(agents),
        "request_id": None if final is None else final.request_id,
        "candidate_ref": None if final is None else final.candidate_ref,
        "candidate_sha256": None if final is None else final.candidate_sha256,
        "trajectory_refs": list(result.trajectory_refs),
    }


def summarize(
    rows: list[dict[str, Any]],
    manifest: list[Mapping[str, Any]],
    repeats: int,
) -> dict[str, Any]:
    """Summarize coverage and within-task repeats without mixing task score scales."""

    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    expected = len(manifest) * repeats
    status_counts = {status: 0 for status in _SUMMARY_STATUSES}
    for row in rows:
        status = row.get("status")
        key = status if isinstance(status, str) and status else "unknown"
        status_counts[key] = status_counts.get(key, 0) + 1
    status_counts["not_run"] += max(expected - len(rows), 0)

    task_rows = {_task_key(task): [] for task in manifest}
    for row in rows:
        task_rows.setdefault(_task_key(row), []).append(row)
    per_task = [_task_summary(task, task_rows.get(_task_key(task), [])) for task in manifest]
    completed_rows = [row for row in rows if row.get("status") == "completed"]
    known_successes = [
        row["benchmark_success"]
        for row in completed_rows
        if isinstance(row.get("benchmark_success"), bool)
    ]
    completed = status_counts["completed"]
    return {
        "selected_task_count": len(manifest),
        "repeats_per_task": repeats,
        "expected_attempts": expected,
        "recorded_attempts": len(rows),
        "completed_attempts": completed,
        "status_counts": status_counts,
        "coverage": {
            "completed": completed,
            "expected": expected,
            "rate": completed / expected if expected else None,
        },
        "benchmark_success": _success_summary(known_successes),
        "tasks": per_task,
    }


def _agent_results(result: WorkflowResult) -> tuple[AgentResult, ...]:
    agents: list[AgentResult] = []
    seen: set[int] = set()
    for step in result.steps:
        agent = (
            step.output
            if isinstance(step.output, AgentResult)
            else step.output.agent_result
            if isinstance(step.output, VerificationResult)
            else None
        )
        if agent is not None and id(agent) not in seen:
            agents.append(agent)
            seen.add(id(agent))
    return tuple(agents)


def _reported_models(agents: tuple[AgentResult, ...]) -> list[str] | None:
    models: list[str] = []
    for agent in agents:
        for turn in agent.turns:
            response = turn.generation_response
            metadata = getattr(response, "backend_metadata", {})
            model = metadata.get("model") if isinstance(metadata, Mapping) else None
            if isinstance(model, str) and model.strip() and model not in models:
                models.append(model)
    return models or None


def _reported_tokens(agents: tuple[AgentResult, ...]) -> dict[str, int | None]:
    aliases = {
        "input": ("input_tokens", "prompt_tokens", "input"),
        "output": ("output_tokens", "completion_tokens", "output"),
        "cached": ("cached_input_tokens", "cacheRead", "cache_read_input_tokens"),
    }
    totals: dict[str, int | None] = {key: None for key in aliases}
    for agent in agents:
        for turn in agent.turns:
            usage = getattr(turn.generation_response, "usage", {})
            if not isinstance(usage, Mapping):
                continue
            for key, names in aliases.items():
                value = next((usage[name] for name in names if name in usage), None)
                if key == "cached" and value is None:
                    prompt_details = usage.get("prompt_tokens_details")
                    if isinstance(prompt_details, Mapping):
                        value = prompt_details.get("cached_tokens")
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    totals[key] = (totals[key] or 0) + value
    return totals


def _decisive_agents(
    final: VerificationResult | None,
    agents: tuple[AgentResult, ...],
) -> tuple[AgentResult, ...]:
    decisive: list[AgentResult] = []
    if final is not None and final.agent_result is not None:
        decisive.append(final.agent_result)
    if final is not None and final.candidate_ref is not None:
        candidate = next(
            (agent for agent in reversed(agents) if agent.task_id == final.candidate_ref),
            None,
        )
        if candidate is not None and all(candidate is not item for item in decisive):
            decisive.append(candidate)
    if not decisive and agents:
        decisive.append(agents[-1])
    return tuple(decisive)


def _runtime_failure(agents: tuple[AgentResult, ...]) -> tuple[str, str] | None:
    for reported_reason, status in (
        ("timeout", "timeout"),
        ("external_error", "error"),
        ("error", "error"),
    ):
        for agent in agents:
            if agent.termination_reason == reported_reason:
                return (
                    status,
                    f"agent {agent.task_id!r} terminated with {reported_reason!r}",
                )
    return None


def _agent_failures(
    agents: tuple[AgentResult, ...],
    decisive_agents: tuple[AgentResult, ...],
) -> list[dict[str, Any]]:
    decisive_ids = {id(agent) for agent in decisive_agents}
    return [
        {
            "task_id": agent.task_id,
            "termination_reason": agent.termination_reason,
            "affects_status": id(agent) in decisive_ids,
        }
        for agent in agents
        if agent.termination_reason in {"timeout", "external_error", "error"}
    ]


def _inconclusive_error(
    result: VerificationResult | None,
    details: Mapping[str, Any],
) -> Any:
    if result is None or result.verdict != "inconclusive":
        return None
    metrics = details.get("metrics")
    sources = (details, metrics if isinstance(metrics, Mapping) else {})
    for source in sources:
        for key in ("error", "error_message", "error_reason", "reason"):
            value = source.get(key)
            if value is not None and value != "":
                return plain_json(value)
    return result.feedback or None


def _optional_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _task_key(row: Mapping[str, Any]) -> tuple[Any, Any]:
    return row.get("task_id"), row.get("official_task_id")


def _task_summary(task: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    completed = [row for row in rows if row.get("status") == "completed"]
    scores = [float(row["score"]) for row in completed if _finite_number(row.get("score"))]
    successes = [
        row["benchmark_success"]
        for row in completed
        if isinstance(row.get("benchmark_success"), bool)
    ]
    return {
        "task_id": plain_json(task.get("task_id")),
        "official_task_id": plain_json(task.get("official_task_id")),
        "attempts": len(rows),
        "completed_attempts": sum(row.get("status") == "completed" for row in rows),
        "score": {
            "count": len(scores),
            "best": max(scores) if scores else None,
            "mean": statistics.fmean(scores) if scores else None,
            "population_stdev": statistics.pstdev(scores) if scores else None,
        },
        "benchmark_success": _success_summary(successes),
    }


def _success_summary(values: Sequence[bool]) -> dict[str, Any]:
    successes = sum(values)
    known = len(values)
    return {
        "successes": successes,
        "denominator": known,
        "rate": successes / known if known else None,
    }


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


__all__ = ["plain_json", "project_result", "summarize"]
