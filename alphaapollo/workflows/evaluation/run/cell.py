# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Run exactly one matrix cell: execute the Workflow, then score it out of band.

This is the only module that reaches a model. Gold is applied strictly after
execution and never enters ``WorkflowInput`` or canonical persistence, so the
public/private separation established by the prepared dataset survives all the
way to the report.

Completed ``WorkflowResult`` children are projected into the historical
``traj.jsonl`` envelope so the reducer stays the sole source of persisted
token/tool metrics. Partial failure evidence is deliberately not claimed: a
Workflow exception is marked ``unavailable`` and forced to rerun rather than
recorded as a zero-cost ledger.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.grader import get_grader
from alphaapollo.common.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
    TrajectoryEvidenceError,
    reduce_trajectory_evidence,
)
from alphaapollo.common.trajectory.schemas import (
    TRAJECTORY_SCHEMA_VERSION,
    TrajectoryEventType,
)
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.ensemble import (
    declared_answers_equivalent,
    extract_declared_answer,
)
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    EvaluationRunConfig,
    coerce_config,
    run_config_for_cell,
)
from alphaapollo.workflows.evaluation.plan import Cell
from alphaapollo.workflows.evaluation.run.record import (
    RunRecord,
    _failure_record,
    _load_record,
    _problem_fingerprint,
    _write_result,
)
from alphaapollo.workflows.main import run_workflow
from alphaapollo.workflows.workflow import WorkflowInput, WorkflowResult

__all__ = ["run_cell", "supported_plan_modes"]


def supported_plan_modes() -> frozenset[str]:
    """Plan labels representable by the current canonical Workflow DSL."""

    return frozenset({"single", "ensemble"})


def _workflow_selection(config: EvaluationRunConfig) -> str:
    if config.run.workflow.ensemble is not None:
        return "ensemble"
    return "single"


def run_cell(
    config: object,
    cell: Cell,
    *,
    root: Path,
    tool_executor_factory: object | None,
    resume: bool,
    expected_digest: str,
    solver_backend: object | None = None,
    verifier_backend: object | None = None,
) -> RunRecord:
    """Execute one cell; extra legacy injection arguments fail before execution."""

    normalized = coerce_config(config)
    if any(
        value is not None for value in (tool_executor_factory, solver_backend, verifier_backend)
    ):
        raise EvaluationConfigError(
            "eval cells no longer accept legacy backend/tool injections; use canonical "
            "RunConfig resources"
        )
    run_dir = root / cell.condition / f"p{cell.problem_index:04d}" / f"sample-{cell.seed:03d}"
    result_path = run_dir / "result.json"
    traj_path = run_dir / "traj.jsonl"
    fingerprint = _problem_fingerprint(cell.problem, cell.public_input)
    selection = _workflow_selection(normalized)
    expected_plan_mode = None if selection == "single" else selection

    if resume and result_path.exists():
        cached = _load_record(
            result_path,
            cell,
            expected_digest,
            fingerprint,
            traj_path,
            expected_plan_mode,
        )
        if cached is not None:
            return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "artifacts").mkdir(exist_ok=True)
    if traj_path.exists():
        traj_path.write_text("", encoding="utf-8")
    session_id = f"p{cell.problem_index:04d}-{cell.condition}-s{cell.seed:03d}"
    workflow_input = (
        cell.public_input
        if cell.public_input is not None
        else WorkflowInput(
            input_id=session_id,
            problem=cell.problem.problem,
            metadata={"problem_id": cell.problem.id, "year": cell.problem.year},
        )
    )
    cell_config = run_config_for_cell(
        normalized,
        run_dir=run_dir,
        condition=cell.condition,
        seed=cell.seed,
    )

    start = time.perf_counter()
    try:
        outcomes = run_workflow(cell_config, inputs=(workflow_input,))
        if len(outcomes) != 1:
            raise RuntimeError(
                f"canonical run_workflow returned {len(outcomes)} rows for one eval cell"
            )
        outcome = outcomes[0]
        _write_trajectory_projection(outcome, traj_path, session_id=session_id)
    except Exception as exc:  # noqa: BLE001 - a live cell failure is durable and retryable
        wall = time.perf_counter() - start
        # ``run_workflow`` currently returns only complete WorkflowResult objects;
        # it has no injected recorder/on-step callback that could expose turns from
        # a failed execution.  Do not fabricate a complete zero-cost ledger for a
        # failure that may have happened after provider work.  The row is explicitly
        # unavailable and is never resumable.  A true partial lower bound is held for
        # #186's canonical recorder contract.
        record = _failure_record(
            cell,
            wall,
            traj_path,
            expected_plan_mode,
            metrics_evidence_status=(
                METRICS_EVIDENCE_PARTIAL
                if traj_path.exists() and traj_path.stat().st_size
                else METRICS_EVIDENCE_UNAVAILABLE
            ),
        )
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=f"{type(exc).__name__}: {exc}",
        )
        return record
    wall = time.perf_counter() - start

    metrics = _metrics(outcome, normalized, grader_id=cell.problem.grader_id)
    try:
        trajectory_metrics, evidence_gaps = reduce_trajectory_evidence(traj_path)
        metrics = replace(metrics, **asdict(trajectory_metrics))
        metrics_evidence_status = (
            METRICS_EVIDENCE_PARTIAL if evidence_gaps else METRICS_EVIDENCE_COMPLETE
        )
    except TrajectoryEvidenceError as exc:
        record = _failure_record(
            cell,
            wall,
            traj_path,
            expected_plan_mode,
            metrics_evidence_status=METRICS_EVIDENCE_UNAVAILABLE,
        )
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=f"trajectory metrics: {exc}",
        )
        return record
    try:
        correct = get_grader(cell.problem.grader_id).grade(
            metrics.final_answer,
            cell.problem.gold_answer,
        )
    except Exception as exc:  # noqa: BLE001 - scoring failures remain cell-local
        record = _failure_record(
            cell,
            wall,
            traj_path,
            expected_plan_mode,
            metrics_evidence_status=metrics_evidence_status,
        )
        _write_result(
            result_path,
            record,
            cell,
            expected_digest,
            fingerprint,
            error=f"scoring: {type(exc).__name__}: {exc}",
        )
        return record

    record = RunRecord(
        problem_id=cell.problem.id,
        problem_index=cell.problem_index,
        condition=cell.condition,
        seed=cell.seed,
        final_answer=metrics.final_answer,
        correct=correct,
        verdict=metrics.verdict,
        certified=metrics.certified,
        rounds=metrics.rounds,
        termination_reason=metrics.termination_reason,
        solver_tool_calls=metrics.solver_tool_calls,
        verifier_tool_calls=metrics.verifier_tool_calls,
        solver_tool_failures=metrics.solver_tool_failures,
        verifier_tool_failures=metrics.verifier_tool_failures,
        solver_python_tool_failures=metrics.solver_python_tool_failures,
        verifier_python_tool_failures=metrics.verifier_python_tool_failures,
        solver_python_tool_repairs=metrics.solver_python_tool_repairs,
        verifier_python_tool_repairs=metrics.verifier_python_tool_repairs,
        prompt_tokens=metrics.prompt_tokens,
        completion_tokens=metrics.completion_tokens,
        wall_seconds=wall,
        trajectory_location=str(traj_path.resolve()),
        resumed=False,
        plan_mode=metrics.plan_mode,
        n_branches=metrics.n_branches,
        vote=metrics.vote,
        metrics_evidence_status=metrics_evidence_status,
        metrics_evidence_gaps=evidence_gaps,
    )
    _write_result(
        result_path,
        record,
        cell,
        expected_digest,
        fingerprint,
        error=None,
    )
    return record


@dataclass(frozen=True, slots=True)
class _Metrics:
    final_answer: str | None
    verdict: str
    # Distinct from ``verdict``: a verifier can return a passing judgment without
    # certifying it. Only certification claims the answer was proven, so a
    # certified-but-wrong row is a verifier false positive worth counting.
    certified: bool
    rounds: int
    termination_reason: str
    solver_tool_calls: int = 0
    verifier_tool_calls: int = 0
    solver_tool_failures: int = 0
    verifier_tool_failures: int = 0
    solver_python_tool_failures: int = 0
    verifier_python_tool_failures: int = 0
    solver_python_tool_repairs: int = 0
    verifier_python_tool_repairs: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    plan_mode: str | None = None
    n_branches: int | None = None
    vote: dict[str, Any] | None = None


def _metrics(
    outcome: WorkflowResult,
    config: EvaluationRunConfig,
    *,
    grader_id: str = "integer_answer",
) -> _Metrics:
    selected_branch = outcome.selected_branch_index
    output_text = _output_text(outcome.output)
    extract = get_grader(grader_id).extract
    final_answer = extract(output_text) or (output_text.strip() or None)
    selected_steps = [
        step
        for step in outcome.steps
        if selected_branch is None or step.branch_index == selected_branch
    ]
    final_verification = _final_output_verification(outcome)
    verifier_rounds = sum(
        1 for step in selected_steps if isinstance(step.output, VerificationResult)
    )
    termination_reason = (
        outcome.output.termination_reason
        if isinstance(outcome.output, AgentResult)
        else "verified"
        if isinstance(outcome.output, VerificationResult)
        else outcome.status
    )
    ensemble = config.run.workflow.ensemble
    selection = _workflow_selection(config)
    return _Metrics(
        final_answer=final_answer,
        verdict=(
            str(final_verification.verdict) if final_verification is not None else "inconclusive"
        ),
        certified=final_verification is not None and bool(final_verification.certified),
        rounds=verifier_rounds,
        termination_reason=termination_reason,
        plan_mode=None if selection == "single" else selection,
        n_branches=ensemble.replicas if ensemble is not None else None,
        vote=(
            _ensemble_vote(outcome, selection_key=ensemble.selection_key, extract=extract)
            if ensemble is not None
            else None
        ),
    )


def _ensemble_vote(
    outcome: WorkflowResult,
    *,
    selection_key: str,
    extract: Callable[[str | None], str | None],
) -> dict[str, Any]:
    final_by_branch: dict[int, AgentResult | VerificationResult] = {}
    for step in outcome.steps:
        if step.step_id == outcome.selected_step_id:
            final_by_branch[step.branch_index] = step.output
    groups: list[dict[str, Any]] = []
    abstained: list[int] = []
    for branch, output in sorted(final_by_branch.items()):
        if isinstance(output, VerificationResult) and output.verdict != "pass":
            abstained.append(branch)
            continue
        text = _output_text(output)
        stripped = text.strip()
        if selection_key == "exact_text":
            answer = extract(text) or (stripped or None)
            group_key = stripped or None
        elif selection_key == "declared_answer":
            answer = extract_declared_answer(text)
            group_key = answer
        else:  # pragma: no cover - protected by EnsembleConfig validation
            raise ValueError(f"unsupported ensemble selection key {selection_key!r}")
        if answer is None or group_key is None:
            abstained.append(branch)
            continue
        matching = next(
            (
                group
                for group in groups
                if (
                    group["key"] == group_key
                    if selection_key == "exact_text"
                    else declared_answers_equivalent(group["answer"], answer)
                )
            ),
            None,
        )
        if matching is None:
            groups.append({"key": group_key, "answer": answer, "branches": [branch]})
        else:
            matching["branches"].append(branch)
    selected_text = _output_text(outcome.output)
    selected = (
        extract_declared_answer(selected_text)
        if selection_key == "declared_answer"
        else extract(selected_text) or (selected_text.strip() or None)
    )
    return {
        "winner": selected,
        "groups": [
            {
                "answer": group["answer"],
                "count": len(group["branches"]),
                "branches": group["branches"],
            }
            for group in groups
        ],
        "abstained": abstained,
    }


def _output_text(output: object) -> str:
    if isinstance(output, AgentResult):
        return output.final_text
    if isinstance(output, VerificationResult):
        # The agent result, when present, is the verifier's judgment JSON and
        # trajectory.  The scoreable solution is the candidate to which that
        # judgment is cryptographically/identically bound.
        return output.candidate
    return ""


def _final_output_verification(outcome: WorkflowResult) -> VerificationResult | None:
    """Return only a verifier judgment bound to the selected final output.

    A terminal ``VerificationResult`` is already the selected, candidate-bound
    output.  An ``AgentResult`` can inherit a prior judgment only when it is the
    exact producing result named by ``candidate_ref`` and its text and digest
    still match.  In particular, a finalizer has a different task identity, so
    its output cannot inherit a verifier verdict even if it copies or rewrites
    an earlier answer.
    """

    output = outcome.output
    if output is None:
        return None
    selected_steps = [
        step
        for step in outcome.steps
        if (outcome.selected_branch_index is None)
        or step.branch_index == outcome.selected_branch_index
    ]
    if not any(
        step.step_id == outcome.selected_step_id and step.output is output
        for step in selected_steps
    ):
        return None
    if isinstance(output, VerificationResult):
        return output
    if not isinstance(output, AgentResult):  # pragma: no cover - WorkflowResult validates this
        return None

    candidate_sha256 = hashlib.sha256(output.final_text.encode("utf-8")).hexdigest()
    for step in reversed(selected_steps):
        verification = step.output
        if not isinstance(verification, VerificationResult):
            continue
        if (
            verification.candidate_ref == output.task_id
            and verification.candidate == output.final_text
            and verification.candidate_sha256 == candidate_sha256
        ):
            return verification
    return None


def _write_trajectory_projection(
    outcome: WorkflowResult,
    path: Path,
    *,
    session_id: str,
) -> None:
    """Project canonical child turns into the established metrics evidence shape."""

    events: list[dict[str, Any]] = []
    for step in outcome.steps:
        role = "verifier" if isinstance(step.output, VerificationResult) else "solver"
        agent = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        if agent is None:
            continue
        branch_id = f"branch-{step.branch_index}"
        round_index = step.iteration - 1
        for turn in agent.turns:
            raw_usage = getattr(turn.generation_response, "usage", None)
            usage = raw_usage if isinstance(raw_usage, Mapping) else {}
            prompt_tokens, prompt_error = _token_count(usage, "prompt_tokens")
            completion_tokens, completion_error = _token_count(usage, "completion_tokens")
            usage_errors = [
                error for error in (prompt_error, completion_error) if error is not None
            ]
            if raw_usage is not None and not isinstance(raw_usage, Mapping):
                usage_errors.insert(0, "model_usage: provider usage is not a mapping")
            payload: dict[str, Any] = {
                "role": role,
                "round": round_index,
                "turn": turn.index,
                "capture_kind": "model_interaction",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "workflow_step_id": step.step_id,
                "task_id": agent.task_id,
            }
            if usage_errors:
                # Counts remain conservative integer lower bounds for the current
                # report schema, while the durable gap prevents them from being
                # mistaken for provider-reported zero usage.
                payload["event_errors"] = usage_errors
            events.append(
                _trajectory_event(
                    session_id=session_id,
                    branch_id=branch_id,
                    event_type=TrajectoryEventType.EVIDENCE_ADDED,
                    payload=payload,
                )
            )
            tool_event = _tool_event_payload(
                turn.environment_transition,
                role=role,
                round_index=round_index,
                turn_index=turn.index,
            )
            if tool_event is not None:
                event_type, payload = tool_event
                events.append(
                    _trajectory_event(
                        session_id=session_id,
                        branch_id=branch_id,
                        event_type=event_type,
                        payload=payload,
                    )
                )
    if not events:
        raise TrajectoryEvidenceError("canonical WorkflowResult contains no model turns")
    encoded = (
        "\n".join(
            json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False)
            for event in events
        )
        + "\n"
    )
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, path)


def _trajectory_event(
    *,
    session_id: str,
    branch_id: str,
    event_type: TrajectoryEventType,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "type": event_type.value,
        "event_id": str(uuid.uuid4()),
        "session_id": session_id,
        "branch_id": branch_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "payload": dict(payload),
        "trajectory_schema_version": TRAJECTORY_SCHEMA_VERSION,
    }


def _token_count(usage: Mapping[str, Any], key: str) -> tuple[int, str | None]:
    if key not in usage:
        return 0, f"model_usage.{key}: provider did not report this count"
    value = usage[key]
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value, None
    return 0, f"model_usage.{key}: provider returned an invalid count"


def _tool_event_payload(
    transition: object,
    *,
    role: str,
    round_index: int,
    turn_index: int,
) -> tuple[TrajectoryEventType, dict[str, Any]] | None:
    metadata = getattr(transition, "metadata", {})
    if not isinstance(metadata, Mapping):
        return None
    request = metadata.get("tool_request")
    if not isinstance(request, Mapping):
        return None
    error = metadata.get("tool_error")
    response = metadata.get("tool_response")
    failed = isinstance(error, Mapping)
    if isinstance(response, Mapping):
        exit_code = response.get("exit_code")
        failed = failed or (
            isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0
        )
    payload: dict[str, Any] = {
        "role": role,
        "round": round_index,
        "turn": turn_index,
        "request": dict(request),
        "tool_id": request.get("tool_id"),
        "response": dict(response) if isinstance(response, Mapping) else None,
    }
    if isinstance(error, Mapping):
        payload.update(
            {
                "stage": error.get("stage"),
                "code": error.get("code"),
                "attempted": error.get("attempted"),
            }
        )
        if request.get("tool_id") is None and error.get("stage") == "parse":
            payload["canonicalization_status"] = "rejected_before_resolution"
    return (
        TrajectoryEventType.TOOL_FAILED if failed else TrajectoryEventType.TOOL_CALLED,
        payload,
    )
