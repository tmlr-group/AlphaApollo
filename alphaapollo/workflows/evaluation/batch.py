# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Resumable AIME matrix over the canonical Workflow composition root.

Evaluation owns matrix scheduling, out-of-band scoring, cache identity, and the
stable ``result.json`` view.  It does not own an agent loop: every new cell is a
``WorkflowInput`` executed by :func:`alphaapollo.workflows.main.run_workflow`.

Completed canonical ``WorkflowResult`` children are projected into the
historical ``traj.jsonl`` evidence envelope, so the PR #182 reducer remains the
sole source of persisted token/tool metrics for successful cells.  Partial
failure evidence is not claimed: until #186 provides a canonical recorder seam,
a Workflow exception is marked ``unavailable`` and forced to rerun.  Gold answers
are used only after Workflow execution and never enter ``WorkflowInput`` or
canonical persistence.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.trajectory.schemas import (
    TRAJECTORY_SCHEMA_VERSION,
    TrajectoryEventType,
)
from alphaapollo.data_preprocess import read_prepared
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.ensemble import (
    declared_answers_equivalent,
    extract_declared_answer,
)
from alphaapollo.workflows.evaluation.aime import (
    DATASETS,
    AimeProblem,
    check_aime_answer,
    load_dataset,
)
from alphaapollo.workflows.evaluation.answers import extract_final_answer
from alphaapollo.workflows.evaluation.config import (
    EvaluationConfigError,
    EvaluationRunConfig,
    coerce_config,
    config_digest,
    run_config_for_cell,
)
from alphaapollo.workflows.evaluation.trajectory_metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
    TrajectoryEvidenceError,
    materialize_trajectory_metrics,
    reduce_trajectory_evidence,
    refresh_trajectory_metrics,
)
from alphaapollo.workflows.main import load_prepared_inputs, run_workflow
from alphaapollo.workflows.workflow import WorkflowInput, WorkflowResult

__all__ = [
    "METRICS_EVIDENCE_COMPLETE",
    "METRICS_EVIDENCE_PARTIAL",
    "METRICS_EVIDENCE_UNAVAILABLE",
    "RESULT_SCHEMA_VERSION",
    "RunRecord",
    "run_batch",
    "supported_plan_modes",
]

ProgressFn = Callable[["RunRecord"], None]
_SUPPORTED_DATASETS = frozenset(DATASETS)
RESULT_SCHEMA_VERSION = 1
_PLAN_MODE_FIELDS = ("plan_mode", "n_branches", "vote", "retries_exhausted")


def supported_plan_modes() -> frozenset[str]:
    """Plan labels representable by the current canonical Workflow DSL."""

    return frozenset({"single", "ensemble"})


def _workflow_selection(config: EvaluationRunConfig) -> str:
    if config.run.workflow.ensemble is not None:
        return "ensemble"
    return "single"


def _problem_fingerprint(
    problem: AimeProblem,
    public_input: WorkflowInput | None = None,
) -> str:
    payload = json.dumps(
        {
            "statement": problem.problem,
            "gold": problem.gold_answer,
            "public_input_id": None if public_input is None else public_input.input_id,
            "public_metadata": None if public_input is None else dict(public_input.metadata),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One completed (or resumed) run's stable evaluation-side row."""

    problem_id: str
    problem_index: int
    condition: str
    seed: int
    final_answer: str | None
    correct: bool | None
    verdict: str
    rounds: int
    termination_reason: str
    solver_tool_calls: int
    verifier_tool_calls: int
    solver_tool_failures: int
    verifier_tool_failures: int
    solver_python_tool_failures: int = field(default=0, kw_only=True)
    verifier_python_tool_failures: int = field(default=0, kw_only=True)
    solver_python_tool_repairs: int = field(default=0, kw_only=True)
    verifier_python_tool_repairs: int = field(default=0, kw_only=True)
    prompt_tokens: int
    completion_tokens: int
    wall_seconds: float
    trajectory_location: str
    resumed: bool
    plan_mode: str | None = None
    n_branches: int | None = None
    vote: dict[str, Any] | None = None
    retries_exhausted: tuple[str, ...] | None = None
    metrics_evidence_status: str = field(default=METRICS_EVIDENCE_COMPLETE, kw_only=True)
    metrics_evidence_gaps: tuple[str, ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if self.metrics_evidence_status not in {
            METRICS_EVIDENCE_COMPLETE,
            METRICS_EVIDENCE_PARTIAL,
            METRICS_EVIDENCE_UNAVAILABLE,
        }:
            raise ValueError(f"invalid metrics evidence status {self.metrics_evidence_status!r}")
        if isinstance(self.metrics_evidence_gaps, (str, bytes)):
            raise TypeError("metrics_evidence_gaps must be a sequence of strings")
        gaps = tuple(self.metrics_evidence_gaps)
        if any(not isinstance(gap, str) or not gap for gap in gaps):
            raise ValueError("metrics_evidence_gaps must contain non-empty strings")
        if self.metrics_evidence_status == METRICS_EVIDENCE_COMPLETE and gaps:
            raise ValueError("complete metrics evidence cannot declare gaps")
        object.__setattr__(self, "metrics_evidence_gaps", gaps)

    def to_json(self) -> dict[str, Any]:
        data = {key: getattr(self, key) for key in self.__slots__ if key != "resumed"}
        for key in _PLAN_MODE_FIELDS:
            if data.get(key) is None:
                data.pop(key, None)
        if not self.metrics_evidence_gaps:
            data.pop("metrics_evidence_gaps", None)
        return data


@dataclass(frozen=True, slots=True)
class _Cell:
    problem: AimeProblem
    problem_index: int
    condition: str
    seed: int
    public_input: WorkflowInput | None = None


def run_batch(
    config: object,
    *,
    workdir: str | Path,
    problems: list[AimeProblem] | None = None,
    tool_executor_factory: object | None = None,
    resume: bool = True,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[RunRecord]:
    """Run ``problems x conditions x k`` through canonical Workflows, resumably."""

    normalized = coerce_config(config)
    evaluation = normalized.evaluation
    if normalized.run.evaluation is None and evaluation.dataset not in _SUPPORTED_DATASETS:
        raise EvaluationConfigError(
            f"unknown evaluation.dataset {evaluation.dataset!r}; "
            f"supported: {sorted(_SUPPORTED_DATASETS)}"
        )
    if tool_executor_factory is not None:
        raise EvaluationConfigError(
            "tool_executor_factory is a legacy execution injection; canonical tool "
            "composition is owned by #186"
        )
    # Validate the whole experiment before creating any cell.  A mixed matrix must
    # never complete no_tool rows and then discover that a labelled tool arm was
    # silently executed without tools.
    for condition in evaluation.conditions:
        run_config_for_cell(
            normalized,
            run_dir=Path(workdir) / ".preflight",
            condition=condition,
            seed=evaluation.seed_base,
        )

    task_rows: list[tuple[AimeProblem, WorkflowInput | None]]
    if problems is not None:
        task_rows = [(problem, None) for problem in problems]
    else:
        task_rows = _align_public_inputs_with_private_gold(
            normalized,
            load_prepared_inputs(normalized.run),
        )
    if evaluation.limit is not None:
        task_rows = task_rows[: evaluation.limit]

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    cells = [
        _Cell(
            problem=task,
            problem_index=index,
            condition=condition,
            seed=evaluation.seed_base + sample,
            public_input=public_input,
        )
        for index, (task, public_input) in enumerate(task_rows)
        for condition in evaluation.conditions
        for sample in range(evaluation.k)
    ]
    if reverse:
        cells = list(reversed(cells))
    if shard is not None:
        shard_i, shard_n = shard
        if (
            isinstance(shard_i, bool)
            or isinstance(shard_n, bool)
            or not isinstance(shard_i, int)
            or not isinstance(shard_n, int)
            or shard_n < 1
            or not 0 <= shard_i < shard_n
        ):
            raise ValueError(f"invalid shard {shard!r}: need 0 <= i < n")
        cells = [cell for position, cell in enumerate(cells) if position % shard_n == shard_i]

    expected_digest = config_digest(normalized)

    def execute(cell: _Cell) -> RunRecord:
        record = _run_cell(
            normalized,
            cell,
            root=root,
            tool_executor_factory=None,
            resume=resume,
            expected_digest=expected_digest,
        )
        if progress is not None:
            progress(record)
        return record

    workers = min(evaluation.concurrency, len(cells)) or 1
    if workers == 1:
        return [execute(cell) for cell in cells]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(execute, cells))


def _align_public_inputs_with_private_gold(
    config: EvaluationRunConfig,
    inputs: Sequence[WorkflowInput],
) -> list[tuple[AimeProblem, WorkflowInput]]:
    """Bind prepared public rows to evaluation-owned gold without leaking it.

    The public ``RunConfig.dataset`` is authoritative for statement, order, and
    selected split.  The bundled evaluation registry supplies only the private
    gold keyed by stable ``task_uid`` or ``source_record_id`` (with source order
    only as a compatibility fallback for explicitly injected public fixtures).
    Statement equality is checked so a changed public file can never be scored
    against an unrelated answer key.
    """

    if config.run.evaluation is not None:
        prepared = config.run.evaluation
        try:
            tasks = read_prepared(
                prepared.source_id,
                prepared.version,
                prepared.dataset_root,
            )
        except (OSError, TypeError, ValueError) as exc:
            raise EvaluationConfigError(
                f"could not load prepared dataset {prepared.source_id!r}: {exc}"
            ) from exc
        unsupported = sorted(
            {
                task.grading.grader_id
                for task in tasks
                if task.grading.grader_id != "integer_answer"
            }
        )
        if unsupported:
            raise EvaluationConfigError(
                f"AIME evaluation requires grader_id='integer_answer', got {unsupported}"
            )
        private_rows = [
            AimeProblem(
                id=task.identity.task_uid,
                problem=task.public.statement,
                gold_answer=task.private.answer,
                year=str(task.private.extra.get("year", "")),
                url=task.lineage.source_uri,
            )
            for task in tasks
        ]
    else:
        private_rows = load_dataset(config.evaluation.dataset)
    by_id = {row.id: row for row in private_rows}
    by_task_uid = (
        {row.id: row for row in private_rows}
        if config.run.evaluation is not None
        else {
            hashlib.sha256(f"{config.evaluation.dataset}\0{row.id}".encode()).hexdigest()[:32]: row
            for row in private_rows
        }
    )
    input_ids = [item.input_id for item in inputs]
    if len(set(input_ids)) != len(input_ids):
        raise EvaluationConfigError("prepared public dataset contains duplicate task_uids")
    if config.run.evaluation is not None and set(input_ids) != set(by_task_uid):
        missing_private = sorted(set(input_ids) - set(by_task_uid))
        orphaned_private = sorted(set(by_task_uid) - set(input_ids))
        raise EvaluationConfigError(
            "public/private task_uid mismatch: "
            f"missing private={missing_private}, orphaned private={orphaned_private}"
        )
    aligned: list[tuple[AimeProblem, WorkflowInput]] = []
    used_private_ids: set[str] = set()
    for index, item in enumerate(inputs):
        raw_source_id = item.metadata.get("source_record_id")
        source_id = str(raw_source_id) if raw_source_id is not None else None
        if source_id is not None:
            private = by_id.get(source_id)
            if private is None:
                raise EvaluationConfigError(
                    f"prepared dataset input {item.input_id!r} references unknown "
                    f"source_record_id {source_id!r}"
                )
        elif item.input_id in by_task_uid:
            private = by_task_uid[item.input_id]
        elif index < len(private_rows):
            private = private_rows[index]
        else:
            raise EvaluationConfigError(
                "prepared dataset has more public rows than the evaluation answer registry"
            )
        if item.problem.strip() != private.problem.strip():
            raise EvaluationConfigError(
                f"prepared dataset input {item.input_id!r} does not match private "
                f"evaluation statement {private.id!r}"
            )
        if private.id in used_private_ids:
            raise EvaluationConfigError(
                f"prepared dataset maps more than one public row to private record {private.id!r}"
            )
        used_private_ids.add(private.id)
        aligned.append(
            (
                AimeProblem(
                    id=private.id,
                    problem=item.problem,
                    gold_answer=private.gold_answer,
                    year=private.year,
                    url="",
                ),
                item,
            )
        )
    return aligned


def _run_cell(
    config: object,
    cell: _Cell,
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

    metrics = _metrics(outcome, normalized)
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
        correct = check_aime_answer(metrics.final_answer, cell.problem.gold_answer)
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


def _metrics(outcome: WorkflowResult, config: EvaluationRunConfig) -> _Metrics:
    selected_branch = outcome.selected_branch_index
    output_text = _output_text(outcome.output)
    final_answer = extract_final_answer(output_text) or (output_text.strip() or None)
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
        rounds=verifier_rounds,
        termination_reason=termination_reason,
        plan_mode=None if selection == "single" else selection,
        n_branches=ensemble.replicas if ensemble is not None else None,
        vote=(
            _ensemble_vote(outcome, selection_key=ensemble.selection_key)
            if ensemble is not None
            else None
        ),
    )


def _ensemble_vote(outcome: WorkflowResult, *, selection_key: str) -> dict[str, Any]:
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
            answer = extract_final_answer(text) or (stripped or None)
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
        else extract_final_answer(selected_text) or (selected_text.strip() or None)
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


def _failure_record(
    cell: _Cell,
    wall: float,
    traj_path: Path,
    plan_mode: str | None = None,
    *,
    metrics_evidence_status: str = METRICS_EVIDENCE_UNAVAILABLE,
) -> RunRecord:
    record = RunRecord(
        problem_id=cell.problem.id,
        problem_index=cell.problem_index,
        condition=cell.condition,
        seed=cell.seed,
        final_answer=None,
        correct=None,
        verdict="error",
        rounds=0,
        termination_reason="error",
        solver_tool_calls=0,
        verifier_tool_calls=0,
        solver_tool_failures=0,
        verifier_tool_failures=0,
        solver_python_tool_failures=0,
        verifier_python_tool_failures=0,
        solver_python_tool_repairs=0,
        verifier_python_tool_repairs=0,
        prompt_tokens=0,
        completion_tokens=0,
        wall_seconds=wall,
        trajectory_location=str(traj_path.resolve()),
        resumed=False,
        plan_mode=plan_mode,
        metrics_evidence_status=metrics_evidence_status,
    )
    if metrics_evidence_status == METRICS_EVIDENCE_UNAVAILABLE:
        return record
    try:
        metrics, gaps = reduce_trajectory_evidence(traj_path)
    except TrajectoryEvidenceError:
        return replace(record, metrics_evidence_status=METRICS_EVIDENCE_UNAVAILABLE)
    resolved_status = (
        METRICS_EVIDENCE_PARTIAL
        if metrics_evidence_status == METRICS_EVIDENCE_PARTIAL or gaps
        else METRICS_EVIDENCE_COMPLETE
    )
    return replace(
        record,
        **asdict(metrics),
        metrics_evidence_status=resolved_status,
        metrics_evidence_gaps=gaps,
    )


def _write_result(
    path: Path,
    record: RunRecord,
    cell: _Cell,
    expected_digest: str,
    fingerprint: str,
    *,
    error: str | None,
) -> None:
    payload = {
        **record.to_json(),
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "gold_answer": cell.problem.gold_answer,
        "config_digest": expected_digest,
        "problem_fingerprint": fingerprint,
    }
    if error is not None:
        payload["error"] = error
    trajectory = Path(record.trajectory_location)
    if record.metrics_evidence_status == METRICS_EVIDENCE_UNAVAILABLE:
        payload["metrics_evidence_status"] = METRICS_EVIDENCE_UNAVAILABLE
    else:
        try:
            payload = materialize_trajectory_metrics(
                payload,
                trajectory,
                status=record.metrics_evidence_status,
            )
        except TrajectoryEvidenceError as exc:
            if error is None:
                raise
            payload["metrics_evidence_status"] = METRICS_EVIDENCE_UNAVAILABLE
            payload["metrics_evidence_error"] = str(exc)
    _write_json(path, payload)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _load_record(
    path: Path,
    cell: _Cell,
    expected_digest: str,
    fingerprint: str,
    traj_path: Path,
    expected_plan_mode: str | None = None,
) -> RunRecord | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("problem_id") != cell.problem.id:
        return None
    if data.get("problem_index") != cell.problem_index:
        return None
    if data.get("config_digest") != expected_digest:
        return None
    if data.get("problem_fingerprint") != fingerprint:
        return None
    if data.get("plan_mode") != expected_plan_mode:
        return None
    if data.get("termination_reason") == "error":
        return None
    if data.get("result_schema_version") != RESULT_SCHEMA_VERSION:
        return None
    evidence_status = data.get("metrics_evidence_status")
    if evidence_status not in {None, METRICS_EVIDENCE_COMPLETE}:
        return None
    try:
        data, refreshed = refresh_trajectory_metrics(data, traj_path)
    except TrajectoryEvidenceError:
        return None
    if evidence_status is None:
        data["metrics_evidence_status"] = (
            METRICS_EVIDENCE_PARTIAL
            if data.get("metrics_evidence_gaps")
            else METRICS_EVIDENCE_COMPLETE
        )
        refreshed = True
    if data.get("metrics_evidence_status") != METRICS_EVIDENCE_COMPLETE:
        return None
    if refreshed:
        _write_json(path, data)
    try:
        return RunRecord(
            problem_id=data["problem_id"],
            problem_index=data["problem_index"],
            condition=data["condition"],
            seed=data["seed"],
            final_answer=data["final_answer"],
            correct=data["correct"],
            verdict=data["verdict"],
            rounds=data["rounds"],
            termination_reason=data["termination_reason"],
            solver_tool_calls=data["solver_tool_calls"],
            verifier_tool_calls=data["verifier_tool_calls"],
            solver_tool_failures=data["solver_tool_failures"],
            verifier_tool_failures=data["verifier_tool_failures"],
            solver_python_tool_failures=data["solver_python_tool_failures"],
            verifier_python_tool_failures=data["verifier_python_tool_failures"],
            solver_python_tool_repairs=data["solver_python_tool_repairs"],
            verifier_python_tool_repairs=data["verifier_python_tool_repairs"],
            prompt_tokens=data["prompt_tokens"],
            completion_tokens=data["completion_tokens"],
            wall_seconds=data["wall_seconds"],
            trajectory_location=data["trajectory_location"],
            resumed=True,
            plan_mode=data.get("plan_mode"),
            n_branches=data.get("n_branches"),
            vote=data.get("vote"),
            retries_exhausted=(
                tuple(data["retries_exhausted"]) if data.get("retries_exhausted") else None
            ),
            metrics_evidence_status=data.get("metrics_evidence_status", METRICS_EVIDENCE_COMPLETE),
            metrics_evidence_gaps=tuple(data.get("metrics_evidence_gaps", ())),
        )
    except (KeyError, TypeError, ValueError):
        return None
