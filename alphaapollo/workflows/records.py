# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Workflow records and their persistence, verified loading, and Robotics plans.

Resume and report adapters share file verification here. Episode semantics remain
in Reasoning; the reader reuses its validated projection to check the stored score.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from alphaapollo.common.trajectory.metrics import (
    METRICS_EVIDENCE_COMPLETE,
    METRICS_EVIDENCE_PARTIAL,
    METRICS_EVIDENCE_UNAVAILABLE,
    TrajectoryEvidenceError,
    materialize_trajectory_metrics,
    reduce_trajectory_evidence,
    refresh_trajectory_metrics,
)
from alphaapollo.reasoning.robotics.manifests import (
    ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
    ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION,
    EpisodeEvidenceRejection,
    EpisodeProjection,
    EvaluationEvidence,
    RoboticsRunManifest,
    build_episode_evidence_payload,
    robot_episode_fingerprint,
    robot_episode_plan_digest,
    validate_episode_evidence,
)
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.config import (
    RoleConfig,
    StepConfig,
    TransitionConfig,
    WorkflowConfig,
    _freeze_json_mapping,
)

if TYPE_CHECKING:
    from alphaapollo.workflows.data import Cell

__all__ = [
    "EpisodeReadback",
    "EvaluationEvidence",
    "ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION",
    "ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION",
    "RoboticsRunManifest",
    "StepResult",
    "WorkflowResumeStep",
    "RESULT_SCHEMA_VERSION",
    "RunRecord",
    "ScoredTask",
    "Workflow",
    "WorkflowInput",
    "WorkflowResult",
    "load_run_record",
    "read_episode",
    "read_robotics_episode_plan",
    "write_robotics_episode_plan",
    "robotics_episode_schedule",
    "robotics_artifact_coverage",
    "write_robot_episode_evidence",
    "write_robotics_run_manifest",
    "write_run_record",
]

WorkflowStepOutput = AgentResult | VerificationResult


@dataclass(frozen=True, slots=True)
class Workflow:
    """A validated topology with immutable, indexed lookup tables."""

    config: WorkflowConfig
    _steps: Mapping[str, StepConfig] = field(init=False, repr=False, compare=False)
    _roles: Mapping[str, RoleConfig] = field(init=False, repr=False, compare=False)
    _transitions: Mapping[str, tuple[tuple[int, TransitionConfig], ...]] = field(
        init=False, repr=False, compare=False
    )
    _output_step_id: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, WorkflowConfig):
            raise TypeError("config must be a WorkflowConfig")
        steps = MappingProxyType({step.id: step for step in self.config.steps})
        roles = MappingProxyType({role.id: role for role in self.config.roles})
        outgoing: dict[str, list[tuple[int, TransitionConfig]]] = {
            step.id: [] for step in self.config.steps
        }
        for index, transition in enumerate(self.config.transitions):
            outgoing[transition.source].append((index, transition))
        transitions = MappingProxyType(
            {step_id: tuple(values) for step_id, values in outgoing.items()}
        )
        output_step_id = next(step.id for step in self.config.steps if step.output)
        object.__setattr__(self, "_steps", steps)
        object.__setattr__(self, "_roles", roles)
        object.__setattr__(self, "_transitions", transitions)
        object.__setattr__(self, "_output_step_id", output_step_id)

    @classmethod
    def from_config(cls, config: WorkflowConfig) -> Workflow:
        """Create an immutable execution plan from an already validated config."""

        return cls(config=config)

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def entry_step(self) -> str:
        return self.config.entry_step

    @property
    def output_step_id(self) -> str:
        return self._output_step_id

    @property
    def ensemble_replicas(self) -> int:
        return self.config.ensemble.replicas if self.config.ensemble is not None else 1

    @property
    def execution_limit(self) -> int:
        """A defensive cap implied solely by the finite declarative graph."""

        loop_budget = sum(transition.max_iterations or 0 for transition in self.config.transitions)
        return len(self.config.steps) * (loop_budget + 1)

    def get_step(self, step_id: str) -> StepConfig:
        """Return a step or raise a useful error for an unknown id."""

        try:
            return self._steps[step_id]
        except KeyError as exc:
            raise KeyError(f"unknown workflow step {step_id!r}") from exc

    def get_role(self, role_id: str) -> RoleConfig:
        """Return the immutable role record referenced by a step."""

        try:
            return self._roles[role_id]
        except KeyError as exc:
            raise KeyError(f"unknown workflow role {role_id!r}") from exc

    def transitions_from(self, step_id: str) -> tuple[tuple[int, TransitionConfig], ...]:
        """Return ordered ``(config index, transition)`` pairs."""

        try:
            return self._transitions[step_id]
        except KeyError as exc:
            raise KeyError(f"unknown workflow step {step_id!r}") from exc


@dataclass(frozen=True, slots=True)
class WorkflowInput:
    """Public workflow input plus an Environment-only task payload.

    ``metadata`` may be rendered into prompts. ``task_payload`` is carried to
    the Runtime-owned Environment and is deliberately excluded from template
    values and invocation attribution.
    """

    input_id: str
    problem: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    task_payload: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.input_id, str) or not self.input_id.strip():
            raise ValueError("input_id must be a non-empty string")
        if not isinstance(self.problem, str) or not self.problem.strip():
            raise ValueError("problem must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if not isinstance(self.task_payload, Mapping):
            raise TypeError("task_payload must be a mapping")
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, "workflow input.metadata"),
        )
        object.__setattr__(
            self,
            "task_payload",
            _freeze_json_mapping(self.task_payload, "workflow input.task_payload"),
        )


@dataclass(frozen=True, slots=True)
class StepResult:
    """One Workflow node outcome without a duplicate output wrapper."""

    input_id: str
    step_id: str
    role: str
    iteration: int
    branch_index: int
    output: WorkflowStepOutput

    def __post_init__(self) -> None:
        for name in ("input_id", "step_id", "role"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise TypeError("iteration must be an int")
        if self.iteration < 1:
            raise ValueError("iteration must be at least one")
        if isinstance(self.branch_index, bool) or not isinstance(self.branch_index, int):
            raise TypeError("branch_index must be an int")
        if self.branch_index < 0:
            raise ValueError("branch_index must be non-negative")
        if not isinstance(self.output, (AgentResult, VerificationResult)):
            raise TypeError("output must be an AgentResult or VerificationResult")


@dataclass(frozen=True, slots=True)
class WorkflowResumeStep:
    """One previously completed agent step offered for strict replay.

    The executor, rather than memory, supplies input, branch, and role authority
    after proving that these coordinates follow the configured Workflow graph.
    """

    step_id: str
    iteration: int
    output: AgentResult

    def __post_init__(self) -> None:
        if not isinstance(self.step_id, str) or not self.step_id.strip():
            raise ValueError("step_id must be a non-empty string")
        if isinstance(self.iteration, bool) or not isinstance(self.iteration, int):
            raise TypeError("iteration must be an int")
        if self.iteration < 1:
            raise ValueError("iteration must be at least one")
        if not isinstance(self.output, AgentResult):
            raise TypeError("output must be an AgentResult")


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    """Stable orchestration output plus all child trajectory-bearing results.

    ``steps`` directly retains every :class:`AgentResult`; each AgentResult owns
    its complete trajectory.  ``trajectory_refs`` contains the corresponding
    stable task ids until Common defines a persistent canonical reference type.
    """

    input_id: str
    workflow_name: str
    steps: tuple[StepResult, ...]
    output: WorkflowStepOutput | None
    selected_step_id: str | None
    selected_branch_index: int | None
    status: str
    trajectory_refs: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.input_id, str) or not self.input_id.strip():
            raise ValueError("input_id must be a non-empty string")
        if not isinstance(self.workflow_name, str) or not self.workflow_name.strip():
            raise ValueError("workflow_name must be a non-empty string")
        object.__setattr__(self, "steps", tuple(self.steps))
        if not all(isinstance(step, StepResult) for step in self.steps):
            raise TypeError("steps must contain only StepResult records")
        if self.output is not None and not isinstance(
            self.output, (AgentResult, VerificationResult)
        ):
            raise TypeError("output must be an AgentResult, VerificationResult, or None")
        if self.status not in {"completed", "incomplete"}:
            raise ValueError("status must be 'completed' or 'incomplete'")
        if self.status == "completed" and self.output is None:
            raise ValueError("a completed WorkflowResult requires output")
        if self.output is None and (
            self.selected_step_id is not None or self.selected_branch_index is not None
        ):
            raise ValueError("an output-less result cannot declare a selected step or branch")
        object.__setattr__(self, "trajectory_refs", _child_trajectory_refs(self.steps))


def _child_trajectory_refs(steps: tuple[StepResult, ...]) -> tuple[str, ...]:
    refs: list[str] = []
    seen: set[str] = set()
    for step in steps:
        result = step.output if isinstance(step.output, AgentResult) else step.output.agent_result
        if result is not None and result.task_id not in seen:
            refs.append(result.task_id)
            seen.add(result.task_id)
    return tuple(refs)


@dataclass(frozen=True, slots=True)
class ScoredTask:
    """Private gold and grader metadata bound after model execution is planned.

    ``metadata`` is the dataset-shaped descriptive tail (AIME's ``year``, and
    whatever an equivalent key is for another benchmark). It is deliberately a
    mapping rather than named fields so that adding a benchmark does not add a
    column here that every other benchmark leaves empty. Whoever populates it
    owns the boundary decision, because :meth:`public_view` hands it to the model.
    """

    id: str
    problem: str
    gold_answer: str  # gold; kept out of the loop, used only for scoring
    metadata: Mapping[str, str] = field(default_factory=dict)
    grader_id: str = "integer_answer"

    def __post_init__(self) -> None:
        if not self.id.strip() or not self.problem.strip() or not self.grader_id.strip():
            raise ValueError("scored task id, problem, and grader_id must be non-empty")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("scored task metadata must be a mapping")
        if any(not isinstance(value, str) for value in self.metadata.values()):
            raise TypeError("scored task metadata values must be strings")
        object.__setattr__(
            self,
            "metadata",
            _freeze_json_mapping(self.metadata, "scored task.metadata"),
        )

    def public_view(self) -> dict[str, str]:
        """Return exactly the fields allowed to cross into a ``WorkflowInput``.

        This is the public projection of a record that also holds the gold
        answer. Everything returned here reaches the process that runs the
        model, so adding a key is adding it to the prompt side of the
        public/private boundary -- and reading ``gold_answer`` from here would
        put the answer in the prompt. Widen it only with that in mind, and only
        for a value whose producer has already restricted it to public content.
        """

        return {"problem_id": self.id, **self.metadata}


# v2: ``final_answer`` is the grader-extracted answer only. A v1 ledger could
# hold the entire model output there whenever extraction found nothing, and its
# ``correct`` was graded from that text -- ``False`` under ``exact_match`` and
# ``math_expression``, ``None`` under ``integer_answer``. Resuming such a row
# would keep publishing "answered wrongly" for a run that answered nothing, so
# the bump forces those cells to re-run rather than be read under the new rule.
#
# v3: the shipped solver presets end on a terminal certification verifier, so
# ``rounds`` counts one more step than it did and ``verdict`` now describes the
# answer the run reports rather than an intermediate proposal nothing scored.
# ``unreadable_verifier_outputs`` and ``revisions`` are new and a v2 cell cannot
# supply them -- defaulting them to 0 would publish "nothing was unreadable"
# and "nothing was revised" for a run that measured neither. The bump makes
# those cells re-run instead.
#
# v4: ``output_truncated`` is new and a v3 cell cannot supply it. Defaulting it
# to ``false`` would publish "this reply was not cut off" for a run that never
# looked, and the whole point of the field is to separate a model that stated no
# answer from one the sampler cut off at ``max_tokens`` -- opposite diagnoses
# that were previously the same ``correct: null`` row. The evidence is in the
# cell's ``canonical/trajectories.jsonl``, but scoring reads the ledger, so the
# bump makes those cells re-run rather than be read under the new rule.
#
# v5: optional robotics evaluation evidence joins Workflow rows in the same
# ledger. Ordinary Workflow rows retain their v4 measurements. Only robotics
# rows need the subsequent versions' identity and evidence contracts.
#
# v6: a robotics row references a complete, digested Episode trace and records
# the evaluator identity that produced it. Older rows cannot prove either, so
# accepting them for resume would let a new evaluator publish stale evidence.
#
# v7 binds robotics rows to requested scope and a resolved RunManifest digest,
# and retains complete JSON evidence for each Driver decision. Older rows cannot
# prove those facts and must rerun rather than be reinterpreted.
RESULT_SCHEMA_VERSION = 7
# v3 records the closed public Driver request instead of the private Episode
# and raw Backend observation, and resume reprojects that request from the
# private trace before accepting it.
# v4 records every public RGB view's orientation, including an explicit null
# when the Backend did not declare one, so resume can detect orientation changes
# while reprojecting the private observation trace.
# v5 adds RunManifest/scope binding, complete Driver evidence, and interactive
# Driver execution semantics to the Episode trace.
_PLAN_MODE_FIELDS = ("plan_mode", "n_branches", "vote", "retries_exhausted")


def _problem_fingerprint(
    problem: ScoredTask,
    public_input: WorkflowInput | None = None,
) -> str:
    identity = {
        "statement": problem.problem,
        "gold": problem.gold_answer,
        "grader_id": problem.grader_id,
        "public_input_id": None if public_input is None else public_input.input_id,
        "public_metadata": None if public_input is None else dict(public_input.metadata),
    }
    if public_input is not None and public_input.task_payload:
        # The private payload can change the Environment trajectory and reward
        # while every public field stays identical.  Hash it into the cell
        # identity without persisting the payload itself.  Omitting an empty
        # payload preserves the fingerprints of existing public-only runs.
        identity["task_payload"] = dict(public_input.task_payload)
    payload = json.dumps(
        identity,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One completed (or resumed) run's stable scoring/report row."""

    problem_id: str
    problem_index: int
    condition: str
    seed: int
    # Only what the dataset's grader could extract; ``None`` means the run stated
    # no answer, never "the answer was empty prose". ``correct`` is then ``None``
    # (unscoreable) under every shipped grader, and the transcript that explains
    # the absence stays in this cell's sibling ``canonical/`` files.
    final_answer: str | None
    correct: bool | None
    verdict: str
    certified: bool = field(default=False, kw_only=True)
    # Verifier steps on the selected branch. The shipped solver presets end on a
    # terminal certification step, so a run that passed first try records 2.
    rounds: int
    # Verifier steps whose reply could not be read. Their ``verdict`` is
    # ``inconclusive`` -- the only value the contract allows -- so without this
    # count a verifier that was never read is indistinguishable from one that
    # deliberated and declined to decide.
    unreadable_verifier_outputs: int = field(default=0, kw_only=True)
    # Step executions after the first for the same step. Non-zero exactly when
    # the Workflow looped, which is what the report's "revised runs" column
    # asks. Recorded rather than inferred from ``rounds > 1``, because
    # ``rounds`` now includes a certification step every run performs.
    repeated_steps: int = field(default=0, kw_only=True)
    termination_reason: str
    # Whether the reply that produced the scored answer was cut off at the
    # sampler's ``max_tokens``. Read beside ``correct``, never instead of it:
    # ``correct: None`` says the run is unscoreable and this says why it might
    # be. "The model stated no answer" is a capability limit answered by a
    # different model or prompt; "the model was cut off" is a configuration bug
    # answered by raising a number, and the two used to be the same row.
    #
    # Scoring is deliberately unaffected. A truncated reply that still carries an
    # extractable answer is graded exactly like an untruncated one -- the report
    # counts it here instead of failing the cell.
    output_truncated: bool = field(default=False, kw_only=True)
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
    # RESERVED, currently never written: the verifiers whose bounded retry edge
    # was spent without ever passing. #160's DAG engine filled it from its
    # ``plan_audit``; that engine was retired and the canonical WorkflowExecutor
    # has not been given a producer, so ``report._plan_mode_summary``'s
    # "retries exhausted" section cannot fire today and no result.json carries
    # the key. The signal is still available -- ``WorkflowExecutor``
    # ``_select_transition`` is exactly where a ``not_passed`` budget runs out
    # and the terminal fallback is taken -- and is worth restoring, because
    # without it an answer produced after four failed verifications and a
    # first-time clean pass are the same row. Kept rather than deleted so the
    # reader in ``report`` keeps its contract; see ``tests/workflows/
    # test_report.py::test_the_retries_exhausted_section_has_a_reader_but_no_producer``.
    retries_exhausted: tuple[str, ...] | None = None
    metrics_evidence_status: str = field(default=METRICS_EVIDENCE_COMPLETE, kw_only=True)
    metrics_evidence_gaps: tuple[str, ...] = field(default=(), kw_only=True)
    evaluation: EvaluationEvidence | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.evaluation is not None and not isinstance(self.evaluation, EvaluationEvidence):
            raise TypeError("evaluation must be EvaluationEvidence or None")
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
        if self.evaluation is None:
            data.pop("evaluation", None)
        else:
            data["evaluation"] = self.evaluation.to_json()
        return data


def _failure_record(
    cell: Cell,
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


def _record_payload(
    record: RunRecord,
    *,
    identity_digest: str,
    fingerprint: str,
) -> dict[str, Any]:
    return {
        **record.to_json(),
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "config_digest": identity_digest,
        "problem_fingerprint": fingerprint,
    }


def _write_result(
    path: Path,
    record: RunRecord,
    cell: Cell,
    expected_digest: str,
    fingerprint: str,
    *,
    error: str | None,
) -> None:
    payload = _record_payload(record, identity_digest=expected_digest, fingerprint=fingerprint)
    payload["gold_answer"] = cell.problem.gold_answer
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


def write_robotics_run_manifest(
    path: Path,
    manifest: RoboticsRunManifest,
    *,
    allow_existing: bool = True,
) -> str:
    """Atomically publish one resolved manifest without replacing a conflict.

    A fully flushed temporary inode is linked into place with no replacement.
    Concurrent writers can therefore publish the same identity idempotently
    when ``allow_existing`` is true, while a different identity fails without
    ever exposing a partial document. Non-resumable real runs set
    ``allow_existing`` false so only one process can reserve the output root.
    """

    if not isinstance(path, Path):
        raise TypeError("path must be a pathlib.Path")
    if not isinstance(manifest, RoboticsRunManifest):
        raise TypeError("manifest must be a RoboticsRunManifest")
    if not isinstance(allow_existing, bool):
        raise TypeError("allow_existing must be a bool")
    payload = manifest.to_json()
    canonical_payload = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )

    def verify_existing() -> None:
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"existing RunManifest is unreadable: {exc}") from exc
        try:
            existing_canonical = json.dumps(
                existing,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"existing RunManifest is unreadable: {exc}") from exc
        if existing_canonical != canonical_payload:
            raise ValueError("existing RunManifest conflicts with the resolved run identity")

    if path.exists():
        if not allow_existing:
            raise ValueError("RunManifest already exists for a non-resumable run")
        verify_existing()
        return manifest.digest

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if not allow_existing:
                raise ValueError("RunManifest already exists for a non-resumable run") from None
            verify_existing()
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    return manifest.digest


def write_robot_episode_evidence(
    path: Path,
    result: object,
    *,
    evaluator_identity: str,
) -> str:
    """Persist one complete robot Episode trace and return its file digest.

    The trace is the evidence referenced by the canonical ``RunRecord``. Keeping
    this write beside ``result.json`` persistence gives resume one lifecycle to
    validate instead of a second robotics-only cache.
    """

    from alphaapollo.reasoning.robotics import EpisodeResult

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    if not isinstance(evaluator_identity, str) or not evaluator_identity:
        raise ValueError("evaluator_identity must be a non-empty string")
    _write_json(
        path,
        build_episode_evidence_payload(
            result,
            evaluator_identity=evaluator_identity,
        ),
    )
    return _file_sha256(path)


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise OSError(f"could not read persisted evidence {path}: {exc}") from exc


def _record_schema_compatible(data: Mapping[str, Any]) -> bool:
    version = data.get("result_schema_version")
    if type(version) is not int:
        return False
    if version == RESULT_SCHEMA_VERSION:
        return True
    # v5-v7 changed only robotics evidence; v1-v3 lack ordinary measurements.
    return (
        version in {4, 5, 6}
        and data.get("evaluation") is None
        and data.get("condition") != "robotics_evaluation"
        and data.get("evaluator_identity") is None
    )


def _load_record(
    path: Path,
    cell: Cell,
    expected_digest: str,
    fingerprint: str,
    traj_path: Path,
    expected_plan_mode: str | None = None,
) -> RunRecord | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None
    if data.get("evaluation") is not None or data.get("condition") == "robotics_evaluation":
        return None  # Robotics must go through the Episode evidence reader.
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
    if not _record_schema_compatible(data):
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
        return _run_record_from_data(data, resumed=True)
    except (KeyError, TypeError, ValueError):
        return None


def _run_record_from_data(data: Mapping[str, Any], *, resumed: bool) -> RunRecord:
    return RunRecord(
        problem_id=data["problem_id"],
        problem_index=data["problem_index"],
        condition=data["condition"],
        seed=data["seed"],
        final_answer=data["final_answer"],
        correct=data["correct"],
        verdict=data["verdict"],
        certified=data.get("certified", False),
        rounds=data["rounds"],
        unreadable_verifier_outputs=data["unreadable_verifier_outputs"],
        repeated_steps=data["repeated_steps"],
        termination_reason=data["termination_reason"],
        output_truncated=data["output_truncated"],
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
        resumed=resumed,
        plan_mode=data.get("plan_mode"),
        n_branches=data.get("n_branches"),
        vote=data.get("vote"),
        retries_exhausted=(
            tuple(data["retries_exhausted"]) if data.get("retries_exhausted") else None
        ),
        metrics_evidence_status=data.get("metrics_evidence_status", METRICS_EVIDENCE_COMPLETE),
        metrics_evidence_gaps=tuple(data.get("metrics_evidence_gaps", ())),
        evaluation=_evaluation_evidence_from_json(data.get("evaluation")),
    )


def _evaluation_evidence_from_json(value: object) -> EvaluationEvidence | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("evaluation evidence must be a mapping")
    return EvaluationEvidence.from_json(value)


def _robot_episode_record_fields(projection: EpisodeProjection) -> dict[str, Any]:
    """Project Episode-owned score fields for both persistence and verified readback."""
    return {
        "problem_id": projection.episode_id,
        "condition": "robotics_evaluation",
        "seed": projection.reset_seed,
        "final_answer": None,
        "correct": projection.correct,
        "verdict": projection.verdict,
        "certified": False,
        "rounds": projection.driver_calls,
        "unreadable_verifier_outputs": 0,
        "repeated_steps": projection.repeated_driver_calls,
        "termination_reason": projection.terminal_reason,
        "output_truncated": False,
        "solver_tool_calls": projection.action_calls,
        "verifier_tool_calls": 0,
        "solver_tool_failures": projection.action_failures,
        "verifier_tool_failures": 0,
        "solver_python_tool_failures": 0,
        "verifier_python_tool_failures": 0,
        "solver_python_tool_repairs": 0,
        "verifier_python_tool_repairs": 0,
        "prompt_tokens": projection.prompt_tokens,
        "completion_tokens": projection.completion_tokens,
        "metrics_evidence_status": METRICS_EVIDENCE_UNAVAILABLE,
        "metrics_evidence_gaps": (),
    }


def _robot_episode_projection_matches(
    record: RunRecord, stored: Mapping[str, Any], projection: EpisodeProjection
) -> bool:
    """Compare the score row with the projection already validated by the reader."""
    evaluation = record.evaluation
    if evaluation is None:
        return False
    if any(
        not _projection_value_matches(getattr(record, key), expected)
        for key, expected in _robot_episode_record_fields(projection).items()
    ):
        return False
    expected_evaluation = projection.evaluation_evidence(
        suite_task_count=evaluation.suite_task_count,
        rollouts_per_task=evaluation.rollouts_per_task,
        formal_suites=evaluation.formal_suites,
        evidence_digest=evaluation.evidence_digest,
    )
    return expected_evaluation == evaluation and _projection_value_matches(
        stored.get("error"),
        projection.error,
    )


def _projection_value_matches(actual: object, expected: object) -> bool:
    return type(actual) is type(expected) and actual == expected


def write_run_record(
    path: Path,
    record: RunRecord,
    *,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    error: str | None = None,
) -> None:
    """Persist any RunRecord through the canonical result schema."""

    payload = _record_payload(record, identity_digest=identity_digest, fingerprint=fingerprint)
    if evaluator_identity is not None:
        if not isinstance(evaluator_identity, str) or not evaluator_identity:
            raise ValueError("evaluator_identity must be a non-empty string")
        payload["evaluator_identity"] = evaluator_identity
    if error is not None:
        payload["error"] = error
    _write_json(path, payload)


@dataclass(frozen=True)
class EpisodeReadback:
    """Verified record and optional Robotics evidence, or a structured rejection."""

    record: RunRecord | None = None
    projection: EpisodeProjection | None = None
    accounting: dict[str, Any] | None = None
    evidence: dict[str, Any] | None = None
    rejection: EpisodeEvidenceRejection | None = None


@dataclass(frozen=True, slots=True)
class _EpisodeRecordContext:
    """Complete plan-derived expectations that an Episode cannot establish itself."""

    problem_index: int
    suite_task_count: int
    rollouts_per_task: int
    formal_suites: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, minimum in (
            ("problem_index", 0),
            ("suite_task_count", 1),
            ("rollouts_per_task", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an int >= {minimum}")
        if type(self.formal_suites) is not tuple:
            raise TypeError("formal_suites must be a tuple")
        if any(not isinstance(suite, str) or not suite.strip() for suite in self.formal_suites):
            raise ValueError("formal_suites must contain non-empty strings")
        if len(set(self.formal_suites)) != len(self.formal_suites):
            raise ValueError("formal_suites must be unique")

    def matches(self, record: RunRecord) -> bool:
        evaluation = record.evaluation
        return evaluation is not None and all(
            _projection_value_matches(actual, expected)
            for actual, expected in (
                (record.problem_index, self.problem_index),
                (evaluation.suite_task_count, self.suite_task_count),
                (evaluation.rollouts_per_task, self.rollouts_per_task),
                (evaluation.formal_suites, self.formal_suites),
            )
        )


def load_run_record(
    path: Path,
    *,
    problem_id: str,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    expected_trajectory_location: str | Path | None = None,
    expected_problem_index: int | None = None,
    expected_suite_task_count: int | None = None,
    expected_rollouts_per_task: int | None = None,
    expected_formal_suites: tuple[str, ...] | None = None,
    allow_relocated_evidence: bool = False,
) -> RunRecord | None:
    """Return a verified record, or a cache miss for rejected persisted data."""
    episode_context = None
    if (
        expected_problem_index is not None
        and expected_suite_task_count is not None
        and expected_rollouts_per_task is not None
        and expected_formal_suites is not None
    ):
        try:
            episode_context = _EpisodeRecordContext(
                problem_index=expected_problem_index,
                suite_task_count=expected_suite_task_count,
                rollouts_per_task=expected_rollouts_per_task,
                formal_suites=expected_formal_suites,
            )
        except (TypeError, ValueError):
            return None
    elif any(
        value is not None
        for value in (
            expected_problem_index,
            expected_suite_task_count,
            expected_rollouts_per_task,
            expected_formal_suites,
        )
    ):
        return None
    return _read_run_record(
        path,
        problem_id=problem_id,
        identity_digest=identity_digest,
        fingerprint=fingerprint,
        evaluator_identity=evaluator_identity,
        expected_trajectory_location=expected_trajectory_location,
        episode_context=episode_context,
        allow_relocated_evidence=allow_relocated_evidence,
    ).record


def _read_run_record(
    path: Path,
    *,
    problem_id: str,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    expected_trajectory_location: str | Path | None = None,
    episode_context: _EpisodeRecordContext | None = None,
    allow_relocated_evidence: bool = False,
) -> EpisodeReadback:
    """Read each file once; hash and validate the exact same evidence bytes.

    Cache callers discard rejection details. Reports retain them and may explicitly
    relocate evidence, without following an absolute path from the stored record.
    Optional execution accounting is computed only by the Episode report adapter.
    """

    def reject(code: str, location: str) -> EpisodeReadback:
        return EpisodeReadback(rejection=EpisodeEvidenceRejection(code, location))

    try:
        data = json.loads(path.read_bytes())
    except FileNotFoundError:
        return reject("missing_record", "result.json")
    except OSError:
        return reject("unreadable_record", "result.json")
    except (ValueError, UnicodeError):
        return reject("invalid_json", "result.json")
    if not isinstance(data, Mapping):
        return reject("invalid_record", "result.json")
    if (
        not _record_schema_compatible(data)
        or data.get("problem_id") != problem_id
        or data.get("config_digest") != identity_digest
        or data.get("problem_fingerprint") != fingerprint
        or (evaluator_identity is not None and data.get("evaluator_identity") != evaluator_identity)
    ):
        return reject("record_identity_mismatch", "result.json")
    try:
        record = _run_record_from_data(data, resumed=True)
    except (KeyError, TypeError, ValueError):
        return reject("invalid_record", "result.json")
    if record.evaluation is None:
        if episode_context is not None:
            return reject("invalid_record", "result.json.evaluation")
        return EpisodeReadback(record=record)
    if episode_context is None or not episode_context.matches(record):
        return reject("record_projection_mismatch", "result.json.evaluation")
    seconds = record.wall_seconds
    if (
        type(seconds) not in {int, float}
        or seconds < 0
        or (isinstance(seconds, float) and not math.isfinite(seconds))
    ):
        return reject("invalid_duration", "result.json.wall_seconds")
    try:
        evidence_path = Path(record.trajectory_location)
        if expected_trajectory_location is not None:
            expected_path = Path(expected_trajectory_location).resolve()
            if not allow_relocated_evidence and evidence_path.resolve() != expected_path:
                return reject("evidence_location_mismatch", "result.json.trajectory_location")
            evidence_path = expected_path
    except (OSError, RuntimeError, TypeError, ValueError):
        return reject("invalid_location", "result.json.trajectory_location")
    try:
        content = evidence_path.read_bytes()
    except FileNotFoundError:
        return reject("missing_evidence", "episode.json")
    except OSError:
        return reject("unreadable_evidence", "episode.json")
    try:
        evidence = json.loads(content)
    except (ValueError, UnicodeError):
        return reject("invalid_json", "episode.json")
    stored_evaluator = data.get("evaluator_identity")
    if stored_evaluator is not None and (
        not isinstance(stored_evaluator, str) or not stored_evaluator.strip()
    ):
        return reject("record_identity_mismatch", "result.json.evaluator_identity")
    projection = validate_episode_evidence(
        evidence, expected_fingerprint=fingerprint, evaluator_identity=stored_evaluator
    )
    if isinstance(projection, EpisodeEvidenceRejection):
        return EpisodeReadback(rejection=projection)
    if hashlib.sha256(content).hexdigest() != record.evaluation.evidence_digest:
        return reject("digest_mismatch", "result.json.evaluation.evidence_digest")
    if projection.episode_id != problem_id or not _robot_episode_projection_matches(
        record, data, projection
    ):
        return reject("record_projection_mismatch", "result.json")
    return EpisodeReadback(record=record, evidence=evidence, projection=projection)


def read_episode(
    root: Path, entry: dict, *, manifest_digest: str, evaluator_identity: str
) -> EpisodeReadback:
    """Paths come from the persisted plan, relative to its current root.

    Absolute locations inside legacy RunRecords are never followed. The original
    evidence bytes must still match the record's digest after relocation.
    """

    def reject(code: str, path: str) -> EpisodeReadback:
        return EpisodeReadback(rejection=EpisodeEvidenceRejection(code, path))

    root = root.resolve()
    locations = {}
    for name in ("result", "evidence"):
        try:
            relative = Path(entry[name])
            location = (root / relative).resolve()
        except (OSError, RuntimeError, TypeError, ValueError):
            return reject("unsafe_location", name)
        if relative.is_absolute() or not location.is_relative_to(root):
            return reject("unsafe_location", name)
        locations[name] = location
    try:
        episode_context = _EpisodeRecordContext(
            problem_index=entry["index"],
            suite_task_count=entry["suite_task_count"],
            rollouts_per_task=entry["rollouts_per_task"],
            formal_suites=tuple(entry["formal_suites"]),
        )
    except (TypeError, ValueError):
        return reject("record_projection_mismatch", "result.json.evaluation")
    result = _read_run_record(
        locations["result"],
        problem_id=entry["episode"]["episode_id"],
        identity_digest=manifest_digest,
        fingerprint=entry["fingerprint"],
        evaluator_identity=evaluator_identity,
        expected_trajectory_location=locations["evidence"],
        episode_context=episode_context,
        allow_relocated_evidence=True,
    )
    if result.rejection is not None:
        return result
    from alphaapollo.reasoning.robotics.accounting import project_robotics_accounting

    return replace(
        result,
        record=replace(result.record, trajectory_location=entry["evidence"]),
        accounting=project_robotics_accounting(result.evidence),
    )


def _robotics_plan_settings(manifest: Mapping[str, Any]) -> dict[str, Any]:
    profile = manifest["profile"]["resolved"]
    memory = manifest["method"].get("memory")
    return {
        "seed_base": profile["simulator_seed"],
        "rollouts_per_task": profile["rollouts_per_task"],
        "decoding": {key: profile[key] for key in ("prediction_horizon", "replan_steps")},
        "memory_policy": "off" if memory is None else "legacy_diagnostic",
        "memory": None
        if memory is None
        else {
            key: memory.get(key, False if key == "cross_run" else None)
            for key in ("mode", "cross_run", "profile", "top_k", "outcome_projection")
        },
    }


def write_robotics_episode_plan(
    root: Path, entries: list[dict[str, Any]], manifest: RoboticsRunManifest
) -> None:
    """Publish the complete plan before execution, using resolved manifest settings."""
    _write_json(
        root / "episode_plan.json",
        {
            "schema_version": 1,
            "run_manifest_digest": manifest.digest,
            "entries": entries,
            **_robotics_plan_settings(manifest.to_json()),
        },
    )


def _robotics_plan_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def robotics_episode_schedule(entries: list[dict]) -> tuple:
    return tuple(
        tuple(
            entry["episode"][key]
            for key in (
                "episode_id",
                "suite",
                "task_uid",
                "task_index",
                "rollout_index",
                "initial_state_index",
            )
        )
        for entry in entries
    )


def read_robotics_episode_plan(root: Path) -> tuple[dict, dict]:
    """Verify the complete planned schedule against its existing RunManifest."""
    manifest = json.loads((root / "run_manifest.json").read_bytes())
    plan = json.loads((root / "episode_plan.json").read_bytes())
    if not isinstance(plan, dict) or plan.get("schema_version") != 1:
        raise ValueError("unsupported Episode plan")
    if plan.get("run_manifest_digest") != _robotics_plan_digest(manifest):
        raise ValueError("Episode plan RunManifest digest mismatch")
    entries = plan.get("entries")
    if not isinstance(entries, list) or len(entries) != manifest["schedule"]["episode_count"]:
        raise ValueError("Episode plan count differs from RunManifest")
    if robot_episode_plan_digest([entry["episode"] for entry in entries]) != manifest[
        "schedule"
    ].get("episode_specs_sha256"):
        raise ValueError("Episode plan inputs differ from RunManifest")
    schedule = robotics_episode_schedule(entries)
    if (
        len({row[0] for row in schedule}) != len(schedule)
        or _robotics_plan_digest(schedule) != manifest["schedule"]["schedule_sha256"]
    ):
        raise ValueError("Episode plan schedule differs from RunManifest")
    if any(plan[key] != value for key, value in _robotics_plan_settings(manifest).items()):
        raise ValueError("Episode plan report configuration differs from RunManifest")
    profile = manifest["profile"]["resolved"]
    suites = {suite["name"]: suite for suite in profile["suites"]}
    formal_execution = (
        manifest["requested_scope"] == "formal"
        and manifest["deployment"].get("observed", {}).get("checkpoint_identity_verified") is True
    )
    formal_suites = (
        [suite["name"] for suite in profile["suites"] if suite["formal_score"]]
        if formal_execution
        else []
    )
    for index, entry in enumerate(entries):
        episode = entry["episode"]
        if (
            entry["index"] != index
            or entry["fingerprint"] != robot_episode_fingerprint(episode)
            or episode["run_manifest_digest"] != plan["run_manifest_digest"]
            or episode["driver_identity"] != manifest["method_identity"]
        ):
            raise ValueError("Episode plan identity/fingerprint mismatch")
        if (
            entry["suite_task_count"] != suites[episode["suite"]]["task_count"]
            or entry["rollouts_per_task"] != profile["rollouts_per_task"]
        ):
            raise ValueError("Episode plan denominator differs from RunManifest")
        if entry["formal_suites"] != formal_suites or episode["formal_scope"] != (
            formal_execution and suites[episode["suite"]]["formal_score"]
        ):
            raise ValueError("Episode plan formal scope differs from RunManifest")
        cache_key = _robotics_plan_digest(
            {
                "run_manifest_digest": plan["run_manifest_digest"],
                "episode_fingerprint": entry["fingerprint"],
            }
        )
        if (
            entry["result"] != f"episodes/{cache_key}/result.json"
            or entry["evidence"] != f"episodes/{cache_key}/episode.json"
        ):
            raise ValueError("Episode plan record location mismatch")
    return manifest, plan


def robotics_artifact_coverage(evidence: dict, artifact_root: Path | None) -> dict:
    """Verify referenced artifact bytes without opening a writable ArtifactStore."""
    references = {}

    def visit(value):
        if isinstance(value, dict):
            identity, digest = value.get("id"), value.get("hash")
            if isinstance(identity, str) and isinstance(digest, str) and len(digest) == 64:
                references[identity] = digest
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(evidence)
    rows = []
    for identity, digest in sorted(references.items()):
        status = "unavailable"
        if identity != digest or any(c not in "0123456789abcdef" for c in digest):
            status = "invalid_reference"
        elif artifact_root is not None:
            location = artifact_root / digest[:2] / digest
            try:
                if not location.resolve().is_relative_to(artifact_root.resolve()):
                    status = "invalid_location"
                else:
                    status = "available" if _file_sha256(location) == digest else "digest_mismatch"
            except OSError:
                status = "missing"
        rows.append({"id": identity, "status": status})
    return {
        "status": "not_applicable"
        if not rows
        else "complete"
        if all(r["status"] == "available" for r in rows)
        else "partial",
        "references": rows,
    }
