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

"""Immutable Workflow plans plus execution, scoring, and resume records."""

from __future__ import annotations

import hashlib
import json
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
    "EvaluationEvidence",
    "ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION",
    "ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION",
    "RoboticsRunManifest",
    "StepResult",
    "RESULT_SCHEMA_VERSION",
    "RunRecord",
    "ScoredTask",
    "Workflow",
    "WorkflowInput",
    "WorkflowResult",
    "load_run_record",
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
# ledger. A v4 row cannot prove Profile/method identity or formal completeness,
# so it must not be resumed into a robotics-aware report.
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
ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION = 5
ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION = 1
_PLAN_MODE_FIELDS = ("plan_mode", "n_branches", "vote", "retries_exhausted")


_MANIFEST_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "api_key_env",
        "artifact_root",
        "base_url",
        "checkpoint",
        "checkpoint_locator",
        "credential",
        "credentials",
        "cwd",
        "directory",
        "endpoint",
        "host",
        "hostname",
        "location",
        "output_directory",
        "password",
        "path",
        "port",
        "secret",
        "token",
        "uri",
        "url",
        "workdir",
        "working_directory",
    }
)
_MANIFEST_FORBIDDEN_KEY_SUFFIXES = (
    "_credential",
    "_credentials",
    "_directory",
    "_endpoint",
    "_host",
    "_location",
    "_locator",
    "_password",
    "_path",
    "_port",
    "_secret",
    "_token",
    "_uri",
    "_url",
)


def _plain_manifest_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_manifest_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain_manifest_json(item) for item in value]
    return value


def _reject_manifest_locations_and_secrets(value: object, *, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized_key = key.strip().lower().replace("-", "_")
            if normalized_key in _MANIFEST_FORBIDDEN_KEYS or normalized_key.endswith(
                _MANIFEST_FORBIDDEN_KEY_SUFFIXES
            ):
                raise ValueError(
                    f"RunManifest must not persist location or credential field {path}.{key}"
                )
            _reject_manifest_locations_and_secrets(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_manifest_locations_and_secrets(item, path=f"{path}[{index}]")
    elif isinstance(value, str) and (
        value.startswith(("/", "~/", "file://"))
        or "://" in value
        or (len(value) >= 3 and value[1] == ":" and value[2] in {"/", "\\"})
    ):
        raise ValueError(f"RunManifest must not persist location value {path}")


@dataclass(frozen=True, slots=True)
class RoboticsRunManifest:
    """Resolved, location-free identity written before the first robot reset."""

    requested_scope: str
    profile: Mapping[str, Any]
    dataset: Mapping[str, Any]
    evaluator: Mapping[str, Any]
    schedule: Mapping[str, Any]
    adapter: Mapping[str, Any]
    deployment: Mapping[str, Any]
    backend: Mapping[str, Any]
    method: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.requested_scope not in {"diagnostic", "formal"}:
            raise ValueError("RunManifest requested_scope must be 'diagnostic' or 'formal'")
        for name in (
            "profile",
            "dataset",
            "evaluator",
            "schedule",
            "adapter",
            "deployment",
            "backend",
            "method",
        ):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"RunManifest {name} must be a mapping")
            frozen = _freeze_json_mapping(value, where=f"RunManifest.{name}")
            _reject_manifest_locations_and_secrets(frozen, path=f"$.{name}")
            object.__setattr__(self, name, frozen)

    @property
    def method_identity(self) -> str:
        encoded = json.dumps(
            {
                "profile": _plain_manifest_json(self.profile),
                "dataset": _plain_manifest_json(self.dataset),
                "adapter": _plain_manifest_json(self.adapter),
                "deployment": _plain_manifest_json(self.deployment),
                "backend": _plain_manifest_json(self.backend),
                "method": _plain_manifest_json(self.method),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def to_json(self) -> dict[str, Any]:
        return {
            "run_manifest_schema_version": ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION,
            "requested_scope": self.requested_scope,
            "profile": _plain_manifest_json(self.profile),
            "dataset": _plain_manifest_json(self.dataset),
            "evaluator": _plain_manifest_json(self.evaluator),
            "schedule": _plain_manifest_json(self.schedule),
            "adapter": _plain_manifest_json(self.adapter),
            "deployment": _plain_manifest_json(self.deployment),
            "backend": _plain_manifest_json(self.backend),
            "method": _plain_manifest_json(self.method),
            "method_identity": self.method_identity,
        }

    @property
    def digest(self) -> str:
        encoded = json.dumps(
            self.to_json(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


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
class EvaluationEvidence:
    """Benchmark identity and completeness evidence attached to an Episode row."""

    profile_id: str
    profile_digest: str
    suite: str
    task_uid: str
    task_index: int
    rollout_index: int
    initial_state_index: int
    driver_identity: str
    requested_scope: str
    run_manifest_digest: str
    validity: str
    invalid_reason: str | None
    formal_scope: bool
    suite_task_count: int
    rollouts_per_task: int
    formal_suites: tuple[str, ...]
    evidence_digest: str

    def __post_init__(self) -> None:
        for name in (
            "profile_id",
            "profile_digest",
            "suite",
            "task_uid",
            "driver_identity",
            "run_manifest_digest",
            "validity",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"evaluation.{name} must be a non-empty string")
        if self.requested_scope not in {"diagnostic", "formal"}:
            raise ValueError("evaluation.requested_scope must be 'diagnostic' or 'formal'")
        if len(self.run_manifest_digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.run_manifest_digest
        ):
            raise ValueError("evaluation.run_manifest_digest must be a lowercase SHA-256 digest")
        if self.formal_scope and self.requested_scope != "formal":
            raise ValueError("evaluation.formal_scope requires requested_scope='formal'")
        if self.validity not in {
            "VALID",
            "EVIDENCE_INVALID",
            "PROTOCOL_INVALID",
            "SYSTEM_INVALID",
        }:
            raise ValueError(f"unsupported evaluation validity {self.validity!r}")
        if self.validity == "VALID" and self.invalid_reason is not None:
            raise ValueError("valid evaluation evidence cannot declare invalid_reason")
        if self.validity != "VALID" and (
            not isinstance(self.invalid_reason, str) or not self.invalid_reason.strip()
        ):
            raise ValueError("invalid evaluation evidence requires invalid_reason")
        for name in ("task_index", "rollout_index", "initial_state_index"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"evaluation.{name} must be a non-negative int")
        for name in ("suite_task_count", "rollouts_per_task"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"evaluation.{name} must be a positive int")
        if not isinstance(self.formal_scope, bool):
            raise TypeError("evaluation.formal_scope must be a bool")
        suites = tuple(self.formal_suites)
        if any(not isinstance(item, str) or not item for item in suites):
            raise ValueError("evaluation.formal_suites must contain non-empty strings")
        if len(set(suites)) != len(suites):
            raise ValueError("evaluation.formal_suites must be unique")
        if self.requested_scope == "diagnostic" and suites:
            raise ValueError("diagnostic evaluation evidence cannot declare formal Suites")
        if self.requested_scope == "formal" and not suites:
            raise ValueError("formal evaluation evidence requires the formal Suite set")
        if (
            not isinstance(self.evidence_digest, str)
            or len(self.evidence_digest) != 64
            or any(character not in "0123456789abcdef" for character in self.evidence_digest)
        ):
            raise ValueError("evaluation.evidence_digest must be a lowercase SHA-256 digest")
        object.__setattr__(self, "formal_suites", suites)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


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

    from alphaapollo.common.execution.robotics import EpisodeResult

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    if not isinstance(evaluator_identity, str) or not evaluator_identity:
        raise ValueError("evaluator_identity must be a non-empty string")
    _write_json(
        path,
        _robot_episode_evidence_payload(
            result,
            evaluator_identity=evaluator_identity,
        ),
    )
    return _file_sha256(path)


def _robot_episode_evidence_payload(
    result: object,
    *,
    evaluator_identity: str,
) -> dict[str, Any]:
    from alphaapollo.common.execution.robotics import EpisodeResult

    assert isinstance(result, EpisodeResult)
    spec = result.spec
    return {
        "episode_evidence_schema_version": ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
        "evaluator_identity": evaluator_identity,
        "episode": spec.to_dict(),
        "reset": None if result.reset is None else result.reset.to_dict(),
        "result": {
            "validity": result.validity.value,
            "outcome": None if result.outcome is None else result.outcome.value,
            "correct": result.correct,
            "failure_stage": (None if result.failure_stage is None else result.failure_stage.value),
            "terminal_reason": result.terminal_reason,
            "policy_steps": result.policy_steps,
            "error": result.error,
        },
        "actions": [
            {
                "phase": evidence.phase.value,
                "phase_index": evidence.phase_index,
                "action": evidence.action.to_dict(),
                "steps_before": evidence.steps_before,
                "transition": evidence.transition.to_dict(),
            }
            for evidence in result.actions
        ],
        "action_attempts": [
            {
                "phase": attempt.phase.value,
                "phase_index": attempt.phase_index,
                "action": attempt.action.to_dict(),
                "steps_before": attempt.steps_before,
                "steps_after": attempt.steps_after,
                "consumed": attempt.consumed,
                "transition": (
                    None if attempt.transition is None else attempt.transition.to_dict()
                ),
                "error": attempt.error,
            }
            for attempt in result.action_attempts
        ],
        "driver_attempts": [
            {
                "request": _driver_request_evidence(attempt.request),
                "decision": (
                    None
                    if attempt.decision is None
                    else {
                        "actions": [action.to_dict() for action in attempt.decision.actions],
                        "stop_reason": (
                            None
                            if attempt.decision.stop_reason is None
                            else attempt.decision.stop_reason.value
                        ),
                        "usage": dict(attempt.decision.usage),
                        "evidence": _plain_manifest_json(attempt.decision.evidence),
                    }
                ),
                "executed_actions": attempt.executed_actions,
                "discarded_actions": _driver_discarded_actions(attempt),
                "error": attempt.error,
            }
            for attempt in result.driver_attempts
        ],
    }


def _driver_discarded_actions(attempt: object) -> int | None:
    """Project pending-chunk versus controller-interactive Driver semantics."""

    decision = getattr(attempt, "decision", None)
    if decision is None:
        return None
    evidence = decision.evidence
    if evidence.get("execution_mode") == "interactive":
        return 0
    return len(decision.actions) - attempt.executed_actions


def _driver_request_evidence(request: object) -> dict[str, Any]:
    """Persist exactly the public projection supplied to an evaluation Driver."""

    from alphaapollo.common.execution.robotics import DriverRequest

    assert isinstance(request, DriverRequest)
    return {
        "episode_id": request.episode_id,
        "instruction": request.instruction,
        "suite": request.suite,
        "task_index": request.task_index,
        "rollout_index": request.rollout_index,
        "initial_state_index": request.initial_state_index,
        "observation": _public_observation_evidence(request.observation),
        "prediction_horizon": request.prediction_horizon,
        "remaining_policy_steps": request.remaining_policy_steps,
        "call_index": request.call_index,
    }


def _public_observation_evidence(observation: object) -> dict[str, Any]:
    """Serialize the closed public observation shape used by Driver evidence."""

    from alphaapollo.common.execution.robotics import PublicRobotObservation

    assert isinstance(observation, PublicRobotObservation)
    proprioception = observation.proprioception
    proprioception_payload = None
    if proprioception is not None:
        proprioception_payload = {
            name: list(value)
            for name in (
                "joint_positions_rad",
                "gripper_joint_positions_m",
                "end_effector_position_m",
                "end_effector_quaternion_xyzw",
            )
            if (value := getattr(proprioception, name)) is not None
        }
        proprioception_payload["end_effector_frame"] = proprioception.end_effector_frame
    return {
        "rgb_views": [
            {
                "name": view.name,
                "role": view.role.value,
                "orientation": (None if view.orientation is None else view.orientation.value),
                "image_handle": {
                    "artifact_id": view.artifact_ref.id,
                    "media_type": view.artifact_ref.type,
                },
            }
            for view in observation.rgb_views
        ],
        "proprioception": proprioception_payload,
    }


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise OSError(f"could not read persisted evidence {path}: {exc}") from exc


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
    return EvaluationEvidence(
        profile_id=value["profile_id"],
        profile_digest=value["profile_digest"],
        suite=value["suite"],
        task_uid=value["task_uid"],
        task_index=value["task_index"],
        rollout_index=value["rollout_index"],
        initial_state_index=value["initial_state_index"],
        driver_identity=value["driver_identity"],
        requested_scope=value["requested_scope"],
        run_manifest_digest=value["run_manifest_digest"],
        validity=value["validity"],
        invalid_reason=value.get("invalid_reason"),
        formal_scope=value["formal_scope"],
        suite_task_count=value["suite_task_count"],
        rollouts_per_task=value["rollouts_per_task"],
        formal_suites=tuple(value["formal_suites"]),
        evidence_digest=value["evidence_digest"],
    )


def _robot_episode_projection_matches(
    record: RunRecord,
    stored: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    expected_fingerprint: str,
) -> bool:
    """Verify that a robotics score row is exactly projected from its trace."""

    evaluation = record.evaluation
    episode = evidence.get("episode")
    reset = evidence.get("reset")
    result = evidence.get("result")
    actions = evidence.get("actions")
    action_attempts = evidence.get("action_attempts")
    driver_attempts = evidence.get("driver_attempts")
    if (
        evaluation is None
        or not isinstance(episode, Mapping)
        or not isinstance(result, Mapping)
        or not isinstance(actions, list)
        or not isinstance(action_attempts, list)
        or not isinstance(driver_attempts, list)
        or _canonical_robot_episode_fingerprint(episode) != expected_fingerprint
    ):
        return False

    episode_strings = (
        "episode_id",
        "profile_id",
        "profile_digest",
        "suite",
        "task_uid",
        "requested_scope",
        "run_manifest_digest",
        "driver_identity",
    )
    episode_indexes = (
        "task_index",
        "rollout_index",
        "initial_state_index",
        "reset_seed",
    )
    if any(not _is_non_empty_string(episode.get(key)) for key in episode_strings):
        return False
    if any(not _is_non_negative_int(episode.get(key)) for key in episode_indexes):
        return False
    if type(episode.get("formal_scope")) is not bool:
        return False

    required_result_fields = {
        "validity",
        "outcome",
        "correct",
        "terminal_reason",
        "policy_steps",
        "error",
    }
    if not required_result_fields.issubset(result):
        return False
    validity = result["validity"]
    outcome = result["outcome"]
    terminal_reason = result["terminal_reason"]
    error = result["error"]
    if not isinstance(validity, str) or validity not in {
        "VALID",
        "EVIDENCE_INVALID",
        "PROTOCOL_INVALID",
        "SYSTEM_INVALID",
    }:
        return False
    if not _is_non_empty_string(terminal_reason):
        return False
    if error is not None and not _is_non_empty_string(error):
        return False
    if validity == "VALID":
        if (
            not isinstance(outcome, str)
            or outcome not in {"SUCCESS", "FAILURE"}
            or error is not None
        ):
            return False
        correct = outcome == "SUCCESS"
        invalid_reason = None
    else:
        if outcome is not None or result["correct"] is not None:
            return False
        correct = None
        invalid_reason = error or terminal_reason
    if not _projection_value_matches(result["correct"], correct):
        return False

    action_metrics = _robot_action_attempt_metrics(action_attempts)
    if action_metrics is None:
        return False
    policy_steps, action_calls, action_failures = action_metrics
    if not _projection_value_matches(result["policy_steps"], policy_steps):
        return False

    driver_metrics = _robot_driver_attempt_metrics(
        driver_attempts,
        episode,
        action_attempts,
    )
    if driver_metrics is None:
        return False
    if not _robot_driver_observations_match(
        driver_attempts,
        episode=episode,
        reset=reset,
        actions=actions,
    ):
        return False
    if not _robot_driver_stop_semantics_match(
        driver_attempts,
        result,
        episode=episode,
        actions=actions,
    ):
        return False
    rounds, prompt_tokens, completion_tokens = driver_metrics

    verdict = outcome.lower() if outcome is not None else "invalid"
    expected_record = {
        "problem_id": episode["episode_id"],
        "condition": "robotics_evaluation",
        "seed": episode["reset_seed"],
        "final_answer": None,
        "correct": correct,
        "verdict": verdict,
        "certified": False,
        "rounds": rounds,
        "unreadable_verifier_outputs": 0,
        "repeated_steps": max(0, rounds - 1),
        "termination_reason": terminal_reason,
        "output_truncated": False,
        "solver_tool_calls": action_calls,
        "verifier_tool_calls": 0,
        "solver_tool_failures": action_failures,
        "verifier_tool_failures": 0,
        "solver_python_tool_failures": 0,
        "verifier_python_tool_failures": 0,
        "solver_python_tool_repairs": 0,
        "verifier_python_tool_repairs": 0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "metrics_evidence_status": METRICS_EVIDENCE_UNAVAILABLE,
        "metrics_evidence_gaps": (),
    }
    if any(
        not _projection_value_matches(getattr(record, key), expected)
        for key, expected in expected_record.items()
    ):
        return False

    expected_evaluation = {
        "profile_id": episode["profile_id"],
        "profile_digest": episode["profile_digest"],
        "suite": episode["suite"],
        "task_uid": episode["task_uid"],
        "task_index": episode["task_index"],
        "rollout_index": episode["rollout_index"],
        "initial_state_index": episode["initial_state_index"],
        "driver_identity": episode["driver_identity"],
        "requested_scope": episode["requested_scope"],
        "run_manifest_digest": episode["run_manifest_digest"],
        "validity": validity,
        "invalid_reason": invalid_reason,
        "formal_scope": episode["formal_scope"],
    }
    if any(
        not _projection_value_matches(getattr(evaluation, key), expected)
        for key, expected in expected_evaluation.items()
    ):
        return False
    return _projection_value_matches(stored.get("error"), error)


def _robot_action_attempt_metrics(attempts: list[object]) -> tuple[int, int, int] | None:
    policy_steps = 0
    failures = 0
    for attempt in attempts:
        if not isinstance(attempt, Mapping):
            return None
        phase = attempt.get("phase")
        consumed = attempt.get("consumed")
        error = attempt.get("error")
        if (
            not isinstance(phase, str)
            or phase not in {"settling", "policy"}
            or type(consumed) is not bool
            or (error is not None and not _is_non_empty_string(error))
        ):
            return None
        policy_steps += phase == "policy" and consumed
        failures += error is not None
    return policy_steps, len(attempts), failures


def _robot_driver_attempt_metrics(
    attempts: list[object],
    episode: Mapping[str, Any],
    action_attempts: list[object],
) -> tuple[int, int, int] | None:
    task = episode.get("task")
    policy_horizon = episode.get("policy_horizon")
    settling_steps = episode.get("settling_steps")
    if (
        not isinstance(task, Mapping)
        or not _is_positive_int(policy_horizon)
        or not _is_positive_int(settling_steps)
    ):
        return None
    expected_request = {
        "episode_id": episode.get("episode_id"),
        "instruction": task.get("instruction"),
        "suite": episode.get("suite"),
        "task_index": episode.get("task_index"),
        "rollout_index": episode.get("rollout_index"),
        "initial_state_index": episode.get("initial_state_index"),
        "prediction_horizon": episode.get("prediction_horizon"),
    }
    request_fields = {
        *expected_request,
        "observation",
        "remaining_policy_steps",
        "call_index",
    }
    prompt_tokens = 0
    completion_tokens = 0
    policy_steps_before = 0
    interactive_calls = 0
    for call_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return None
        request = attempt.get("request")
        decision = attempt.get("decision")
        error = attempt.get("error")
        executed_actions = attempt.get("executed_actions")
        if (
            not isinstance(request, Mapping)
            or set(request) != request_fields
            or any(
                not _projection_value_matches(request.get(key), expected)
                for key, expected in expected_request.items()
            )
            or not _projection_value_matches(request.get("call_index"), call_index)
            or not _projection_value_matches(
                request.get("remaining_policy_steps"),
                policy_horizon - policy_steps_before,
            )
            or not _is_non_negative_int(executed_actions)
            or executed_actions > policy_horizon - policy_steps_before
            or (error is not None and not _is_non_empty_string(error))
        ):
            return None
        if decision is None:
            if executed_actions != 0 or attempt.get("discarded_actions") is not None:
                return None
            continue
        if not isinstance(decision, Mapping) or set(decision) != {
            "actions",
            "stop_reason",
            "usage",
            "evidence",
        }:
            return None
        actions = decision.get("actions")
        stop_reason = decision.get("stop_reason")
        usage = decision.get("usage")
        decision_evidence = decision.get("evidence")
        if (
            not isinstance(actions, list)
            or stop_reason
            not in {
                None,
                "completed",
                "method_budget_exhausted",
                "unrecoverable",
            }
            or bool(actions) == (stop_reason is not None)
            or not isinstance(usage, Mapping)
            or not isinstance(decision_evidence, Mapping)
        ):
            return None
        interactive = decision_evidence.get("execution_mode") == "interactive"
        if interactive:
            interactive_calls += 1
            action_attempt_start = decision_evidence.get("action_attempt_start")
            action_attempt_end = decision_evidence.get("action_attempt_end")
            if (
                actions
                or stop_reason is None
                or attempt.get("discarded_actions") != 0
                or not _is_non_negative_int(action_attempt_start)
                or not _is_non_negative_int(action_attempt_end)
                or action_attempt_end < action_attempt_start
                or action_attempt_start != settling_steps + policy_steps_before
                or action_attempt_end > len(action_attempts)
                or not _interactive_action_attempts_match(
                    action_attempts[action_attempt_start:action_attempt_end],
                    policy_steps_before=policy_steps_before,
                    executed_actions=executed_actions,
                    driver_error=error,
                )
            ):
                return None
        elif executed_actions > len(actions) or not _projection_value_matches(
            attempt.get("discarded_actions"), len(actions) - executed_actions
        ):
            return None
        for key, value in usage.items():
            if not _is_non_empty_string(key) or not _is_non_negative_int(value):
                return None
        prompt_tokens += usage.get("prompt_tokens", 0)
        completion_tokens += usage.get("completion_tokens", 0)
        policy_steps_before += executed_actions
    if interactive_calls and (interactive_calls != 1 or len(attempts) != 1):
        return None
    return len(attempts), prompt_tokens, completion_tokens


def _interactive_action_attempts_match(
    attempts: list[object],
    *,
    policy_steps_before: int,
    executed_actions: int,
    driver_error: object,
) -> bool:
    """Bind an interactive Driver claim to its authoritative policy ledger slice."""

    if len(attempts) < executed_actions or len(attempts) > executed_actions + 1:
        return False
    if driver_error is None and len(attempts) != executed_actions:
        return False
    consumed = 0
    for offset, attempt in enumerate(attempts):
        if (
            not isinstance(attempt, Mapping)
            or attempt.get("phase") != "policy"
            or not _projection_value_matches(
                attempt.get("phase_index"),
                policy_steps_before + consumed,
            )
        ):
            return False
        if attempt.get("consumed") is True:
            consumed += 1
            continue
        if (
            attempt.get("consumed") is not False
            or offset != len(attempts) - 1
            or driver_error is None
            or not _is_non_empty_string(attempt.get("error"))
        ):
            return False
    return consumed == executed_actions


def _canonical_robot_episode_fingerprint(episode: Mapping[str, Any]) -> str | None:
    """Hash the complete private Episode mapping in its canonical JSON form."""

    try:
        encoded = json.dumps(
            episode,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _robot_driver_observations_match(
    attempts: list[object],
    *,
    episode: Mapping[str, Any],
    reset: object,
    actions: list[object],
) -> bool:
    """Reproject each private pre-call observation and match Driver evidence."""

    if not attempts:
        return True
    settling_steps = episode.get("settling_steps")
    if not _is_positive_int(settling_steps) or not isinstance(reset, Mapping):
        return False
    private_observation = reset.get("observation")
    if not isinstance(private_observation, Mapping):
        return False

    action_index = 0
    for settling_index in range(settling_steps):
        if action_index >= len(actions):
            return False
        private_observation = _robot_action_observation(
            actions[action_index],
            phase="settling",
            phase_index=settling_index,
        )
        if private_observation is None:
            return False
        action_index += 1

    policy_index = 0
    final_attempt_index = len(attempts) - 1
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return False
        request = attempt.get("request")
        executed_actions = attempt.get("executed_actions")
        if not isinstance(request, Mapping) or not _is_non_negative_int(executed_actions):
            return False
        projected = _project_public_observation_evidence(private_observation)
        if projected is None or not _projection_value_matches(
            request.get("observation"), projected
        ):
            return False

        available_actions = 0
        while available_actions < executed_actions and action_index < len(actions):
            candidate = _robot_action_observation(
                actions[action_index],
                phase="policy",
                phase_index=policy_index,
            )
            if candidate is None:
                return False
            private_observation = candidate
            action_index += 1
            policy_index += 1
            available_actions += 1

        is_final_error = attempt_index == final_attempt_index and attempt.get("error") is not None
        if is_final_error:
            if available_actions not in {
                executed_actions,
                max(0, executed_actions - 1),
            }:
                return False
        elif available_actions != executed_actions:
            return False
        if attempt_index < final_attempt_index and attempt.get("error") is not None:
            return False

    return action_index == len(actions)


def _robot_action_observation(
    action: object,
    *,
    phase: str,
    phase_index: int,
) -> Mapping[str, Any] | None:
    if (
        not isinstance(action, Mapping)
        or action.get("phase") != phase
        or not _projection_value_matches(action.get("phase_index"), phase_index)
    ):
        return None
    transition = action.get("transition")
    if not isinstance(transition, Mapping):
        return None
    observation = transition.get("observation")
    return observation if isinstance(observation, Mapping) else None


def _project_public_observation_evidence(
    value: Mapping[str, Any],
) -> dict[str, Any] | None:
    from alphaapollo.common.execution.robotics import (
        RobotObservation,
        to_public_robot_observation,
    )

    if set(value) != {"state", "artifact_refs", "timestamp", "backend_metadata"}:
        return None
    try:
        private = RobotObservation(
            state=value["state"],
            artifact_refs=value["artifact_refs"],
            timestamp=value["timestamp"],
            backend_metadata=value["backend_metadata"],
        )
        public = to_public_robot_observation(private)
    except (KeyError, TypeError, ValueError):
        return None
    return _public_observation_evidence(public)


def _robot_driver_stop_semantics_match(
    attempts: list[object],
    result: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    actions: list[object],
) -> bool:
    terminal_reason = result.get("terminal_reason")
    stop_attempts: list[tuple[int, Mapping[str, Any], str]] = []
    interactive_attempts: list[tuple[int, Mapping[str, Any]]] = []
    for attempt_index, attempt in enumerate(attempts):
        if not isinstance(attempt, Mapping):
            return False
        decision = attempt.get("decision")
        if not isinstance(decision, Mapping):
            continue
        evidence = decision.get("evidence")
        if isinstance(evidence, Mapping) and evidence.get("execution_mode") == "interactive":
            interactive_attempts.append((attempt_index, attempt))
        if decision.get("stop_reason") is None:
            continue
        stop_reason = decision.get("stop_reason")
        if not isinstance(stop_reason, str):
            return False
        stop_attempts.append((attempt_index, attempt, stop_reason))
    if any(index != len(attempts) - 1 for index, _attempt, _reason in stop_attempts):
        return False

    expected_stop_reason = {
        "driver_stop:completed": "completed",
        "driver_stop:method_budget_exhausted": "method_budget_exhausted",
        "driver_stop:unrecoverable": "unrecoverable",
    }.get(terminal_reason)
    if expected_stop_reason is None:
        if interactive_attempts:
            return (
                len(interactive_attempts) == 1
                and interactive_attempts[0][0] == len(attempts) - 1
                and len(stop_attempts) == 1
                and _interactive_terminal_result_is_grounded(
                    result,
                    episode=episode,
                    actions=actions,
                )
                and (
                    result.get("validity") == "VALID"
                    or (
                        _is_non_empty_string(interactive_attempts[0][1].get("error"))
                        and interactive_attempts[0][1].get("error") == result.get("error")
                    )
                )
                and not (
                    isinstance(terminal_reason, str) and terminal_reason.startswith("driver_stop:")
                )
            )
        return not stop_attempts and not (
            isinstance(terminal_reason, str) and terminal_reason.startswith("driver_stop:")
        )
    if len(stop_attempts) != 1:
        return False
    _attempt_index, final_attempt, stop_reason = stop_attempts[0]
    if stop_reason != expected_stop_reason:
        return False
    final_decision = final_attempt.get("decision")
    final_evidence = final_decision.get("evidence") if isinstance(final_decision, Mapping) else None
    interactive = (
        isinstance(final_evidence, Mapping)
        and final_evidence.get("execution_mode") == "interactive"
    )

    if terminal_reason == "driver_stop:completed" or (
        interactive and terminal_reason == "driver_stop:method_budget_exhausted"
    ):
        return (
            final_attempt.get("error") is None
            and result.get("validity") == "VALID"
            and result.get("outcome") == "FAILURE"
            and result.get("failure_stage") == "driver"
            and result.get("error") is None
        )
    expected_validity = (
        "EVIDENCE_INVALID"
        if terminal_reason == "driver_stop:method_budget_exhausted"
        else "SYSTEM_INVALID"
    )
    return (
        _is_non_empty_string(final_attempt.get("error"))
        and final_attempt.get("error") == result.get("error")
        and result.get("validity") == expected_validity
        and result.get("outcome") is None
        and result.get("failure_stage") == "driver"
    )


def _interactive_terminal_result_is_grounded(
    result: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    actions: list[object],
) -> bool:
    """Keep Agent STOP text from becoming the benchmark success oracle."""

    if result.get("validity") != "VALID":
        return True
    outcome = result.get("outcome")
    if outcome == "SUCCESS":
        policy_actions = [
            action
            for action in actions
            if isinstance(action, Mapping) and action.get("phase") == "policy"
        ]
        if not policy_actions:
            return False
        transition = policy_actions[-1].get("transition")
        return isinstance(transition, Mapping) and transition.get("success") is True
    if outcome == "FAILURE" and result.get("terminal_reason") == "policy_horizon_exhausted":
        return _projection_value_matches(
            result.get("policy_steps"),
            episode.get("policy_horizon"),
        )
    return False


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_non_negative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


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


def load_run_record(
    path: Path,
    *,
    problem_id: str,
    identity_digest: str,
    fingerprint: str,
    evaluator_identity: str | None = None,
    expected_problem_index: int | None = None,
    expected_suite_task_count: int | None = None,
    expected_rollouts_per_task: int | None = None,
    expected_formal_suites: tuple[str, ...] | None = None,
) -> RunRecord | None:
    """Load one canonical result when all resume identities and projections match."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        data.get("result_schema_version") != RESULT_SCHEMA_VERSION
        or data.get("problem_id") != problem_id
        or data.get("config_digest") != identity_digest
        or data.get("problem_fingerprint") != fingerprint
        or (evaluator_identity is not None and data.get("evaluator_identity") != evaluator_identity)
    ):
        return None
    try:
        record = _run_record_from_data(data, resumed=True)
    except (KeyError, TypeError, ValueError):
        return None
    robotics_projection_expected = any(
        value is not None
        for value in (
            expected_problem_index,
            expected_suite_task_count,
            expected_rollouts_per_task,
            expected_formal_suites,
        )
    )
    if robotics_projection_expected and record.evaluation is None:
        return None
    if record.evaluation is not None:
        if (
            expected_problem_index is None
            or expected_suite_task_count is None
            or expected_rollouts_per_task is None
            or expected_formal_suites is None
            or not _projection_value_matches(record.problem_index, expected_problem_index)
            or not _projection_value_matches(
                record.evaluation.suite_task_count,
                expected_suite_task_count,
            )
            or not _projection_value_matches(
                record.evaluation.rollouts_per_task,
                expected_rollouts_per_task,
            )
            or not _projection_value_matches(
                record.evaluation.formal_suites,
                expected_formal_suites,
            )
        ):
            return None
        evidence_path = Path(record.trajectory_location)
        try:
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(evidence, Mapping):
            return None
        episode = evidence.get("episode")
        if not isinstance(episode, Mapping):
            return None
        try:
            digest = _file_sha256(evidence_path)
        except OSError:
            return None
        if (
            evidence.get("episode_evidence_schema_version") != ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION
            or (
                evaluator_identity is not None
                and evidence.get("evaluator_identity") != evaluator_identity
            )
            or episode.get("episode_id") != problem_id
            or digest != record.evaluation.evidence_digest
            or not _robot_episode_projection_matches(
                record,
                data,
                evidence,
                expected_fingerprint=fingerprint,
            )
        ):
            return None
    return record
