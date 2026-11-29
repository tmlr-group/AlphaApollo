"""Adapt AlphaApollo Workflow artifacts and collect evidence through explicit bindings."""

from __future__ import annotations

import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Protocol, cast

from alphahebe.artifacts import ArtifactPayload
from alphahebe.optimization.lifecycle import (
    ArtifactVersion,
    ExecutionCost,
    ExecutionEvidence,
    PromptPatch,
    RolePromptTarget,
    text_digest,
)
from alphahebe.runs import RunRepository

from alphaapollo.integrations.hebe.adapters.workflow.deadline import trial_control
from alphaapollo.integrations.hebe.adapters.workflow.mutation import (
    WorkflowMutationPolicy,
    validate_workflow_candidate,
)
from alphaapollo.integrations.hebe.adapters.workflow.serialization import (
    deserialize_workflow_artifact,
    parse_workflow_candidate,
    workflow_to_json,
)
from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.records.workflow.models import WorkflowInput, WorkflowResult
from alphaapollo.tool_execution.environments import EnvironmentTransition
from alphaapollo.workflows.config import OutputConfig, RunConfig, config_digest
from alphaapollo.workflows.run import run_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config

_CANDIDATE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class WorkflowEvidenceBuilder(Protocol):
    """Translate provider results into evaluator-owned promotion evidence."""

    def __call__(
        self,
        candidate_id: str,
        artifact_digest: str,
        config: RunConfig,
        results: list[WorkflowResult],
        *,
        evaluator_id: str,
        wall_seconds: float,
    ) -> ExecutionEvidence: ...


class WorkflowArtifactAdapter:
    """Own Apollo Workflow identity, validation and materialization.

    Optional repository binding stores Workflow bytes in Hebe's existing CAS.
    Callers freeze the separate execution binding in the run manifest and must
    explicitly read a selected version; constructing this adapter never adopts
    a candidate. Reopening uses the supplied binding and the stored Workflow.
    """

    def __init__(
        self,
        base_config: RunConfig,
        *,
        repository: RunRepository | None = None,
        run_id: str | None = None,
    ) -> None:
        if (repository is None) != (run_id is None):
            raise ValueError("repository and run_id must be configured together")
        if repository is not None:
            if not isinstance(repository, RunRepository):
                raise TypeError("repository must be a RunRepository")
            repository.get_run(run_id)
            self.validate_artifact(base_config)
        self._repository = repository
        self._run_id = run_id
        self._base_config = base_config
        digest = self.candidate_digest(base_config)
        self.seed_version = ArtifactVersion(
            version_id=f"v-{digest}",
            parent_version_id=None,
            artifact_ref=f"alphaapollo://workflow/v-{digest}",
            artifact_digest=digest,
        )
        self._configs = {self.seed_version.artifact_ref: base_config}
        self.seed_version = self._persist(self.seed_version, base_config, None, "baseline")

    @property
    def artifact_name(self) -> str:
        return "Workflow"

    @property
    def operator_name(self) -> str:
        return "AlphaApolloWorkflow"

    @staticmethod
    def validate_artifact(candidate: RunConfig) -> None:
        if not isinstance(candidate, RunConfig):
            raise TypeError("candidate must be a RunConfig")
        validate_composition_config(candidate)

    @staticmethod
    def artifact_digest(candidate: RunConfig) -> str:
        return WorkflowArtifactAdapter.candidate_digest(candidate)

    @staticmethod
    def serialize_artifact(candidate: RunConfig) -> str:
        WorkflowArtifactAdapter.validate_artifact(candidate)
        return workflow_to_json(candidate.workflow)

    def deserialize_artifact(self, serialized: str) -> RunConfig:
        return deserialize_workflow_artifact(self._base_config, serialized)

    def parse_artifact(self, parent: RunConfig, serialized: str):  # noqa: ANN201
        return parse_workflow_candidate(self._base_config, parent.workflow, serialized)

    @staticmethod
    def operator_description() -> str:
        return (
            "AlphaApolloWorkflow: return one complete AlphaApollo WorkflowConfig JSON object. "
            "You may make one prompt, topology, transition/retry, or ensemble modification. "
            "Every step must reference a declared role; every non-output step must route to "
            "another step; exactly one reachable output step must be terminal."
        )

    @staticmethod
    def proposal_instructions() -> str:
        return (
            "# AlphaApollo representation contract\n"
            "The <graph> field must be one complete AlphaApollo WorkflowConfig JSON object, "
            "not Python and not a patch. Preserve version and name. Return every role, step, "
            "transition, entry_step, and ensemble setting required by the child Workflow. "
            "Where the upstream prompt mentions Python code, imports, prompt_custom, or lines "
            "of code, treat those as representation-specific examples superseded by this JSON "
            "contract. Step input_template values may use the placeholders already accepted "
            "by the supplied parent Workflow. Make exactly one semantic modification relative "
            "to the supplied parent. Preserve role identities and every role field except one "
            "selected system_prompt. Prompts are stored inside role.system_prompt or "
            "step.input_template, so emit an empty <prompt></prompt>. Do not modify resource "
            "targets, role model overrides, role input_template values, tool grants, prompt_ref "
            "identities, output formats, datasets, runtimes, verifiers, the Environment, "
            "evaluator, execution budget, or executable code."
        )

    def read_prompt(
        self,
        version: ArtifactVersion,
        target: RolePromptTarget,
    ) -> str:
        return _role_prompt(self._resolve(version), target.role_id)

    def read_config(self, version: ArtifactVersion) -> RunConfig:
        """Return the immutable authoritative config for a module version."""

        return self._resolve(version)

    @staticmethod
    def candidate_digest(candidate: RunConfig) -> str:
        """Return identity for mutable Workflow content, excluding its run binding."""

        if not isinstance(candidate, RunConfig):
            raise TypeError("candidate must be a RunConfig")
        return sha256(workflow_to_json(candidate.workflow).encode("utf-8")).hexdigest()

    @staticmethod
    def validate_candidate(
        incumbent: RunConfig,
        candidate: RunConfig,
        mutation_policy: object,
    ) -> None:
        """Apply AlphaApollo's native Workflow mutation policy."""

        if not isinstance(mutation_policy, WorkflowMutationPolicy):
            raise TypeError("mutation_policy must be a WorkflowMutationPolicy")
        validate_workflow_candidate(incumbent, candidate, mutation_policy)

    def materialize(
        self,
        parent: ArtifactVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ArtifactVersion:
        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe path component")
        parent_config = self._resolve(parent)
        current_text = _role_prompt(parent_config, patch.target.role_id)
        if text_digest(current_text) != patch.before_digest:
            raise ValueError("prompt patch is stale for the parent module version")

        candidate_config = _replace_role_prompt(
            parent_config,
            role_id=patch.target.role_id,
            prompt=patch.after_text,
        )
        validate_composition_config(candidate_config)
        digest = self.candidate_digest(candidate_config)
        lineage_digest = sha256(
            f"{parent.version_id}\0{candidate_id}\0{digest}".encode()
        ).hexdigest()[:12]
        version_id = f"v-{lineage_digest}"
        version = ArtifactVersion(
            version_id=version_id,
            parent_version_id=parent.version_id,
            artifact_ref=f"alphaapollo://workflow/{version_id}",
            artifact_digest=digest,
        )
        return self._persist(version, candidate_config, parent, candidate_id)

    def materialize_workflow(
        self,
        parent: ArtifactVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ArtifactVersion:
        """Bind a validated complete Workflow candidate to one child version."""

        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe path component")
        self._resolve(parent)
        if not isinstance(candidate, RunConfig):
            raise TypeError("candidate must be a RunConfig")
        validate_composition_config(candidate)
        digest = self.candidate_digest(candidate)
        lineage_digest = sha256(
            f"{parent.version_id}\0{candidate_id}\0{digest}".encode()
        ).hexdigest()[:12]
        version_id = f"v-{lineage_digest}"
        version = ArtifactVersion(
            version_id=version_id,
            parent_version_id=parent.version_id,
            artifact_ref=f"alphaapollo://workflow/{version_id}",
            artifact_digest=digest,
        )
        return self._persist(version, candidate, parent, candidate_id)

    def _persist(
        self,
        version: ArtifactVersion,
        config: RunConfig,
        parent: ArtifactVersion | None,
        label: str,
    ) -> ArtifactVersion:
        if self._repository is None:
            self._configs[version.artifact_ref] = config
            return version
        parents = (parent.version_id,) if parent is not None else ()
        attempt = self._repository.record_attempt(
            run_id=self._run_id,
            method_id="apollo-workflow" if parent is not None else "baseline",
            status="proposed",
            parent_version_ids=parents,
            proposal={"artifact_digest": version.artifact_digest},
            method_candidate_id=label,
            idempotency_key=f"apollo-workflow:{label}:attempt",
        )
        return self._repository.commit_artifact(
            run_id=self._run_id,
            attempt_id=attempt.attempt_id,
            payload=ArtifactPayload(
                self.serialize_artifact(config).encode("utf-8"),
                "workflow",
                "alphaapollo",
                "application/json",
                "alphaapollo.workflow.v1",
                "alphaapollo.workflow",
                "1",
            ),
            parent_version_ids=parents,
            idempotency_key=f"apollo-workflow:{label}:version",
        )

    def _resolve(self, version: ArtifactVersion) -> RunConfig:
        if self._repository is not None:
            stored = self._repository.get_version(version.version_id)
            if stored != version or stored.run_id != self._run_id:
                raise ValueError("Workflow artifact version does not belong to this run")
            payload = self._repository.load_payload(version.version_id)
            if (
                payload.artifact_kind,
                payload.provider,
                payload.media_type,
                payload.schema_version,
                payload.codec,
                payload.codec_version,
            ) != (
                "workflow",
                "alphaapollo",
                "application/json",
                "alphaapollo.workflow.v1",
                "alphaapollo.workflow",
                "1",
            ):
                raise ValueError("Unsupported Apollo Workflow artifact codec")
            config = self.deserialize_artifact(payload.content.decode("utf-8"))
            if self.candidate_digest(config) != version.artifact_digest:
                raise ValueError("Workflow artifact digest does not match its version")
            return config
        try:
            config = self._configs[version.artifact_ref]
        except KeyError as exc:
            raise ValueError(f"unknown Workflow artifact {version.artifact_ref!r}") from exc
        if self.candidate_digest(config) != version.artifact_digest:
            raise ValueError("Workflow artifact digest does not match its version")
        return config


class WorkflowEvidenceCollector:
    """Execute Workflow artifacts under one explicit evidence authority."""

    def __init__(
        self,
        artifacts: WorkflowArtifactAdapter,
        run_config: RunConfig,
        *,
        output_root: Path,
        inputs: Sequence[WorkflowInput] | None = None,
        evaluator_id: str = "terminal-transition-mean-v1",
        evidence_builder: WorkflowEvidenceBuilder | None = None,
    ) -> None:
        if not isinstance(artifacts, WorkflowArtifactAdapter):
            raise TypeError("artifacts must be a WorkflowArtifactAdapter")
        if not isinstance(run_config, RunConfig):
            raise TypeError("run_config must be a RunConfig")
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError("evaluator_id must be non-empty")
        if evidence_builder is None and evaluator_id != "terminal-transition-mean-v1":
            raise ValueError(f"evaluator {evaluator_id!r} requires an injected evidence_builder")
        if evidence_builder is not None and not callable(evidence_builder):
            raise TypeError("evidence_builder must be callable")
        self._artifacts = artifacts
        self._run_config = run_config
        self._output_root = Path(output_root)
        self._inputs = tuple(inputs) if inputs is not None else None
        self._evaluator_id = evaluator_id
        self._evidence_builder = evidence_builder or terminal_transition_evidence

    def collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
        *,
        timeout_s: float | None = None,
    ) -> ExecutionEvidence:
        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe path component")
        artifact = self._artifacts.read_config(version)
        bound = replace(self._run_config, workflow=artifact.workflow)
        config = _with_output(bound, self._output_root, candidate_id)
        validate_composition_config(config)
        control = trial_control(config, timeout_s)
        started = time.monotonic()
        results = run_workflow(
            config,
            inputs=self._inputs,
            **({"execution_control": control} if control is not None else {}),
        )
        if control is not None:
            control.check()
        wall_seconds = time.monotonic() - started
        evidence = self._evidence_builder(
            candidate_id,
            version.artifact_digest,
            config,
            results,
            evaluator_id=self._evaluator_id,
            wall_seconds=wall_seconds,
        )
        if evidence.artifact_digest != version.artifact_digest:
            raise ValueError("executed Workflow does not match the requested artifact version")
        if control is not None:
            control.check()
        return evidence


def _replace_role_prompt(config: RunConfig, *, role_id: str, prompt: str) -> RunConfig:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("candidate prompt must be non-empty")
    found = False
    roles = []
    for role in config.workflow.roles:
        if role.id == role_id:
            role = replace(role, system_prompt=prompt, prompt_ref=None)
            found = True
        roles.append(role)
    if not found:
        raise ValueError(f"unknown mutable role {role_id!r}")
    return replace(config, workflow=replace(config.workflow, roles=tuple(roles)))


def _with_output(config: RunConfig, output_root: Path, candidate_id: str) -> RunConfig:
    output = OutputConfig(
        directory=(output_root / candidate_id).resolve(),
        format=config.output.format,
    )
    return replace(config, output=output)


def _role_prompt(config: RunConfig, role_id: str) -> str:
    for role in config.workflow.roles:
        if role.id == role_id:
            if not isinstance(role.system_prompt, str) or not role.system_prompt.strip():
                raise ValueError(f"role {role_id!r} has no non-empty system_prompt")
            return role.system_prompt
    raise ValueError(f"unknown mutable role {role_id!r}")


def terminal_transition_evidence(
    candidate_id: str,
    artifact_digest: str,
    config: RunConfig,
    results: list[WorkflowResult],
    *,
    evaluator_id: str = "terminal-transition-mean-v1",
    wall_seconds: float,
) -> ExecutionEvidence:
    if not results:
        raise ValueError("Workflow produced no results")

    rewards: list[float] = []
    successes: list[bool] = []
    trajectory_refs: list[str] = []
    agents: dict[str, AgentResult] = {}
    for result in results:
        if result.status != "completed" or result.output is None:
            raise ValueError(f"Workflow result {result.input_id!r} is incomplete")
        transition = _terminal_transition(result)
        rewards.append(float(transition.reward))
        successes.append(transition.success)
        trajectory_refs.extend(result.trajectory_refs)
        for step in result.steps:
            child = _output_agent(step.output)
            if child is not None:
                agents.setdefault(child.task_id, child)

    cost = _cost_from_agents(agents.values(), wall_seconds=wall_seconds)

    return ExecutionEvidence(
        candidate_id=candidate_id,
        status="complete",
        artifact_digest=artifact_digest,
        execution_digest=config_digest(config),
        evaluator_digest=sha256(evaluator_id.encode("utf-8")).hexdigest(),
        score=sum(rewards) / len(rewards),
        rewards=tuple(rewards),
        successes=tuple(successes),
        trajectory_refs=tuple(dict.fromkeys(trajectory_refs)),
        trajectory_path=str((config.output.directory / "trajectories.jsonl").resolve()),
        cost=cost,
    )


def _output_agent(output: AgentResult | VerificationResult) -> AgentResult | None:
    return output if isinstance(output, AgentResult) else output.agent_result


def _terminal_transition(result: WorkflowResult) -> EnvironmentTransition:
    if result.output is None:
        raise ValueError(f"Workflow result {result.input_id!r} has no output")
    agent = _output_agent(result.output)
    if agent is None or not agent.turns:
        raise ValueError(f"Workflow result {result.input_id!r} has no terminal trajectory")
    transition = agent.turns[-1].environment_transition
    if not transition.done or transition.success is None:
        raise ValueError(f"Workflow result {result.input_id!r} has no terminal score")
    return cast(EnvironmentTransition, transition)


def _usage_count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _inputs_by_problem(inputs: Sequence[WorkflowInput]) -> dict[str, WorkflowInput]:
    if not inputs:
        raise ValueError("inputs must be non-empty")
    indexed: dict[str, WorkflowInput] = {}
    for workflow_input in inputs:
        if workflow_input.problem in indexed:
            raise ValueError("WorkflowInput problems must be unique for PromptSearch lookup")
        indexed[workflow_input.problem] = workflow_input
    return indexed


def _execution_cost(
    results: Sequence[WorkflowResult],
    *,
    wall_seconds: float,
) -> ExecutionCost:
    agents: dict[str, AgentResult] = {}
    for result in results:
        for step in result.steps:
            agent = _output_agent(step.output)
            if agent is not None:
                agents.setdefault(agent.task_id, agent)
    return _cost_from_agents(agents.values(), wall_seconds=wall_seconds)


def _cost_from_agents(
    agents: Iterable[AgentResult],
    *,
    wall_seconds: float,
) -> ExecutionCost:
    prompt_tokens = 0
    completion_tokens = 0
    model_calls = 0
    tool_calls = 0
    for agent in agents:
        for turn in agent.turns:
            usage = turn.generation_response.usage
            prompt_tokens += _usage_count(usage.get("prompt_tokens"))
            completion_tokens += _usage_count(usage.get("completion_tokens"))
            model_calls += 1
            tool_calls += len(turn.generation_response.tool_calls)
    return ExecutionCost(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        model_calls=model_calls,
        tool_calls=tool_calls,
        wall_seconds=wall_seconds,
    )


def _sum_cost(left: ExecutionCost, right: ExecutionCost) -> ExecutionCost:
    return ExecutionCost(
        prompt_tokens=left.prompt_tokens + right.prompt_tokens,
        completion_tokens=left.completion_tokens + right.completion_tokens,
        model_calls=left.model_calls + right.model_calls,
        tool_calls=left.tool_calls + right.tool_calls,
        wall_seconds=left.wall_seconds + right.wall_seconds,
    )
