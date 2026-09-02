"""Materialize and execute AlphaLoop candidates with AlphaApollo."""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import replace
from hashlib import sha256
from itertools import count
from pathlib import Path
from threading import Lock
from typing import Any, cast

from alphaapollo.common.environment import EnvironmentTransition
from alphaapollo.learning.text_opt.sampling import TaskSample
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.config import OutputConfig, RunConfig, config_digest
from alphaapollo.workflows.records import WorkflowInput, WorkflowResult
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import run_workflow
from alphaapollo.applications.optimization.workflow_mutation import (
    WorkflowMutationPolicy,
    validate_workflow_candidate,
)
from alphaloop.optimization import (
    ExecutionCost,
    ExecutionEvidence,
    PromptPatch,
    ReasoningModuleVersion,
    RolePromptTarget,
    text_digest,
)

_CANDIDATE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class WorkflowRunner:
    """Resolve version artifacts and execute them through native AlphaApollo APIs."""

    def __init__(self, base_config: RunConfig, *, output_root: Path) -> None:
        self._output_root = Path(output_root)
        digest = config_digest(base_config)
        self.seed_version = ReasoningModuleVersion(
            version_id=f"v-{digest}",
            parent_version_id=None,
            artifact_ref=f"alphaapollo://workflow/v-{digest}",
            workflow_digest=digest,
        )
        self._configs = {self.seed_version.artifact_ref: base_config}

    def read_prompt(
        self,
        version: ReasoningModuleVersion,
        target: RolePromptTarget,
    ) -> str:
        return _role_prompt(self._resolve(version), target.role_id)

    def read_config(self, version: ReasoningModuleVersion) -> RunConfig:
        """Return the immutable authoritative config for a module version."""

        return self._resolve(version)

    @staticmethod
    def candidate_digest(candidate: RunConfig) -> str:
        """Return the native Workflow identity used by AlphaLoop."""

        if not isinstance(candidate, RunConfig):
            raise TypeError("candidate must be a RunConfig")
        return config_digest(candidate)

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
        parent: ReasoningModuleVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ReasoningModuleVersion:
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
        digest = config_digest(candidate_config)
        lineage_digest = sha256(
            f"{parent.version_id}\0{candidate_id}\0{digest}".encode()
        ).hexdigest()[:12]
        version_id = f"v-{lineage_digest}"
        version = ReasoningModuleVersion(
            version_id=version_id,
            parent_version_id=parent.version_id,
            artifact_ref=f"alphaapollo://workflow/{version_id}",
            workflow_digest=digest,
        )
        self._configs[version.artifact_ref] = candidate_config
        return version

    def materialize_workflow(
        self,
        parent: ReasoningModuleVersion,
        candidate: RunConfig,
        candidate_id: str,
    ) -> ReasoningModuleVersion:
        """Bind a validated complete Workflow candidate to one child version."""

        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe path component")
        self._resolve(parent)
        if not isinstance(candidate, RunConfig):
            raise TypeError("candidate must be a RunConfig")
        validate_composition_config(candidate)
        digest = config_digest(candidate)
        lineage_digest = sha256(
            f"{parent.version_id}\0{candidate_id}\0{digest}".encode()
        ).hexdigest()[:12]
        version_id = f"v-{lineage_digest}"
        version = ReasoningModuleVersion(
            version_id=version_id,
            parent_version_id=parent.version_id,
            artifact_ref=f"alphaapollo://workflow/{version_id}",
            workflow_digest=digest,
        )
        self._configs[version.artifact_ref] = candidate
        return version

    def evaluate(
        self,
        version: ReasoningModuleVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe path component")
        config = _with_output(self._resolve(version), self._output_root, candidate_id)
        validate_composition_config(config)
        started = time.monotonic()
        results = run_workflow(config)
        wall_seconds = time.monotonic() - started
        evidence = _circle_packing_evidence(
            candidate_id,
            config,
            results,
            wall_seconds=wall_seconds,
        )
        if evidence.workflow_digest != version.workflow_digest:
            raise ValueError("executed Workflow does not match the requested module version")
        return evidence

    def _resolve(self, version: ReasoningModuleVersion) -> RunConfig:
        try:
            config = self._configs[version.artifact_ref]
        except KeyError as exc:
            raise ValueError(f"unknown reasoning-module artifact {version.artifact_ref!r}") from exc
        if config_digest(config) != version.workflow_digest:
            raise ValueError("reasoning-module artifact digest does not match its version")
        return config


class WorkflowPromptEvaluator:
    """Materialize, validate, run, and score one candidate-local Workflow."""

    def __init__(self, base_config: RunConfig, *, role_id: str, output_root: Path) -> None:
        self._base_config = base_config
        self._role_id = role_id
        self._output_root = Path(output_root)
        self.incumbent_text = _role_prompt(base_config, role_id)

    def materialize(self, prompt: str, candidate_id: str) -> RunConfig:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("candidate prompt must be non-empty")
        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe path component")

        config = _replace_role_prompt(self._base_config, role_id=self._role_id, prompt=prompt)
        return _with_output(config, self._output_root, candidate_id)

    def evaluate(self, prompt: str, candidate_id: str) -> ExecutionEvidence:
        config = self.materialize(prompt, candidate_id)
        validate_composition_config(config)
        started = time.monotonic()
        results = run_workflow(config)
        wall_seconds = time.monotonic() - started
        return _circle_packing_evidence(
            candidate_id,
            config,
            results,
            wall_seconds=wall_seconds,
        )


class WorkflowPromptSampler:
    """Run each TextOpt prompt trial through a complete AlphaApollo Workflow."""

    def __init__(
        self,
        base_config: RunConfig,
        *,
        role_id: str,
        inputs: Sequence[WorkflowInput],
        output_root: Path,
    ) -> None:
        if base_config.environment.type != "circle_packing":
            raise ValueError("Workflow TextOpt trials require the Circle Packing environment")
        self._evaluator = WorkflowPromptEvaluator(
            base_config,
            role_id=role_id,
            output_root=output_root,
        )
        self._inputs = _inputs_by_problem(inputs)
        self._trial_indexes = count()
        self._pending_scores: dict[tuple[str, str], deque[tuple[float, str]]] = defaultdict(deque)
        self._score_lock = Lock()
        self._execution_cost = ExecutionCost()

    def sample(self, system_prompt: str, problem: str) -> TaskSample:
        try:
            workflow_input = self._inputs[problem]
        except KeyError as exc:
            raise ValueError("TextOpt problem has no registered WorkflowInput") from exc

        prompt_digest = sha256(f"{workflow_input.input_id}\0{system_prompt}".encode()).hexdigest()[
            :12
        ]
        trial_id = f"search-{next(self._trial_indexes):06d}-{prompt_digest}"
        config = self._evaluator.materialize(system_prompt, trial_id)
        validate_composition_config(config)
        started = time.monotonic()
        results = run_workflow(config, inputs=[workflow_input])
        wall_seconds = time.monotonic() - started
        if len(results) != 1:
            raise ValueError("one TextOpt task must produce exactly one Workflow result")
        result = results[0]
        if result.status != "completed" or result.output is None:
            raise ValueError("TextOpt Workflow trial did not complete")
        agent = _output_agent(result.output)
        if agent is None:
            raise ValueError("TextOpt Workflow trial produced no agent output")

        transition = _terminal_transition(result)
        feedback = (
            f"Circle Packing reward: {transition.reward:.6g}; valid solution: {transition.success}."
        )
        cost = _execution_cost(results, wall_seconds=wall_seconds)
        with self._score_lock:
            self._pending_scores[(problem, agent.final_text)].append(
                (float(transition.reward), feedback)
            )
            self._execution_cost = _sum_cost(self._execution_cost, cost)
        return TaskSample(
            completion=agent.final_text,
            termination_reason=agent.termination_reason,
            trajectory_location=str((config.output.directory / "trajectories.jsonl").resolve()),
            usage={
                "prompt_tokens": cost.prompt_tokens,
                "completion_tokens": cost.completion_tokens,
            },
            runtime_result=result,
        )

    def score(self, data_inst: dict[str, Any], completion: str) -> tuple[float, str]:
        """Return search feedback from the matching complete Workflow trial."""

        problem = data_inst.get("problem")
        if not isinstance(problem, str):
            raise TypeError("TextOpt data instance must contain a string problem")
        key = (problem, completion)
        with self._score_lock:
            pending = self._pending_scores.get(key)
            if not pending:
                raise ValueError("no complete Workflow trial matches this TextOpt score request")
            score = pending.popleft()
            if not pending:
                self._pending_scores.pop(key, None)
        return score

    @property
    def execution_cost(self) -> ExecutionCost:
        """Cumulative complete-Workflow cost incurred during text search."""

        with self._score_lock:
            return self._execution_cost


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


def _circle_packing_evidence(
    candidate_id: str,
    config: RunConfig,
    results: list[WorkflowResult],
    *,
    wall_seconds: float,
) -> ExecutionEvidence:
    if config.environment.type != "circle_packing":
        raise ValueError("promotion evidence requires the fixed Circle Packing environment")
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
        workflow_digest=config_digest(config),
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
            raise ValueError("WorkflowInput problems must be unique for TextOpt lookup")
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
