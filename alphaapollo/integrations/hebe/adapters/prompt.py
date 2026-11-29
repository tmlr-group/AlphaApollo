"""Bridge AlphaHebe prompt search to AlphaApollo Workflow artifacts."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from itertools import count
from pathlib import Path
from threading import Lock, get_ident
from typing import Any

from alphahebe.optimization.lifecycle import (
    ArtifactVersion,
    ExecutionCost,
    PromptCandidateProposal,
    PromptPatch,
    RolePromptTarget,
    text_digest,
)
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLM
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample, TaskSampler
from alphahebe.optimization.lifecycle.evaluation.prompt import PromptScorer
from alphahebe.optimization.methods.text.registry import OptimizerRegistry, builtin_optimizer_specs
from alphahebe.workflows.prompt import run_prompt_search

from alphaapollo.integrations.hebe.adapters.workflow.deadline import trial_control
from alphaapollo.integrations.hebe.adapters.workflow.runtime import (
    _CANDIDATE_ID,
    WorkflowArtifactAdapter,
    _execution_cost,
    _inputs_by_problem,
    _output_agent,
    _replace_role_prompt,
    _role_prompt,
    _sum_cost,
    _terminal_transition,
    _with_output,
)
from alphaapollo.records.workflow.models import WorkflowInput, WorkflowResult
from alphaapollo.workflows.config import RunConfig
from alphaapollo.workflows.run import run_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config


class PromptArtifactAdapter:
    """Expose the prompt-only view of an AlphaApollo Workflow artifact."""

    def __init__(self, workflow: WorkflowArtifactAdapter) -> None:
        if not isinstance(workflow, WorkflowArtifactAdapter):
            raise TypeError("workflow must be a WorkflowArtifactAdapter")
        self._workflow = workflow
        self.seed_version = workflow.seed_version

    def read_prompt(
        self,
        version: ArtifactVersion,
        target: RolePromptTarget,
    ) -> str:
        return self._workflow.read_prompt(version, target)

    def prompt_digest(
        self,
        version: ArtifactVersion,
        target: RolePromptTarget,
    ) -> str:
        return text_digest(self.read_prompt(version, target))

    def materialize(
        self,
        parent: ArtifactVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ArtifactVersion:
        return self._workflow.materialize(parent, patch, candidate_id)


class ConfiguredPromptSearchMethod:
    """Produce a prompt proposal with the configured AlphaHebe search method."""

    def __init__(
        self,
        config_path: str,
        *,
        target: RolePromptTarget,
        task_llm: TaskSampler,
        reflection_llm: MessageLLM,
        score_fn: PromptScorer,
        run_identity: Mapping[str, Any] | None = None,
    ) -> None:
        self._config_path = config_path
        self._target = target
        self._task_llm = task_llm
        self._reflection_llm = reflection_llm
        self._score_fn = score_fn
        self._run_identity = run_identity

    @property
    def target(self) -> RolePromptTarget:
        return self._target

    def propose(self, incumbent_text: str) -> PromptCandidateProposal:
        configured_seed = _configured_seed_text(self._config_path)
        if configured_seed != incumbent_text:
            raise ValueError("PromptSearch seed_text does not match the incumbent role prompt")
        registry = OptimizerRegistry(builtin_optimizer_specs())
        result = run_prompt_search(
            self._config_path,
            task_llm=self._task_llm,
            reflection_llm=self._reflection_llm,
            score_fn=self._score_fn,
            run_identity=self._run_identity,
            optimizer_resolver=lambda name: registry.resolve(
                name, artifact_kind="prompt", media_type="text/plain"
            ),
        )
        if result.get("seed_text") != incumbent_text:
            raise ValueError("PromptSearch seed_text does not match the incumbent role prompt")

        optimizer = result.get("optimizer")
        best_text = result.get("best_text")
        if not isinstance(optimizer, str) or not isinstance(best_text, str):
            raise TypeError("PromptSearch result is missing optimizer or best_text")
        search_record = {key: value for key, value in result.items() if key != "best_text"}
        execution_cost = getattr(self._task_llm, "execution_cost", None)
        if isinstance(execution_cost, ExecutionCost):
            search_record["workflow_execution_cost"] = asdict(execution_cost)
        return PromptCandidateProposal(
            patch=PromptPatch(
                target=self._target,
                before_digest=text_digest(incumbent_text),
                after_text=best_text,
                method_id=optimizer,
            ),
            search_record=search_record,
        )


class WorkflowPromptMaterializer:
    """Materialize one prompt in a candidate-local AlphaApollo Workflow config."""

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


class _WorkflowPromptScore:
    """Callable score seam that advertises the owning sampler's safety."""

    def __init__(self, sampler: WorkflowPromptSampler) -> None:
        self._sampler = sampler

    @property
    def thread_safe(self) -> bool:
        return self._sampler.thread_safe

    def __call__(self, data_inst: dict[str, Any], completion: str) -> tuple[float, str]:
        return self._sampler._consume_score(data_inst, completion)


class WorkflowPromptSampler:
    """Run each PromptSearch prompt trial through a complete AlphaApollo Workflow."""

    def __init__(
        self,
        base_config: RunConfig,
        *,
        role_id: str,
        inputs: Sequence[WorkflowInput],
        output_root: Path,
        evaluator_id: str = "terminal-transition-mean-v1",
        score_result: Callable[[WorkflowResult], tuple[float, str]] | None = None,
    ) -> None:
        if not isinstance(evaluator_id, str) or not evaluator_id.strip():
            raise ValueError("evaluator_id must be non-empty")
        if score_result is None and evaluator_id != "terminal-transition-mean-v1":
            raise ValueError(f"evaluator {evaluator_id!r} requires an injected score_result")
        if score_result is not None and not callable(score_result):
            raise TypeError("score_result must be callable")
        self._materializer = WorkflowPromptMaterializer(
            base_config,
            role_id=role_id,
            output_root=output_root,
        )
        self._inputs = _inputs_by_problem(inputs)
        self._score_lock = Lock()
        self._trial_indexes = count()
        self._pending_scores: dict[int, tuple[str, str, float, str]] = {}
        self._execution_cost = ExecutionCost()
        if score_result is None:
            self._score_result = _terminal_search_feedback
            self._thread_safe = True
        else:
            self._score_result = score_result
            self._thread_safe = getattr(score_result, "thread_safe", False) is True
        self._score = _WorkflowPromptScore(self)

    @property
    def thread_safe(self) -> bool:
        """Whether complete Workflow sampling and its scorer may run concurrently."""

        return self._thread_safe

    @property
    def score(self) -> _WorkflowPromptScore:
        """Return the score callable paired with this sampler."""

        return self._score

    def sample(self, system_prompt: str, problem: str) -> TaskSample:
        return self._sample(system_prompt, problem, timeout_s=None)

    def sample_with_timeout(
        self, system_prompt: str, problem: str, *, timeout_s: float
    ) -> TaskSample:
        """Use the remaining search budget for native generation and owned tools."""
        return self._sample(system_prompt, problem, timeout_s=timeout_s)

    def _sample(self, system_prompt: str, problem: str, *, timeout_s: float | None) -> TaskSample:
        try:
            workflow_input = self._inputs[problem]
        except KeyError as exc:
            raise ValueError("PromptSearch problem has no registered WorkflowInput") from exc

        prompt_digest = sha256(f"{workflow_input.input_id}\0{system_prompt}".encode()).hexdigest()[
            :12
        ]
        with self._score_lock:
            trial_index = next(self._trial_indexes)
        trial_id = f"search-{trial_index:06d}-{prompt_digest}"
        config = self._materializer.materialize(system_prompt, trial_id)
        validate_composition_config(config)
        control = trial_control(config, timeout_s)
        started = time.monotonic()
        results = run_workflow(
            config,
            inputs=[workflow_input],
            **({"execution_control": control} if control is not None else {}),
        )
        if control is not None:
            control.check()
        wall_seconds = time.monotonic() - started
        if len(results) != 1:
            raise ValueError("one PromptSearch task must produce exactly one Workflow result")
        result = results[0]
        if result.status != "completed" or result.output is None:
            raise ValueError("PromptSearch Workflow trial did not complete")
        agent = _output_agent(result.output)
        if agent is None:
            raise ValueError("PromptSearch Workflow trial produced no agent output")

        score, feedback = self._score_result(result)
        if control is not None:
            control.check()
        cost = _execution_cost(results, wall_seconds=wall_seconds)
        with self._score_lock:
            self._pending_scores[get_ident()] = (problem, agent.final_text, score, feedback)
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

    def _consume_score(
        self,
        data_inst: dict[str, Any],
        completion: str,
    ) -> tuple[float, str]:
        """Return search feedback from the matching complete Workflow trial."""

        problem = data_inst.get("problem")
        if not isinstance(problem, str):
            raise TypeError("PromptSearch data instance must contain a string problem")
        with self._score_lock:
            pending = self._pending_scores.pop(get_ident(), None)
            if pending is None:
                raise ValueError(
                    "no complete Workflow trial matches this PromptSearch score request"
                )
        pending_problem, pending_completion, score, feedback = pending
        if (problem, completion) != (pending_problem, pending_completion):
            raise ValueError("PromptSearch score request does not match the pending Workflow trial")
        return score, feedback

    @property
    def execution_cost(self) -> ExecutionCost:
        """Cumulative complete-Workflow cost incurred during text search."""

        with self._score_lock:
            return self._execution_cost


def _terminal_search_feedback(result: WorkflowResult) -> tuple[float, str]:
    transition = _terminal_transition(result)
    return (
        float(transition.reward),
        f"Reward: {transition.reward:.6g}; success: {transition.success}.",
    )


def _configured_seed_text(config_path: str) -> str:
    """Read the configured seed before any paid optimizer side effect."""

    import yaml

    root = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    node: object = root
    for key in ("alphahebe", "prompt_search"):
        if not isinstance(node, dict):
            raise ValueError("config has no alphahebe.prompt_search.* block")
        node = node.get(key)
    if not isinstance(node, dict):
        raise ValueError("config has no alphahebe.prompt_search.* block")
    seed_text = node.get("seed_text")
    if not isinstance(seed_text, str) or not seed_text.strip():
        raise ValueError("config requires non-empty seed_text")
    return seed_text


__all__ = [
    "PromptArtifactAdapter",
    "ConfiguredPromptSearchMethod",
    "WorkflowPromptMaterializer",
    "WorkflowPromptSampler",
]
