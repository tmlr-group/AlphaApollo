"""Math candidate memory backed by pinned SkyDiscover search policies.

AlphaApollo's Workflow remains the only generation and Environment-evaluation
controller. This module owns the candidate-population view used to choose a
prior solution and supporting context for the next solver call.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import random
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.base import EnvironmentTransition
from alphaapollo.common.environment.circle_packing import DEFAULT_TIMEOUT_SECONDS
from alphaapollo.common.generation import (
    GenerationRequest,
    GenerationResponse,
    Provenance,
    SamplingOptions,
    ToolCall,
)
from alphaapollo.evolving.memory import (
    MemoryEntry,
    MemoryKind,
    MemoryLifetime,
    MemoryProvenance,
    MemoryScope,
)
from alphaapollo.reasoning.runtime import AgentResult, AgentTask, AgentTurn
from alphaapollo.reasoning.runtime.environment_lifecycle import invoke_environment_init
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAuxiliaryError
from alphaapollo.workflows.config import MemoryConfig, WorkflowConfig, _thaw_json
from alphaapollo.workflows.memory import WorkflowMemorySession
from alphaapollo.workflows.memory._journal import JournalDecodeError, read_journal_records
from alphaapollo.workflows.memory.adapter import WorkflowMemoryContext
from alphaapollo.workflows.records import StepResult, WorkflowInput, WorkflowResumeStep

SKYDISCOVER_COMMIT = "dc10ece02c55f49fd2f20cc1b5355fab4d8ba9e9"
SKYDISCOVER_MAX_SOLUTION_LENGTH = 60_000

_SEARCH_BY_WORKFLOW = {
    "math_topk": "topk",
    "math_best_of_n": "best_of_n",
    "math_beam_search": "beam_search",
    "math_openevolve_native": "openevolve_native",
    "math_adaevolve": "adaevolve",
}
_ROOT_OPTION_KEYS = frozenset(
    {
        "candidate_budget",
        "database",
        "initial_program_path",
        "max_context_chars",
        "num_context_programs",
        "random_seed",
        "retry_times",
    }
)
_PROGRAM_BLOCK = re.compile(r"<program>(.*?)</program>", re.IGNORECASE | re.DOTALL)
_GLOBAL_RANDOM_LOCK = threading.RLock()
_INITIAL_PROGRAM_STEP_ID = "initial_program"
_OPTIMIZER_ROLE_ID = "optimizer"

_CIRCLE_PACKING_SYSTEM_PROMPT = (
    "You are an expert mathematician specializing in circle packing problems and "
    "computational geometry. Your task is to improve a constructor function that directly "
    "produces a specific arrangement of 26 circles in a unit square, maximizing the sum of "
    "their radii. The AlphaEvolve paper achieved a sum of 2.635 for n=26.\n\n"
    "Key geometric insights:\n"
    "- Circle packings often follow hexagonal patterns in the densest regions\n"
    "- Maximum density for infinite circle packing is pi/(2*sqrt(3)) ≈ 0.9069\n"
    "- Edge effects make square container packing harder than infinite packing\n"
    "- Circles can be placed in layers or shells when confined to a square\n"
    "- Similar radius circles often form regular patterns, while varied radii allow better "
    "space utilization\n"
    "- Perfect symmetry may not yield the optimal packing due to edge effects\n\n"
    "Focus on designing an explicit constructor that places each circle in a specific "
    "position, rather than an iterative search algorithm.\n"
)


def math_search_name(workflow_name: str) -> str:
    """Return the sole search-policy name authorized by a Math workflow."""

    try:
        return _SEARCH_BY_WORKFLOW[workflow_name]
    except KeyError as exc:
        raise ValueError(
            f"{workflow_name!r} is not a supported Math workflow; expected one of "
            f"{sorted(_SEARCH_BY_WORKFLOW)}"
        ) from exc


def validate_math_memory_composition(
    config: MemoryConfig,
    *,
    workflow: WorkflowConfig,
    environment_type: str,
) -> None:
    """Reject an unusable MathMemory recipe before resources are constructed."""

    if environment_type != "circle_packing":
        raise ValueError("MathMemory requires environment.type='circle_packing'")
    non_agent_steps = [step.id for step in workflow.steps if step.kind != "agent"]
    if non_agent_steps:
        raise ValueError(
            f"MathMemory requires an agent-only workflow; incompatible steps: {non_agent_steps}"
        )
    settings = _validated_math_memory_settings(config, workflow_name=workflow.name)
    _validated_skydiscover_database_config(
        settings.search_name,
        settings.database_options,
        Path("."),
    )


class MathMemoryAdapter:
    """Project evaluated Math candidates into the shared memory contract."""

    def __init__(self, *, cross_run: bool = False) -> None:
        self._cross_run = bool(cross_run)

    def scope(self, *, context: WorkflowMemoryContext) -> MemoryScope:
        math_search_name(context.workflow_name)
        task_id = (
            context.workflow_input.input_id
            if self._cross_run
            else f"{context.workflow_input.input_id}:branch-{context.branch_index}"
        )
        return MemoryScope(
            namespace_id=f"math:{context.workflow_name}",
            task_id=task_id,
            run_id=context.run_id,
        )

    def retrieval_query(
        self,
        *,
        context: WorkflowMemoryContext,
        prompt: str,
    ) -> str:
        return f"{context.workflow_input.problem}\n{context.step_id}\n{prompt[-4_000:]}"

    def project_output(
        self,
        output: object,
        *,
        context: WorkflowMemoryContext,
        scope: MemoryScope,
    ) -> MemoryEntry | None:
        if not isinstance(output, AgentResult) or not output.turns:
            return None
        transition = output.turns[-1].environment_transition
        reward = math.fsum(turn.environment_transition.reward for turn in output.turns)
        metadata = _scalar_metadata(transition.metadata)
        event_id = metadata.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            event_id = output.task_id
        record = {
            "schema_version": 1,
            "workflow_name": context.workflow_name,
            "input_id": context.workflow_input.input_id,
            "branch_index": context.branch_index,
            "step_id": context.step_id,
            "candidate_id": output.task_id,
            "reward": reward,
            "success": transition.success,
            "termination_reason": transition.termination_reason,
            "solution": output.final_text,
            "terminal_metrics": metadata,
        }
        return MemoryEntry(
            kind=MemoryKind.RESULT if transition.success else MemoryKind.FAILURE,
            content=json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            scope=scope,
            provenance=MemoryProvenance(
                actor_id="math-environment",
                source_event_id=event_id,
                artifact_ids=(output.task_id,),
            ),
            lifetime=MemoryLifetime.PERSISTENT if self._cross_run else MemoryLifetime.RUN,
        )


@dataclass(frozen=True, slots=True)
class _MathMemorySettings:
    search_name: str
    options: Mapping[str, Any]
    database_options: Mapping[str, Any]
    initial_program_path: Path
    initial_program: str


@dataclass(frozen=True, slots=True)
class _SampledContext:
    parent_id: str | None
    parent_label: str
    context_info: tuple[tuple[str, str], ...] = ()
    paradigm: Mapping[str, object] | None = None
    sibling_ids: tuple[str, ...] = ()
    sampling_mode: str | None = None


@dataclass(slots=True)
class _SearchState:
    database: object
    program_type: type
    checkpoint_path: Path
    random_state: object
    pending: _SampledContext | None = None
    pending_attempts: int = 0
    logical_iteration: int = 0
    evaluations: int = 0
    results: dict[str, AgentResult] | None = None
    rewards: dict[str, float] | None = None
    program_sources: dict[str, str] | None = None
    last_error: str | None = None
    failed_attempts: list[dict[str, object]] | None = None
    finalized_id: str | None = None
    ada_seeded: bool = False
    initial_candidate_id: str | None = None
    recovered_steps: tuple[WorkflowResumeStep, ...] = ()
    pending_recovered: bool = False
    recovered_pending_step_id: str | None = None

    def __post_init__(self) -> None:
        self.results = {} if self.results is None else self.results
        self.rewards = {} if self.rewards is None else self.rewards
        self.program_sources = {} if self.program_sources is None else self.program_sources
        self.failed_attempts = [] if self.failed_attempts is None else self.failed_attempts


@dataclass(frozen=True, slots=True)
class _SkyLLMResponse:
    text: str


class _RuntimeLLMPool:
    """Adapt AlphaApollo's configured Runtime call to SkyDiscover's LLMPool seam."""

    def __init__(self, call: Callable[..., object]) -> None:
        self._call = call

    async def generate(
        self,
        system_message: str,
        messages: list[Mapping[str, object]],
        **kwargs: object,
    ) -> _SkyLLMResponse:
        if not messages:
            raise ValueError("AdaEvolve paradigm generation requires a user message")
        prompt = messages[-1].get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("AdaEvolve paradigm user prompt must be non-empty")
        response = self._call(
            system=system_message,
            prompt=prompt,
            response_format=kwargs.get("response_format"),
        )
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("AlphaApollo auxiliary generation returned non-text content")
        return _SkyLLMResponse(text=content)


class MathMemorySession(WorkflowMemorySession):
    """Run one isolated official search database per Workflow input branch."""

    def __init__(
        self,
        config: MemoryConfig,
        *,
        workflow_name: str,
        run_id: str,
        journal_path: Path,
        environment_factory: Callable[[AgentTask], object],
        runtime: object,
        evaluator_timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        settings = _validated_math_memory_settings(config, workflow_name=workflow_name)
        self.search_name = settings.search_name
        options = settings.options
        self.candidate_budget = int(options.get("candidate_budget", 10))
        self.num_context_programs = int(options.get("num_context_programs", 4))
        self.random_seed = int(options.get("random_seed", 0))
        self.retry_times = int(options.get("retry_times", 3))
        self.max_context_chars = int(options.get("max_context_chars", 400_000))
        self.database_options = settings.database_options
        self.initial_program = settings.initial_program
        self.initial_program_path = settings.initial_program_path
        self.initial_program_sha256 = hashlib.sha256(
            self.initial_program.encode("utf-8")
        ).hexdigest()
        checkpoint_config = {
            "workflow_name": workflow_name,
            "search_name": self.search_name,
            "candidate_budget": self.candidate_budget,
            "num_context_programs": self.num_context_programs,
            "random_seed": self.random_seed,
            "retry_times": self.retry_times,
            "max_context_chars": self.max_context_chars,
            "database": self.database_options,
            "initial_program_sha256": self.initial_program_sha256,
        }
        self.checkpoint_config_sha256 = hashlib.sha256(
            json.dumps(
                checkpoint_config,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self._environment_factory = environment_factory
        self._runtime = runtime
        self._evaluator_timeout_s = evaluator_timeout_s
        self._prompt_builder = _load_skydiscover_prompt_builder(
            self.search_name,
            self.database_options,
            num_context_programs=self.num_context_programs,
            evaluator_timeout_s=self._evaluator_timeout_s,
        )
        self._states: dict[tuple[str, int], _SearchState] = {}
        self._search_lock = threading.RLock()
        super().__init__(
            config,
            workflow_name=workflow_name,
            run_id=run_id,
            journal_path=journal_path,
            adapter=MathMemoryAdapter(cross_run=config.cross_run),
        )

    def render_context(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        step_id: str,
        prompt: str,
    ) -> str:
        """Render one official-controller attempt, reusing its sample on retries."""

        del prompt  # Search selection is reward/population based, not semantic similarity.
        with self._search_lock:
            state = self._state(workflow_input, branch_index)
            if state.pending_recovered and state.recovered_pending_step_id != step_id:
                raise RuntimeError(
                    "MathMemory checkpoint pending selection does not match "
                    "the configured Workflow cursor"
                )
            if state.evaluations >= self.candidate_budget:
                raise RuntimeError(
                    f"MathMemory candidate budget of {self.candidate_budget} is exhausted"
                )
            if state.pending is None:
                if self.search_name == "adaevolve":
                    self._ensure_ada_islands_seeded(state)
                    if state.pending_attempts == 0:
                        self._generate_ada_paradigms_if_needed(
                            workflow_input,
                            branch_index=branch_index,
                            state=state,
                        )
                sampled_parent, sampled_contexts = self._with_state_random(
                    state,
                    lambda: state.database.sample(  # type: ignore[attr-defined]
                        num_context_programs=self.num_context_programs
                    ),
                )
                parent_label, parent = _normalize_parent(sampled_parent)
                contexts = _normalize_contexts(sampled_contexts)
                paradigm: Mapping[str, object] | None = None
                siblings: tuple[object, ...] = ()
                sampling_mode = _optional_text(getattr(state.database, "_last_sampling_mode", None))

                if self.search_name == "adaevolve":
                    paradigm = self._ada_paradigm(state.database)
                    if paradigm:
                        best = state.database.get_best_program()  # type: ignore[attr-defined]
                        if best is not None:
                            parent = best
                    get_children = getattr(state.database, "get_children", None)
                    if callable(get_children):
                        sibling_limit = int(self.database_options.get("sibling_context_limit", 5))
                        siblings = tuple(get_children(parent.id, limit=sibling_limit))

                state.pending = _SampledContext(
                    parent_id=parent.id,
                    parent_label=parent_label,
                    context_info=tuple(
                        (label, program.id)
                        for label, programs_ in contexts
                        for program in programs_
                    ),
                    paradigm=paradigm,
                    sibling_ids=tuple(program.id for program in siblings),
                    sampling_mode=sampling_mode,
                )

            rendered = self._build_official_prompt(state)
            if len(rendered) > self.max_context_chars:
                raise RuntimeError(
                    f"MathMemory context is {len(rendered)} characters, exceeding the "
                    f"configured cap of {self.max_context_chars}"
                )
            if state.pending.paradigm and not state.pending_recovered:
                use_paradigm = getattr(state.database, "use_paradigm", None)
                if callable(use_paradigm):
                    use_paradigm()
            if state.pending_recovered:
                state.pending_recovered = False
                state.recovered_pending_step_id = None
            else:
                self._save_database(state, state.evaluations)
                self._journal_selection(
                    workflow_input,
                    branch_index=branch_index,
                    step_id=step_id,
                    state=state,
                )
            return rendered

    def task_metadata(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        step_id: str,
    ) -> Mapping[str, object]:
        del step_id
        with self._search_lock:
            state = self._state(workflow_input, branch_index)
            if state.pending is None or state.pending.parent_id is None:
                raise RuntimeError("MathMemory has no selected parent for diff projection")
            parent = _programs(state.database).get(state.pending.parent_id)
            if parent is None:
                raise RuntimeError("MathMemory selected parent is absent from the database")
            return {
                "math_mutation_projection": {
                    "mode": "search_replace",
                    "parent_program_id": parent.id,
                    "parent_candidate_id": self._candidate_id_for_program(state, parent.id),
                    "parent_solution": parent.solution,
                    "max_solution_length": SKYDISCOVER_MAX_SOLUTION_LENGTH,
                    "logical_iteration": state.logical_iteration,
                    "attempt_number": state.pending_attempts + 1,
                }
            }

    def observe_output(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        step_id: str,
        output: object,
        adapter: object | None = None,
    ) -> str | None:
        """Bind one canonical evaluated solution to its search-program record."""

        if adapter is not None:
            raise ValueError("MathMemory does not accept a per-write adapter override")
        if not isinstance(output, AgentResult):
            raise TypeError("MathMemory observes only AgentResult candidates")
        with self._search_lock:
            state = self._state(workflow_input, branch_index)
            if state.pending is None:
                raise RuntimeError("MathMemory observed a candidate without a sampled context")
            if state.evaluations >= self.candidate_budget:
                raise RuntimeError(
                    f"MathMemory candidate budget of {self.candidate_budget} is exhausted"
                )
            assert state.results is not None
            assert state.rewards is not None
            if output.task_id in state.results:
                raise RuntimeError(f"duplicate Math candidate id {output.task_id!r}")

            canonical_output = _canonical_candidate_result(output)
            entry_id = super().observe_output(
                workflow_input,
                branch_index=branch_index,
                step_id=step_id,
                output=canonical_output,
            )
            reward, metrics, valid, error = _candidate_evidence(canonical_output)
            candidate_index = state.evaluations
            logical_iteration = state.logical_iteration
            attempt_number = state.pending_attempts + 1
            state.evaluations += 1
            state.results[output.task_id] = canonical_output
            state.rewards[output.task_id] = reward
            pending = state.pending
            admitted = False

            if valid:
                parent = _programs(state.database).get(pending.parent_id)
                generation = int(getattr(parent, "generation", -1)) + 1 if parent else 0
                solution = _solution_text(canonical_output.final_text)
                changes = _candidate_changes_summary(canonical_output)
                parent_metrics = dict(getattr(parent, "metrics", {}) or {})
                program = state.program_type(
                    id=output.task_id,
                    solution=solution,
                    language="python",
                    metrics=metrics,
                    iteration_found=logical_iteration,
                    parent_id=pending.parent_id,
                    other_context_ids=[program_id for _label, program_id in pending.context_info],
                    parent_info=(
                        (pending.parent_label, pending.parent_id)
                        if pending.parent_id is not None
                        else None
                    ),
                    context_info=list(pending.context_info),
                    metadata={
                        "alphaapollo_candidate_id": output.task_id,
                        "alphaapollo_step_id": step_id,
                        "changes": changes,
                        "parent_metrics": parent_metrics,
                    },
                    artifacts={
                        "termination_reason": (
                            canonical_output.turns[-1].environment_transition.termination_reason
                        ),
                        "feedback": _observation_text(
                            canonical_output.turns[-1].environment_transition.observation
                        ),
                    },
                    generation=generation,
                )
                self._with_state_random(
                    state,
                    lambda: state.database.add(  # type: ignore[attr-defined]
                        program,
                        iteration=logical_iteration,
                        parent_id=pending.parent_id,
                    ),
                )
                admitted = output.task_id in _programs(state.database)
                assert state.program_sources is not None
                if admitted:
                    state.program_sources[program.id] = output.task_id
                state.last_error = None
            else:
                state.last_error = error
                assert state.failed_attempts is not None
                state.failed_attempts.append(
                    {
                        "solution": canonical_output.final_text,
                        "llm_response": output.final_text,
                        "metrics": metrics,
                        "metadata": {
                            "error": error,
                            "attempt_number": attempt_number,
                        },
                    }
                )

            iteration_finished = (
                valid
                or attempt_number >= self.retry_times
                or state.evaluations >= self.candidate_budget
            )
            if self.search_name == "adaevolve" and iteration_finished:
                end_iteration = getattr(state.database, "end_iteration", None)
                if not callable(end_iteration):
                    raise RuntimeError("pinned AdaEvolve database lacks end_iteration()")
                self._with_state_random(
                    state,
                    lambda: end_iteration(logical_iteration),
                )

            if iteration_finished:
                state.pending = None
                state.pending_attempts = 0
                state.logical_iteration += 1
                state.last_error = None
                assert state.failed_attempts is not None
                state.failed_attempts.clear()
            else:
                state.pending_attempts = attempt_number
                # AdaEvolve's native retry invokes _generate_child again, which
                # re-samples its island. The default controller keeps one sample
                # outside its retry loop.
                if self.search_name == "adaevolve":
                    state.pending = None
            self._save_database(state, candidate_index)
            self._append_journal(
                {
                    "kind": "math_candidate_observed",
                    "input_id": workflow_input.input_id,
                    "branch_index": branch_index,
                    "step_id": step_id,
                    "candidate_index": candidate_index,
                    "logical_iteration": logical_iteration,
                    "attempt_number": attempt_number,
                    "iteration_finished": iteration_finished,
                    "candidate_id": output.task_id,
                    "entry_id": entry_id,
                    "parent_id": pending.parent_id,
                    "parent_candidate_id": self._candidate_id_for_program(state, pending.parent_id),
                    "context_ids": [program_id for _label, program_id in pending.context_info],
                    "context_candidate_ids": [
                        self._candidate_id_for_program(state, program_id)
                        for _label, program_id in pending.context_info
                    ],
                    "reward": reward,
                    "metrics": metrics,
                    "valid": valid,
                    "admitted": admitted,
                    "error": error,
                    "raw_response_sha256": hashlib.sha256(
                        output.final_text.encode("utf-8")
                    ).hexdigest(),
                    "evaluated_solution_sha256": hashlib.sha256(
                        canonical_output.final_text.encode("utf-8")
                    ).hexdigest(),
                    "random_state": _random_state_record(state.random_state),
                    "result": _agent_result_record(canonical_output),
                }
            )
            return entry_id

    def finalize_output(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        output: object,
    ) -> object:
        """Return the best evaluated result when either execution bound ends."""

        if not isinstance(output, AgentResult):
            raise TypeError("MathMemory can finalize only an AgentResult")
        with self._search_lock:
            state = self._state(workflow_input, branch_index)
            if state.pending is not None and (
                state.pending_recovered or state.pending_attempts == 0
            ):
                raise RuntimeError("MathMemory cannot finalize an unobserved selection")
            if state.evaluations == 0:
                raise RuntimeError("MathMemory cannot finalize without an evaluated candidate")
            assert state.results is not None
            assert state.rewards is not None
            if state.finalized_id is None:
                best_program = state.database.get_best_program()  # type: ignore[attr-defined]
                selected_id = (
                    self._candidate_id_for_program(state, best_program.id)
                    if best_program is not None
                    else None
                )
                if selected_id is None:
                    selected_id = max(state.rewards, key=state.rewards.__getitem__)
                state.finalized_id = selected_id
                self._append_journal(
                    {
                        "kind": "math_candidate_selected",
                        "input_id": workflow_input.input_id,
                        "branch_index": branch_index,
                        "candidate_budget": self.candidate_budget,
                        "evaluated_candidates": state.evaluations,
                        "termination_reason": (
                            "candidate_budget"
                            if state.evaluations >= self.candidate_budget
                            else "workflow"
                        ),
                        "candidate_id": selected_id,
                        "reward": state.rewards[selected_id],
                    }
                )
            return state.results[state.finalized_id]

    def is_complete(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> bool:
        """Report when the configured candidate upper bound has been consumed."""

        super().is_complete(workflow_input, branch_index=branch_index)
        with self._search_lock:
            state = self._state(workflow_input, branch_index)
            return state.evaluations >= self.candidate_budget

    def provenance_steps(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> tuple[StepResult, ...]:
        """Expose the canonically evaluated repository seed to the executor."""

        with self._search_lock:
            state = self._state(workflow_input, branch_index)
            candidate_id = state.initial_candidate_id
            if candidate_id is None or state.results is None:
                raise RuntimeError("MathMemory has no canonical initial-program result")
            result = state.results.get(candidate_id)
            if result is None:
                raise RuntimeError(
                    "MathMemory initial-program result is absent from candidate state"
                )
            return (
                StepResult(
                    input_id=workflow_input.input_id,
                    step_id=_INITIAL_PROGRAM_STEP_ID,
                    role=_OPTIMIZER_ROLE_ID,
                    iteration=1,
                    branch_index=branch_index,
                    output=result,
                ),
            )

    def resume_steps(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> tuple[WorkflowResumeStep, ...]:
        """Expose checkpoint-bound configured steps for executor replay."""

        super().resume_steps(workflow_input, branch_index=branch_index)
        with self._search_lock:
            return self._state(workflow_input, branch_index).recovered_steps

    def _state(self, workflow_input: WorkflowInput, branch_index: int) -> _SearchState:
        key = (workflow_input.input_id, branch_index)
        existing = self._states.get(key)
        if existing is not None:
            return existing
        seed_material = (
            f"{self.random_seed}:{self.workflow_name}:{workflow_input.input_id}:{branch_index}"
        )
        derived_seed = int.from_bytes(
            hashlib.sha256(seed_material.encode("utf-8")).digest()[:8],
            "big",
        )
        rng = random.Random(derived_seed)
        checkpoint = (
            self.journal_path.parent
            / "math-memory"
            / hashlib.sha256(self.run_id.encode("utf-8")).hexdigest()[:16]
            / hashlib.sha256(workflow_input.input_id.encode("utf-8")).hexdigest()[:16]
            / f"branch-{branch_index}"
        )
        with _GLOBAL_RANDOM_LOCK:
            process_state = random.getstate()
            random.setstate(rng.getstate())
            try:
                database, program_type = _load_skydiscover_database(
                    self.search_name,
                    self.database_options,
                    checkpoint,
                )
                search_random_state = random.getstate()
            finally:
                random.setstate(process_state)
        state = _SearchState(
            database=database,
            program_type=program_type,
            checkpoint_path=checkpoint,
            random_state=search_random_state,
        )
        events = self._search_events(workflow_input, branch_index=branch_index)
        has_checkpoint_evidence = any(
            isinstance(event.get("kind"), str) and event["kind"].startswith("math_")
            for _line_number, event in events
        )
        if _programs(database) or has_checkpoint_evidence:
            self._restore_search_state(
                workflow_input,
                branch_index=branch_index,
                state=state,
                events=events,
            )
        else:
            self._seed_initial_program(
                workflow_input,
                branch_index=branch_index,
                state=state,
            )
        self._states[key] = state
        return state

    def _restore_search_state(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        state: _SearchState,
        events: Sequence[tuple[int, Mapping[str, object]]],
    ) -> None:
        """Restore one completed-attempt prefix against its saved database."""
        initial_events = [
            (line_number, event)
            for line_number, event in events
            if event.get("kind") == "math_initial_candidate_observed"
        ]
        if not initial_events:
            raise RuntimeError("MathMemory checkpoint has no canonical initial-candidate binding")
        initial_line, initial_event = initial_events[-1]
        if (
            initial_event.get("workflow_name") != self.workflow_name
            or initial_event.get("search_name") != self.search_name
            or initial_event.get("candidate_budget") != self.candidate_budget
            or initial_event.get("checkpoint_config_sha256") != self.checkpoint_config_sha256
            or initial_event.get("workflow_input_sha256") != _workflow_input_sha256(workflow_input)
        ):
            raise RuntimeError("MathMemory checkpoint configuration binding does not match")
        initial_result = _result_from_journal(initial_event, line_number=initial_line)
        initial_id = _required_event_text(
            initial_event,
            "candidate_id",
            line_number=initial_line,
        )
        expected_initial_id = (
            f"{workflow_input.input_id}:branch-{branch_index}:"
            f"initial-program:{self.initial_program_sha256[:16]}"
        )
        if initial_result.task_id != initial_id or initial_id != expected_initial_id:
            raise RuntimeError("MathMemory initial checkpoint identity does not match its result")

        programs = _programs(state.database)
        initial_program = programs.get(initial_id)
        if (
            initial_program is None
            or initial_program.solution.strip() != self.initial_program.strip()
        ):
            raise RuntimeError(
                "MathMemory initial checkpoint does not match the configured initial program"
            )
        initial_reward, initial_metrics, initial_valid, _initial_error = _candidate_evidence(
            initial_result
        )
        if (
            not initial_valid
            or initial_event.get("program_id") != initial_id
            or initial_event.get("source_sha256") != self.initial_program_sha256
            or initial_event.get("reward") != initial_reward
            or initial_event.get("metrics") != initial_metrics
            or initial_event.get("valid") is not True
        ):
            raise RuntimeError("MathMemory checkpoint has invalid initial-candidate evidence")
        initial_metadata = getattr(initial_program, "metadata", None)
        initial_program_metrics = getattr(initial_program, "metrics", None)
        if (
            not isinstance(initial_metadata, Mapping)
            or initial_metadata.get("alphaapollo_candidate_id") != initial_id
            or initial_metadata.get("alphaapollo_initial_program_sha256")
            != self.initial_program_sha256
            or not isinstance(initial_program_metrics, Mapping)
            or dict(initial_program_metrics) != initial_metrics
        ):
            raise RuntimeError(
                "MathMemory initial search program does not match its journal evidence"
            )
        assert state.results is not None
        assert state.rewards is not None
        assert state.program_sources is not None
        assert state.failed_attempts is not None
        state.results[initial_id] = initial_result
        state.rewards[initial_id] = initial_reward
        state.program_sources[initial_id] = initial_id
        state.initial_candidate_id = initial_id
        state.logical_iteration = 1
        state.random_state = _random_state_from_record(
            initial_event.get("random_state"),
            line_number=initial_line,
        )

        recovered: list[WorkflowResumeStep] = []
        step_counts: dict[str, int] = {}
        candidate_position = -1
        candidate_events: list[tuple[int, Mapping[str, object]]] = []
        sampled_events: list[tuple[int, int, Mapping[str, object]]] = []
        for position, (line_number, event) in enumerate(events):
            kind = event.get("kind")
            if kind == "math_candidate_sampled":
                if event.get("search_name") != self.search_name:
                    raise RuntimeError(
                        "MathMemory checkpoint search policy does not match configuration"
                    )
                sampled_events.append((position, line_number, event))
                continue
            if kind != "math_candidate_observed":
                continue
            candidate_events.append((line_number, event))
            candidate_index = _required_event_int(
                event,
                "candidate_index",
                line_number=line_number,
                minimum=0,
            )
            if (
                candidate_index != len(candidate_events) - 1
                or candidate_index >= self.candidate_budget
            ):
                raise RuntimeError("MathMemory checkpoint candidate indices are not contiguous")
            result = _result_from_journal(event, line_number=line_number)
            candidate_id = _required_event_text(
                event,
                "candidate_id",
                line_number=line_number,
            )
            if result.task_id != candidate_id or candidate_id in state.results:
                raise RuntimeError("MathMemory checkpoint contains a duplicate candidate identity")
            step_id = _required_event_text(event, "step_id", line_number=line_number)
            logical_iteration = _required_event_int(
                event,
                "logical_iteration",
                line_number=line_number,
                minimum=1,
            )
            attempt_number = _required_event_int(
                event,
                "attempt_number",
                line_number=line_number,
                minimum=1,
            )
            if (
                logical_iteration != state.logical_iteration
                or attempt_number != state.pending_attempts + 1
                or attempt_number > self.retry_times
            ):
                raise RuntimeError("MathMemory checkpoint candidate lifecycle is not contiguous")
            matching_samples = [
                (sample_line, sample)
                for sample_position, sample_line, sample in sampled_events
                if sample_position < position
                and sample.get("candidate_index") == candidate_index
                and sample.get("logical_iteration") == logical_iteration
                and sample.get("attempt_number") == attempt_number
                and sample.get("step_id") == step_id
            ]
            if not matching_samples:
                raise RuntimeError("MathMemory checkpoint candidate has no sampled-context binding")
            sample_line, sample = matching_samples[-1]
            sampled_context = _sampled_context_from_record(
                sample,
                programs=programs,
                line_number=sample_line,
            )
            if event.get("parent_id") != sampled_context.parent_id or event.get("context_ids") != [
                program_id for _label, program_id in sampled_context.context_info
            ]:
                raise RuntimeError(
                    "MathMemory checkpoint candidate does not match its sampled context"
                )
            reward, metrics, valid, error = _candidate_evidence(result)
            if (
                event.get("reward") != reward
                or event.get("metrics") != metrics
                or event.get("valid") is not valid
                or event.get("error") != error
            ):
                raise RuntimeError(
                    "MathMemory checkpoint evidence does not match its canonical result"
                )
            raw_sha = hashlib.sha256(_raw_model_response(result).encode("utf-8")).hexdigest()
            solution_sha = hashlib.sha256(result.final_text.encode("utf-8")).hexdigest()
            if (
                event.get("raw_response_sha256") != raw_sha
                or event.get("evaluated_solution_sha256") != solution_sha
            ):
                raise RuntimeError("MathMemory checkpoint result digest mismatch")

            admitted = event.get("admitted")
            if not isinstance(admitted, bool) or admitted and not valid:
                raise RuntimeError(
                    f"MathMemory checkpoint line {line_number} has invalid admission evidence"
                )
            state.results[candidate_id] = result
            state.rewards[candidate_id] = reward
            if valid:
                program = programs.get(candidate_id)
                if admitted != (program is not None):
                    raise RuntimeError(
                        "MathMemory checkpoint admission does not match the search database"
                    )
                if program is not None:
                    parent = programs.get(event.get("parent_id"))
                    _validate_recovered_program(
                        program,
                        candidate_id=candidate_id,
                        step_id=step_id,
                        parent_id=event.get("parent_id"),
                        solution=_solution_text(result.final_text),
                        metrics=metrics,
                        changes=_candidate_changes_summary(result),
                        parent_metrics=dict(getattr(parent, "metrics", {}) or {}),
                    )
                    state.program_sources[candidate_id] = candidate_id
                state.last_error = None
            else:
                if candidate_id in programs:
                    raise RuntimeError(
                        "MathMemory invalid checkpoint candidate entered the search database"
                    )
                state.last_error = error
                state.failed_attempts.append(
                    {
                        "solution": result.final_text,
                        "llm_response": _raw_model_response(result),
                        "metrics": metrics,
                        "metadata": {
                            "error": error,
                            "attempt_number": event.get("attempt_number"),
                        },
                    }
                )

            step_counts[step_id] = step_counts.get(step_id, 0) + 1
            recovered.append(
                WorkflowResumeStep(
                    step_id=step_id,
                    iteration=step_counts[step_id],
                    output=result,
                )
            )
            iteration_finished = event.get("iteration_finished")
            expected_iteration_finished = (
                valid
                or attempt_number >= self.retry_times
                or candidate_index + 1 >= self.candidate_budget
            )
            if (
                not isinstance(iteration_finished, bool)
                or iteration_finished is not expected_iteration_finished
            ):
                raise RuntimeError(
                    f"MathMemory checkpoint line {line_number} has invalid iteration_finished"
                )
            state.evaluations = candidate_index + 1
            state.logical_iteration = logical_iteration + int(iteration_finished)
            state.pending_attempts = 0 if iteration_finished else attempt_number
            if iteration_finished:
                state.last_error = None
                state.failed_attempts.clear()
            state.random_state = _random_state_from_record(
                event.get("random_state"),
                line_number=line_number,
            )
            candidate_position = position

        pending_event: tuple[int, Mapping[str, object]] | None = None
        pending_was_journaled = False
        later_samples = [
            (line_number, event)
            for position, line_number, event in sampled_events
            if position > candidate_position
        ]
        if later_samples:
            pending_event = later_samples[-1]
            pending_was_journaled = True
        elif candidate_events:
            last_line, last_candidate = candidate_events[-1]
            if (
                last_candidate.get("iteration_finished") is False
                and self.search_name != "adaevolve"
            ):
                index = last_candidate.get("candidate_index")
                attempt = last_candidate.get("attempt_number")
                matches = [
                    (line_number, event)
                    for _position, line_number, event in sampled_events
                    if event.get("candidate_index") == index
                    and event.get("attempt_number") == attempt
                ]
                if not matches:
                    raise RuntimeError(
                        f"MathMemory checkpoint line {last_line} has no sampled parent binding"
                    )
                pending_event = matches[-1]

        if pending_event is not None:
            pending_line, event = pending_event
            state.pending = _sampled_context_from_record(
                event,
                programs=programs,
                line_number=pending_line,
            )
            if pending_was_journaled:
                pending_index = _required_event_int(
                    event,
                    "candidate_index",
                    line_number=pending_line,
                    minimum=0,
                )
                pending_iteration = _required_event_int(
                    event,
                    "logical_iteration",
                    line_number=pending_line,
                    minimum=1,
                )
                pending_attempt = _required_event_int(
                    event,
                    "attempt_number",
                    line_number=pending_line,
                    minimum=1,
                )
                if (
                    pending_index != state.evaluations
                    or pending_iteration != state.logical_iteration
                    or pending_attempt != state.pending_attempts + 1
                ):
                    raise RuntimeError("MathMemory checkpoint pending selection is not contiguous")
                state.random_state = _random_state_from_record(
                    event.get("random_state"),
                    line_number=pending_line,
                )
                state.pending_recovered = True
                state.recovered_pending_step_id = _required_event_text(
                    event,
                    "step_id",
                    line_number=pending_line,
                )

        if self.search_name == "best_of_n":
            _restore_best_of_n_state(
                state.database,
                events=events,
                programs=programs,
            )
        selected_events = [
            (line_number, event)
            for line_number, event in events
            if event.get("kind") == "math_candidate_selected"
        ]
        if len(selected_events) > 1:
            raise RuntimeError("MathMemory checkpoint contains duplicate final selections")
        if selected_events:
            selected_line, selected_event = selected_events[0]
            selected_id = _required_event_text(
                selected_event,
                "candidate_id",
                line_number=selected_line,
            )
            if (
                selected_id not in state.results
                or selected_event.get("reward") != state.rewards[selected_id]
                or selected_event.get("evaluated_candidates") != state.evaluations
                or selected_event.get("candidate_budget") != self.candidate_budget
                or selected_event.get("termination_reason")
                != (
                    "candidate_budget" if state.evaluations >= self.candidate_budget else "workflow"
                )
            ):
                raise RuntimeError(
                    "MathMemory checkpoint final selection does not match candidate evidence"
                )
            state.finalized_id = selected_id
        for program_id, program in programs.items():
            metadata = getattr(program, "metadata", None)
            candidate_id = (
                metadata.get("alphaapollo_candidate_id") if isinstance(metadata, Mapping) else None
            )
            if candidate_id is None:
                continue
            if not isinstance(candidate_id, str) or candidate_id not in state.results:
                raise RuntimeError(
                    "MathMemory search database contains a candidate without "
                    "canonical journal evidence"
                )
            state.program_sources[program_id] = candidate_id
        state.recovered_steps = tuple(recovered)

    def _search_events(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> tuple[tuple[int, Mapping[str, object]], ...]:
        if not self.journal_path.exists():
            return ()
        try:
            records = read_journal_records(self.journal_path)
        except JournalDecodeError as exc:
            raise RuntimeError(
                f"invalid workflow memory journal at line {exc.line_number}"
            ) from exc
        return tuple(
            (record.line_number, record.value)
            for record in records
            if record.value.get("run_id") == self.run_id
            and record.value.get("input_id") == workflow_input.input_id
            and record.value.get("branch_index") == branch_index
        )

    def _seed_initial_program(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        state: _SearchState,
    ) -> None:
        result = self._evaluate_initial_program(workflow_input, branch_index=branch_index)
        reward, metrics, valid, error = _candidate_evidence(result)
        if not valid:
            raise RuntimeError(
                f"Math initial program failed canonical Environment evaluation: {error}"
            )
        candidate_id = result.task_id
        program = state.program_type(
            id=candidate_id,
            solution=self.initial_program,
            language="python",
            metrics=metrics,
            iteration_found=0,
            metadata={
                "alphaapollo_candidate_id": candidate_id,
                "alphaapollo_initial_program_sha256": self.initial_program_sha256,
            },
            artifacts={
                "feedback": _observation_text(result.turns[-1].environment_transition.observation)
            },
            generation=0,
        )
        self._with_state_random(
            state,
            lambda: state.database.add(program, iteration=0),  # type: ignore[attr-defined]
        )
        state.database.initial_program_id = program.id  # type: ignore[attr-defined]
        state.database.initial_program_score = reward  # type: ignore[attr-defined]
        self._save_database(state, 0)
        assert state.results is not None
        assert state.rewards is not None
        assert state.program_sources is not None
        state.results[candidate_id] = result
        state.rewards[candidate_id] = reward
        state.program_sources[program.id] = candidate_id
        state.initial_candidate_id = candidate_id
        state.logical_iteration = 1
        entry_id = WorkflowMemorySession.observe_output(
            self,
            workflow_input,
            branch_index=branch_index,
            step_id=_INITIAL_PROGRAM_STEP_ID,
            output=result,
        )
        self._append_journal(
            {
                "kind": "math_initial_candidate_observed",
                "workflow_name": self.workflow_name,
                "search_name": self.search_name,
                "candidate_budget": self.candidate_budget,
                "checkpoint_config_sha256": self.checkpoint_config_sha256,
                "workflow_input_sha256": _workflow_input_sha256(workflow_input),
                "input_id": workflow_input.input_id,
                "branch_index": branch_index,
                "candidate_id": candidate_id,
                "entry_id": entry_id,
                "program_id": program.id,
                "source_path": str(self.initial_program_path),
                "source_sha256": self.initial_program_sha256,
                "reward": reward,
                "metrics": metrics,
                "valid": True,
                "random_state": _random_state_record(state.random_state),
                "result": _agent_result_record(result),
            }
        )

    def _evaluate_initial_program(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> AgentResult:
        task_id = (
            f"{workflow_input.input_id}:branch-{branch_index}:"
            f"initial-program:{self.initial_program_sha256[:16]}"
        )
        action = f"<program>\n{self.initial_program}\n</program>"
        task = AgentTask(
            task_id=task_id,
            system=_CIRCLE_PACKING_SYSTEM_PROMPT,
            prompt=workflow_input.problem,
            routing_key=f"{workflow_input.input_id}:{self.workflow_name}:initial-program",
            metadata={
                "actor": "solver",
                "role": _OPTIMIZER_ROLE_ID,
                "workflow_input_id": workflow_input.input_id,
                "workflow_name": self.workflow_name,
                "workflow_step_id": _INITIAL_PROGRAM_STEP_ID,
                "branch_index": branch_index,
                "iteration": 0,
                "environment_user_prompt": workflow_input.problem,
            },
            task_payload=_thaw_json(workflow_input.task_payload),
            branch_id=f"branch-{branch_index}",
            round_index=0,
            sample_id=branch_index,
        )
        environment = self._environment_factory(task)
        try:
            initialization = invoke_environment_init(environment, task, seed=self.random_seed)
            transition = environment.step(action)  # type: ignore[attr-defined]
        finally:
            close = getattr(environment, "close", None)
            if callable(close):
                close()

        request = GenerationRequest(
            request_id=f"{task_id}:0",
            model="repository-initial-program",
            messages=(
                {"role": "system", "content": _CIRCLE_PACKING_SYSTEM_PROMPT},
                {"role": "user", "content": workflow_input.problem},
            ),
            sampling=SamplingOptions(temperature=0.0, max_tokens=1, top_p=1.0),
            group_id=f"initial:{self.initial_program_sha256[:16]}",
            sample_id=branch_index,
            routing_key=task.routing_key,
        )
        response = GenerationResponse(
            request_id=request.request_id,
            group_id=request.group_id,
            sample_id=branch_index,
            content=action,
            finish_reason="repository_seed",
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            backend_metadata={
                "source": "repository_initial_program",
                "source_path": str(self.initial_program_path),
                "source_sha256": self.initial_program_sha256,
            },
        )
        return AgentResult(
            task_id=task_id,
            final_text=action,
            turns=(
                AgentTurn(
                    index=0,
                    generation_request=request,
                    generation_response=response,
                    environment_transition=transition,
                ),
            ),
            termination_reason=str(transition.termination_reason),
            metadata={"source": "repository_initial_program"},
            initial_observation=getattr(initialization, "observation", None),
        )

    def _with_state_random(self, state: _SearchState, operation: Callable[[], Any]) -> Any:
        with _GLOBAL_RANDOM_LOCK:
            process_state = random.getstate()
            random.setstate(state.random_state)
            try:
                return operation()
            finally:
                state.random_state = random.getstate()
                random.setstate(process_state)

    def _build_official_prompt(self, state: _SearchState) -> str:
        if state.pending is None or state.pending.parent_id is None:
            raise RuntimeError("MathMemory cannot build a prompt without a selected parent")
        programs = _programs(state.database)
        parent = programs.get(state.pending.parent_id)
        if parent is None:
            raise RuntimeError("MathMemory selected parent is absent from the database")
        grouped: dict[str, list[object]] = {}
        for label, program_id in state.pending.context_info:
            program = programs.get(program_id)
            if program is not None:
                grouped.setdefault(label, []).append(program)
        parent_value: object = {state.pending.parent_label: parent}

        if self.search_name == "adaevolve":
            siblings = [
                programs[program_id]
                for program_id in state.pending.sibling_ids
                if program_id in programs
            ]
            context = {
                "program_metrics": parent.metrics,
                "other_context_programs": grouped,
                "paradigm": state.pending.paradigm,
                "siblings": siblings,
                "error_context": state.last_error,
            }
        else:
            statistics = getattr(state.database, "get_statistics", None)
            db_stats = statistics() if callable(statistics) else {}
            if not isinstance(db_stats, Mapping):
                db_stats = {}
            context = {
                "program_metrics": parent.metrics,
                "other_context_programs": grouped,
                "previous_programs": db_stats.get("previous_programs", []),
                "db_stats": dict(db_stats),
            }
            assert state.failed_attempts is not None
            if state.failed_attempts:
                context["errors"] = list(state.failed_attempts)

        prompt = self._prompt_builder.build_prompt(parent_value, context)
        if not isinstance(prompt, Mapping):
            raise RuntimeError("SkyDiscover ContextBuilder returned a non-mapping prompt")
        user = prompt.get("user")
        system = prompt.get("system")
        if not isinstance(user, str) or not user.strip():
            raise RuntimeError("SkyDiscover ContextBuilder returned an empty user prompt")
        if system != _CIRCLE_PACKING_SYSTEM_PROMPT:
            raise RuntimeError("SkyDiscover ContextBuilder system prompt drifted from the preset")
        return user

    def _ensure_ada_islands_seeded(self, state: _SearchState) -> None:
        if state.ada_seeded:
            return
        database = state.database
        num_islands = getattr(database, "num_islands", None)
        get_island_size = getattr(database, "get_island_size", None)
        if not isinstance(num_islands, int) or not callable(get_island_size):
            raise RuntimeError("pinned AdaEvolve database lacks island inspection")
        if all(get_island_size(index) > 0 for index in range(num_islands)):
            state.ada_seeded = True
            return
        seed = database.get_best_program()  # type: ignore[attr-defined]
        if seed is None:
            raise RuntimeError("AdaEvolve cannot seed islands without a valid candidate")
        assert state.program_sources is not None
        source_id = self._candidate_id_for_program(state, seed.id)
        for island_index in range(num_islands):
            if get_island_size(island_index) > 0:
                continue
            copy = state.program_type(
                id=str(uuid.uuid4()),
                solution=seed.solution,
                language=seed.language,
                metrics=dict(seed.metrics or {}),
                iteration_found=seed.iteration_found,
                parent_id=None,
                generation=0,
                metadata={"seeded_to_island": island_index},
            )
            self._with_state_random(
                state,
                lambda copy=copy, island_index=island_index: database.add(
                    copy,
                    iteration=0,
                    target_island=island_index,
                ),
            )
            if source_id is not None:
                state.program_sources[copy.id] = source_id
        state.ada_seeded = True

    def _generate_ada_paradigms_if_needed(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        state: _SearchState,
    ) -> None:
        database = state.database
        if not bool(getattr(database, "use_paradigm_breakthrough", False)):
            return
        is_stagnating = getattr(database, "is_paradigm_stagnating", None)
        has_active = getattr(database, "has_active_paradigm", None)
        if not callable(is_stagnating) or not callable(has_active):
            raise RuntimeError("pinned AdaEvolve database lacks paradigm lifecycle methods")
        if not is_stagnating() or has_active():
            return
        auxiliary = getattr(self._runtime, "generate_auxiliary", None)
        if not callable(auxiliary):
            raise RuntimeError(
                "AdaEvolve paradigm breakthrough requires an AlphaApollo Runtime with "
                "generate_auxiliary()"
            )

        paradigm_generator = _load_ada_paradigm_generator()

        call_index = 0

        def call_runtime(
            *,
            system: str,
            prompt: str,
            response_format: object,
        ) -> object:
            nonlocal call_index
            request_id = (
                f"{workflow_input.input_id}:branch-{branch_index}:"
                f"ada-paradigm:iteration-{state.logical_iteration}:call-{call_index}"
            )
            call_index += 1
            record = {
                "kind": "math_ada_paradigm_generation",
                "input_id": workflow_input.input_id,
                "branch_index": branch_index,
                "logical_iteration": state.logical_iteration,
                "request_id": request_id,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            }
            try:
                response = auxiliary(
                    request_id=request_id,
                    system=system,
                    prompt=prompt,
                    response_format=response_format,
                )
            except Exception as exc:
                evidence = (
                    exc.evidence
                    if isinstance(exc, ExternalAuxiliaryError)
                    else {"response": None, "usage": {}, "backend_metadata": {}}
                )
                cause = exc.__cause__ if isinstance(exc, ExternalAuxiliaryError) else exc
                self._append_journal(
                    {
                        **record,
                        **_thaw_json(evidence),
                        "error": {"type": type(cause).__name__, "message": str(exc)},
                    }
                )
                raise  # Preserve the pinned generator's retry policy.
            self._append_journal(
                {
                    **record,
                    "response": getattr(response, "content", None),
                    "usage": _thaw_json(getattr(response, "usage", {})),
                    "backend_metadata": _thaw_json(getattr(response, "backend_metadata", {})),
                }
            )
            return response

        best = database.get_best_program()  # type: ignore[attr-defined]
        if best is None:
            return
        get_score = getattr(database, "get_program_proxy_score", None)
        previous = getattr(database, "get_previously_tried_ideas", None)
        num_paradigms = getattr(database, "get_paradigm_num_to_generate", None)
        set_paradigms = getattr(database, "set_paradigms", None)
        if not all(callable(item) for item in (get_score, previous, num_paradigms, set_paradigms)):
            raise RuntimeError("pinned AdaEvolve database lacks paradigm generation methods")

        generator = paradigm_generator(
            llm_pool=_RuntimeLLMPool(call_runtime),
            system_message=_CIRCLE_PACKING_SYSTEM_PROMPT,
            evaluator_code=_circle_packing_evaluator_code(),
            num_paradigms=num_paradigms(),
            eval_timeout=self._evaluator_timeout_s,
            language="python",
            objective_names=list(self.database_options.get("pareto_objectives", [])),
            higher_is_better=dict(self.database_options.get("higher_is_better", {})),
            fitness_key=self.database_options.get("fitness_key"),
        )
        feedback = None
        if isinstance(getattr(best, "artifacts", None), Mapping):
            value = best.artifacts.get("feedback")
            feedback = value if isinstance(value, str) else None
        paradigms = asyncio.run(
            generator.generate(
                current_program_solution=best.solution,
                current_best_score=get_score(best),
                previously_tried_ideas=previous(),
                evaluator_feedback=feedback,
            )
        )
        if paradigms:
            set_paradigms(paradigms)
            self._save_database(state, state.evaluations)
        self._append_journal(
            {
                "kind": "math_ada_paradigms_set",
                "input_id": workflow_input.input_id,
                "branch_index": branch_index,
                "logical_iteration": state.logical_iteration,
                "paradigms": paradigms,
            }
        )

    @staticmethod
    def _ada_paradigm(database: object) -> Mapping[str, object] | None:
        if not bool(getattr(database, "use_paradigm_breakthrough", False)):
            return None
        getter = getattr(database, "get_current_paradigm", None)
        if not callable(getter):
            raise RuntimeError("pinned AdaEvolve database lacks get_current_paradigm()")
        value = getter()
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise RuntimeError("AdaEvolve active paradigm must be a mapping")
        return value

    @staticmethod
    def _candidate_id_for_program(state: _SearchState, program_id: str) -> str | None:
        assert state.program_sources is not None
        assert state.results is not None
        direct = state.program_sources.get(program_id)
        if direct in state.results:
            return direct
        programs = _programs(state.database)
        seen: set[str] = set()
        cursor = programs.get(program_id)
        while cursor is not None and cursor.id not in seen:
            seen.add(cursor.id)
            direct = state.program_sources.get(cursor.id)
            if direct in state.results:
                return direct
            cursor = programs.get(getattr(cursor, "parent_id", None))
        if program_id in programs:
            solution = programs[program_id].solution
            for candidate_id, result in state.results.items():
                if _solution_text(result.final_text) == solution:
                    return candidate_id
        return None

    @staticmethod
    def _save_database(state: _SearchState, iteration: int) -> None:
        save = getattr(state.database, "save", None)
        if not callable(save):
            raise RuntimeError("pinned search database lacks save()")
        save(path=str(state.checkpoint_path), iteration=iteration)

    def _journal_selection(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        step_id: str,
        state: _SearchState,
    ) -> None:
        assert state.pending is not None
        self._append_journal(
            {
                "kind": "math_candidate_sampled",
                "input_id": workflow_input.input_id,
                "branch_index": branch_index,
                "step_id": step_id,
                "candidate_index": state.evaluations,
                "logical_iteration": state.logical_iteration,
                "attempt_number": state.pending_attempts + 1,
                "selection_reused": state.pending_attempts > 0 and self.search_name != "adaevolve",
                "search_name": self.search_name,
                "parent_id": state.pending.parent_id,
                "parent_candidate_id": (
                    self._candidate_id_for_program(state, state.pending.parent_id)
                    if state.pending.parent_id is not None
                    else None
                ),
                "parent_label": state.pending.parent_label,
                "context": [
                    {
                        "label": label,
                        "program_id": program_id,
                        "candidate_id": self._candidate_id_for_program(state, program_id),
                    }
                    for label, program_id in state.pending.context_info
                ],
                "sibling_ids": list(state.pending.sibling_ids),
                "sibling_candidate_ids": [
                    self._candidate_id_for_program(state, program_id)
                    for program_id in state.pending.sibling_ids
                ],
                "sampling_mode": state.pending.sampling_mode,
                "paradigm": _thaw_json(state.pending.paradigm),
                "random_state": _random_state_record(state.random_state),
            }
        )


def _validated_math_memory_settings(
    config: MemoryConfig,
    *,
    workflow_name: str,
) -> _MathMemorySettings:
    if config.adapter != "math":
        raise ValueError("MathMemory requires memory.adapter='math'")
    if config.cross_run:
        raise ValueError(
            "MathMemory does not support memory.cross_run=true; set memory.cross_run=false. "
            "Same-run checkpoints, resume, persistent evidence writes, and scratchpads "
            "remain supported."
        )
    search_name = math_search_name(workflow_name)
    options = _validated_options(config.options)
    database_options = options["database"]
    if search_name == "adaevolve":
        ada_attempts = (
            1 + int(database_options.get("max_error_retries", 2))
            if bool(database_options.get("enable_error_retry", True))
            else 1
        )
        if options.get("retry_times", 3) != ada_attempts:
            raise ValueError(
                "memory.options.retry_times must equal AdaEvolve's native total "
                f"attempt count ({ada_attempts})"
            )
    initial_program_path = Path(options["initial_program_path"])
    try:
        initial_program = initial_program_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"could not read Math initial program {initial_program_path}: {exc}"
        ) from exc
    if not initial_program.strip():
        raise ValueError("Math initial program must be non-empty")
    return _MathMemorySettings(
        search_name=search_name,
        options=options,
        database_options=database_options,
        initial_program_path=initial_program_path,
        initial_program=initial_program,
    )


def _validated_options(value: Mapping[str, object]) -> dict[str, Any]:
    options = _thaw_json(value)
    unknown = sorted(set(options) - _ROOT_OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown MathMemory options: {unknown}")
    for key, default, minimum, maximum in (
        ("candidate_budget", 10, 1, 1_000),
        ("num_context_programs", 4, 0, 64),
        ("max_context_chars", 400_000, 1_000, 2_000_000),
        ("retry_times", 3, 1, 10),
    ):
        item = options.get(key, default)
        if isinstance(item, bool) or not isinstance(item, int) or not minimum <= item <= maximum:
            raise ValueError(f"memory.options.{key} must be an int in [{minimum}, {maximum}]")
    seed = options.get("random_seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("memory.options.random_seed must be an int")
    database = options.get("database", {})
    if not isinstance(database, Mapping):
        raise ValueError("memory.options.database must be a mapping")
    options["database"] = dict(database)
    initial_program_path = options.get("initial_program_path")
    if not isinstance(initial_program_path, str) or not initial_program_path.strip():
        raise ValueError("memory.options.initial_program_path must be a non-empty path")
    return options


def _load_skydiscover_database(
    search_name: str,
    options: Mapping[str, object],
    checkpoint_path: Path,
) -> tuple[object, type]:
    config, database_type, program_type = _validated_skydiscover_database_config(
        search_name,
        options,
        checkpoint_path,
    )
    load_path = getattr(config, "db_path", None)
    construction_config = replace(config, db_path=None)
    database = database_type(search_name, construction_config)
    construction_config.db_path = load_path  # type: ignore[attr-defined]
    if load_path is not None and checkpoint_path.exists():
        database.load(load_path)
    return database, program_type


def _validated_skydiscover_database_config(
    search_name: str,
    options: Mapping[str, object],
    checkpoint_path: Path,
) -> tuple[object, type, type]:
    try:
        from skydiscover.config import (
            AdaEvolveDatabaseConfig,
            BeamSearchDatabaseConfig,
            BestOfNDatabaseConfig,
            DatabaseConfig,
            OpenEvolveNativeDatabaseConfig,
        )
        from skydiscover.search.adaevolve.database import AdaEvolveDatabase
        from skydiscover.search.base_database import Program
        from skydiscover.search.beam_search.database import BeamSearchDatabase
        from skydiscover.search.best_of_n.database import BestOfNDatabase
        from skydiscover.search.openevolve_native.database import OpenEvolveNativeDatabase
        from skydiscover.search.topk.database import TopKDatabase
    except ImportError as exc:
        raise RuntimeError(
            "MathMemory requires the pinned SkyDiscover extra; install "
            "AlphaApollo with `pip install -e '.[math-evolve]'`"
        ) from exc

    implementations = {
        "topk": (DatabaseConfig, TopKDatabase),
        "best_of_n": (BestOfNDatabaseConfig, BestOfNDatabase),
        "beam_search": (BeamSearchDatabaseConfig, BeamSearchDatabase),
        "openevolve_native": (
            OpenEvolveNativeDatabaseConfig,
            OpenEvolveNativeDatabase,
        ),
        "adaevolve": (AdaEvolveDatabaseConfig, AdaEvolveDatabase),
    }
    config_type, database_type = implementations[search_name]
    allowed = {item.name for item in fields(config_type)} - {"db_path", "log_prompts"}
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise ValueError(f"unknown {search_name} database options: {unknown}")
    config = config_type(
        db_path=str(checkpoint_path),
        log_prompts=True,
        **dict(options),
    )
    return config, database_type, Program


def _load_skydiscover_prompt_builder(
    search_name: str,
    options: Mapping[str, object],
    *,
    num_context_programs: int,
    evaluator_timeout_s: float,
) -> object:
    try:
        from skydiscover.config import Config
        from skydiscover.context_builder.adaevolve import AdaEvolveContextBuilder
        from skydiscover.context_builder.default import DefaultContextBuilder
    except ImportError as exc:
        raise RuntimeError(
            "MathMemory requires the pinned SkyDiscover ContextBuilder implementation"
        ) from exc
    config = Config.from_dict(
        {
            "language": "python",
            "diff_based_generation": True,
            "max_solution_length": SKYDISCOVER_MAX_SOLUTION_LENGTH,
            "prompt": {"system_message": _CIRCLE_PACKING_SYSTEM_PROMPT},
            "search": {
                "type": search_name,
                "num_context_programs": num_context_programs,
                "database": dict(options),
            },
            "evaluator": {"timeout": evaluator_timeout_s},
        }
    )
    builder_type = AdaEvolveContextBuilder if search_name == "adaevolve" else DefaultContextBuilder
    return builder_type(config)


def _load_ada_paradigm_generator() -> type:
    try:
        from skydiscover.search.adaevolve.paradigm import ParadigmGenerator
    except ImportError as exc:
        raise RuntimeError(
            "AdaEvolve paradigm generation requires the pinned SkyDiscover extra"
        ) from exc

    class EvaluatorTimeoutParadigmGenerator(ParadigmGenerator):
        def _build_techniques_section(self) -> str:
            # SkyDiscover dc10ece emits this token from a non-f-string. Repair
            # only its owned guidance, preserving tokens in candidate code/history.
            return (
                super()
                ._build_techniques_section()
                .replace("{self.eval_timeout}", f"{self.eval_timeout:g}")
            )

    return EvaluatorTimeoutParadigmGenerator


def _circle_packing_evaluator_code() -> str:
    from alphaapollo.common.environment.circle_packing import evaluation

    return inspect.getsource(evaluation)


def _programs(database: object) -> dict[str, Any]:
    value = getattr(database, "programs", None)
    if not isinstance(value, dict):
        raise RuntimeError("pinned search database must expose a programs dict")
    return value


def _validate_recovered_program(
    program: object,
    *,
    candidate_id: str,
    step_id: str,
    parent_id: object,
    solution: str,
    metrics: Mapping[str, object],
    changes: str,
    parent_metrics: Mapping[str, object],
) -> None:
    metadata = getattr(program, "metadata", None)
    program_metrics = getattr(program, "metrics", None)
    if (
        getattr(program, "id", None) != candidate_id
        or getattr(program, "solution", None) != solution
        or getattr(program, "parent_id", None) != parent_id
        or not isinstance(program_metrics, Mapping)
        or dict(program_metrics) != dict(metrics)
        or not isinstance(metadata, Mapping)
        or metadata.get("alphaapollo_candidate_id") != candidate_id
        or metadata.get("alphaapollo_step_id") != step_id
        or metadata.get("changes") != changes
        or metadata.get("parent_metrics") != dict(parent_metrics)
    ):
        raise RuntimeError(
            "MathMemory search program does not match its canonical journal evidence"
        )


def _restore_best_of_n_state(
    database: object,
    *,
    events: Sequence[tuple[int, Mapping[str, object]]],
    programs: Mapping[str, object],
) -> None:
    """Replay the two native counters that BestOfN does not persist itself."""

    n = getattr(database, "n", None)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise RuntimeError("pinned BestOfN database has an invalid reuse bound")
    current_parent_id: str | None = None
    parent_iteration_count = 0
    for line_number, event in events:
        kind = event.get("kind")
        if kind == "math_candidate_sampled":
            parent_id = _required_event_text(
                event,
                "parent_id",
                line_number=line_number,
            )
            if (
                current_parent_id is None
                or parent_iteration_count >= n
                or current_parent_id not in programs
            ):
                current_parent_id = parent_id
                parent_iteration_count = 0
            elif parent_id != current_parent_id:
                raise RuntimeError(
                    "MathMemory BestOfN checkpoint changed parent before its reuse bound"
                )
        elif kind == "math_candidate_observed" and event.get("valid") is True:
            if current_parent_id is None:
                raise RuntimeError(
                    "MathMemory BestOfN checkpoint observed a candidate before selection"
                )
            parent_iteration_count += 1
    database.current_parent_id = current_parent_id  # type: ignore[attr-defined]
    database.parent_iteration_count = parent_iteration_count  # type: ignore[attr-defined]


def _normalize_parent(value: object) -> tuple[str, Any]:
    if isinstance(value, Mapping):
        if len(value) != 1:
            raise RuntimeError(f"search sample returned {len(value)} parents; expected one")
        label, parent = next(iter(value.items()))
        if not isinstance(label, str):
            raise RuntimeError("search parent label must be a string")
    else:
        label, parent = "", value
    if not isinstance(getattr(parent, "id", None), str):
        raise RuntimeError("search parent must expose a string id")
    return label, parent


def _normalize_contexts(value: object) -> tuple[tuple[str, tuple[Any, ...]], ...]:
    if isinstance(value, Mapping):
        groups = value.items()
    elif isinstance(value, (list, tuple)):
        groups = (("", value),)
    else:
        raise RuntimeError("search context must be a sequence or labeled mapping")
    normalized: list[tuple[str, tuple[Any, ...]]] = []
    for label, programs in groups:
        if not isinstance(label, str):
            raise RuntimeError("search context label must be a string")
        if not isinstance(programs, (list, tuple)):
            raise RuntimeError("search context group must be a sequence")
        materialized = tuple(programs)
        if any(not isinstance(getattr(program, "id", None), str) for program in materialized):
            raise RuntimeError("search context programs must expose string ids")
        normalized.append((label, materialized))
    return tuple(normalized)


def _candidate_evidence(
    output: AgentResult,
) -> tuple[float, dict[str, object], bool, str | None]:
    if not output.turns:
        raise RuntimeError("Math candidate lacks Environment trajectory evidence")
    reward = math.fsum(turn.environment_transition.reward for turn in output.turns)
    transition = output.turns[-1].environment_transition
    metrics: dict[str, object] = {
        key: value
        for key, value in transition.metadata.items()
        if isinstance(key, str)
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    }
    metrics["combined_score"] = reward
    valid = bool(
        transition.done
        and transition.success is True
        and transition.response_format_valid
        and transition.env_action_valid
    )
    error = None
    if not valid:
        error = f"{transition.termination_reason}: {_observation_text(transition.observation)}"
    return reward, metrics, valid, error


def _canonical_candidate_result(output: AgentResult) -> AgentResult:
    """Expose the Environment-evaluated child while retaining the raw response turn."""

    if not output.turns:
        return output
    transition = output.turns[-1].environment_transition
    action = getattr(transition, "executed_action", None)
    if not isinstance(action, str) or not action.strip():
        return output
    if action == output.final_text:
        return output
    metadata = dict(output.metadata)
    metadata.update(
        {
            "raw_model_response_sha256": hashlib.sha256(
                output.final_text.encode("utf-8")
            ).hexdigest(),
            "final_text_projection": "environment_executed_action",
        }
    )
    return replace(output, final_text=action, metadata=metadata)


def _agent_result_record(result: AgentResult) -> dict[str, object]:
    """Serialize the stable typed trajectory without executable object payloads."""

    value = _json_record(result, where="AgentResult")
    if not isinstance(value, Mapping):
        raise TypeError("AgentResult snapshot must be a mapping")
    return {"version": 1, "value": value}


def _result_from_journal(
    event: Mapping[str, object],
    *,
    line_number: int,
) -> AgentResult:
    try:
        snapshot = _required_mapping(event.get("result"), where="result")
        if snapshot.get("version") != 1:
            raise ValueError("unsupported result snapshot version")
        result_values = dict(_required_mapping(snapshot.get("value"), where="result.value"))
        turn_values = result_values.pop("turns")
        if isinstance(turn_values, (str, bytes)) or not isinstance(turn_values, Sequence):
            raise TypeError("result turns must be a sequence")
        turns: list[AgentTurn] = []
        for turn_value in turn_values:
            turn_fields = dict(_required_mapping(turn_value, where="result.turn"))
            request_fields = dict(
                _required_mapping(
                    turn_fields.pop("generation_request"),
                    where="result.turn.generation_request",
                )
            )
            messages = request_fields.get("messages")
            tools = request_fields.get("tools", ())
            if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
                raise TypeError("generation request messages must be a sequence")
            if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
                raise TypeError("generation request tools must be a sequence")
            request_fields["messages"] = tuple(messages)
            request_fields["tools"] = tuple(tools)
            request_fields["sampling"] = SamplingOptions(
                **dict(
                    _required_mapping(
                        request_fields["sampling"],
                        where="result.turn.generation_request.sampling",
                    )
                )
            )
            response_fields = dict(
                _required_mapping(
                    turn_fields.pop("generation_response"),
                    where="result.turn.generation_response",
                )
            )
            response_fields["tool_calls"] = tuple(
                ToolCall(**dict(_required_mapping(item, where="generation tool call")))
                for item in response_fields.get("tool_calls", ())
            )
            provenance = response_fields.get("provenance")
            if provenance is not None:
                response_fields["provenance"] = Provenance(
                    **dict(
                        _required_mapping(
                            provenance,
                            where="generation provenance",
                        )
                    )
                )
            request = GenerationRequest(**request_fields)
            response = GenerationResponse(**response_fields)
            if response.request_id != request.request_id:
                raise ValueError("generation response identity does not match its request")
            transition = EnvironmentTransition(
                **dict(
                    _required_mapping(
                        turn_fields.pop("environment_transition"),
                        where="result.turn.environment_transition",
                    )
                )
            )
            turns.append(
                AgentTurn(
                    generation_request=request,
                    generation_response=response,
                    environment_transition=transition,
                    **turn_fields,
                )
            )
        result_values.pop("output_truncated", None)
        return AgentResult(turns=tuple(turns), **result_values)
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"MathMemory checkpoint line {line_number} has an invalid result snapshot"
        ) from exc


def _sampled_context_from_record(
    event: Mapping[str, object],
    *,
    programs: Mapping[str, object],
    line_number: int,
) -> _SampledContext:
    parent_id = _required_event_text(event, "parent_id", line_number=line_number)
    if parent_id not in programs:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} selects a missing parent")
    context_value = event.get("context")
    if isinstance(context_value, (str, bytes)) or not isinstance(context_value, Sequence):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid context bindings")
    context_info: list[tuple[str, str]] = []
    for value in context_value:
        item = _required_mapping(value, where="sampled context")
        label = _required_record_string(item, "label")
        program_id = _required_record_text(item, "program_id")
        if program_id not in programs:
            raise RuntimeError(
                f"MathMemory checkpoint line {line_number} references missing context"
            )
        context_info.append((label, program_id))
    sibling_value = event.get("sibling_ids", ())
    if isinstance(sibling_value, (str, bytes)) or not isinstance(sibling_value, Sequence):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid sibling bindings")
    sibling_ids = tuple(sibling_value)
    if any(not isinstance(item, str) or item not in programs for item in sibling_ids):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} references a missing sibling")
    paradigm = event.get("paradigm")
    if paradigm is not None and not isinstance(paradigm, Mapping):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid paradigm")
    return _SampledContext(
        parent_id=parent_id,
        parent_label=_required_event_string(
            event,
            "parent_label",
            line_number=line_number,
        ),
        context_info=tuple(context_info),
        paradigm=None if paradigm is None else dict(paradigm),
        sibling_ids=sibling_ids,
        sampling_mode=_optional_record_text(event, "sampling_mode"),
    )


def _raw_model_response(result: AgentResult) -> str:
    if result.turns:
        content = getattr(result.turns[-1].generation_response, "content", None)
        if isinstance(content, str):
            return content
    return result.final_text


def _random_state_record(value: object) -> object:
    return _json_record(value, where="random state")


def _workflow_input_sha256(workflow_input: WorkflowInput) -> str:
    value = _json_record(workflow_input, where="WorkflowInput")
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _random_state_from_record(value: object, *, line_number: int) -> object:
    def tuples(item: object) -> object:
        if isinstance(item, list):
            return tuple(tuples(child) for child in item)
        return item

    state = tuples(value)
    try:
        probe = random.Random()
        probe.setstate(state)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"MathMemory checkpoint line {line_number} has invalid random state"
        ) from exc
    return state


def _json_record(value: object, *, where: str) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} contains a non-finite float")
        return value
    renderer = getattr(value, "to_dict", None)
    if callable(renderer):
        return _json_record(renderer(), where=where)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _json_record(
                getattr(value, item.name),
                where=f"{where}.{item.name}",
            )
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{where} mapping keys must be strings")
        return {key: _json_record(item, where=f"{where}.{key}") for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_record(item, where=where) for item in value]
    raise TypeError(f"{where} contains unsupported {type(value).__name__}")


def _required_mapping(value: object, *, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{where} must be a string-keyed mapping")
    return value


def _required_record_text(
    record: Mapping[str, object],
    name: str,
) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _required_record_string(
    record: Mapping[str, object],
    name: str,
) -> str:
    value = record.get(name)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _optional_record_text(
    record: Mapping[str, object],
    name: str,
) -> str | None:
    value = record.get(name)
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value


def _required_event_text(
    event: Mapping[str, object],
    name: str,
    *,
    line_number: int,
) -> str:
    try:
        return _required_record_text(event, name)
    except TypeError as exc:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid {name}") from exc


def _required_event_string(
    event: Mapping[str, object],
    name: str,
    *,
    line_number: int,
) -> str:
    try:
        return _required_record_string(event, name)
    except TypeError as exc:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid {name}") from exc


def _required_event_int(
    event: Mapping[str, object],
    name: str,
    *,
    line_number: int,
    minimum: int,
) -> int:
    value = event.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid {name}")
    return value


def _solution_text(value: str) -> str:
    matches = _PROGRAM_BLOCK.findall(value)
    if len(matches) == 1 and matches[0].strip():
        return matches[0].strip()
    return value.strip()


def _observation_text(value: object) -> str:
    if isinstance(value, str):
        return value[:8_000]
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)[:8_000]


def _candidate_changes_summary(output: AgentResult) -> str:
    if not output.turns:
        return "Unknown changes"
    value = output.turns[-1].environment_transition.metadata.get("math_changes_summary")
    return value if isinstance(value, str) and value.strip() else "Unknown changes"


def _scalar_metadata(value: Mapping[str, object]) -> dict[str, object]:
    return {
        key: item
        for key, item in value.items()
        if isinstance(key, str)
        and (
            item is None
            or isinstance(item, (bool, int, str))
            or (isinstance(item, float) and math.isfinite(item))
        )
    }


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = [
    "MathMemoryAdapter",
    "MathMemorySession",
    "SKYDISCOVER_COMMIT",
    "SKYDISCOVER_MAX_SOLUTION_LENGTH",
    "math_search_name",
]
