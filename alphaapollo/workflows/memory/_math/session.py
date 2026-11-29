"""MathMemorySession: Workflow memory session binding SkyDiscover search populations."""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.domains.math.circle_packing import DEFAULT_TIMEOUT_SECONDS
from alphaapollo.reasoning.agents import AgentResult, AgentTask
from alphaapollo.reasoning.search.population import CandidatePopulation, _programs
from alphaapollo.records.workflow.models import StepResult, WorkflowInput, WorkflowResumeStep
from alphaapollo.workflows.config import MemoryConfig
from alphaapollo.workflows.memory import WorkflowMemorySession
from alphaapollo.workflows.memory._math.adapter import MathMemoryAdapter
from alphaapollo.workflows.memory._math.evidence import _candidate_id_for_program
from alphaapollo.workflows.memory._math.journal import (
    _read_branch_events,
    _save_database,
    _selection_event,
)
from alphaapollo.workflows.memory._math.lifecycle import (
    _finalize_branch_state,
    _observe_candidate,
    _task_metadata_for_state,
)
from alphaapollo.workflows.memory._math.paradigms import _generate_ada_paradigms_if_needed
from alphaapollo.workflows.memory._math.restore import _restore_search_state
from alphaapollo.workflows.memory._math.seeding import (
    _create_branch_state,
    _evaluate_initial_program,
    _seed_initial_program,
)
from alphaapollo.workflows.memory._math.settings import (
    _CIRCLE_PACKING_SYSTEM_PROMPT,
    _INITIAL_PROGRAM_STEP_ID,
    _OPTIMIZER_ROLE_ID,
    _build_session_config,
    _facade_override,
    _load_skydiscover_prompt_builder,
    _SearchState,
)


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
        cfg = _build_session_config(config, workflow_name=workflow_name)
        self._session_config = cfg
        self.search_name = cfg.search_name
        self.candidate_budget = cfg.candidate_budget
        self.num_context_programs = cfg.num_context_programs
        self.random_seed = cfg.random_seed
        self.retry_times = cfg.retry_times
        self.max_context_chars = cfg.max_context_chars
        self.database_options = cfg.database_options
        self.initial_program = cfg.initial_program
        self.initial_program_path = cfg.initial_program_path
        self.initial_program_sha256 = cfg.initial_program_sha256
        self.checkpoint_config_sha256 = cfg.checkpoint_config_sha256
        self._environment_factory = environment_factory
        self._runtime = runtime
        self._evaluator_timeout_s = evaluator_timeout_s
        load_prompt_builder = _facade_override(
            "_load_skydiscover_prompt_builder",
            _load_skydiscover_prompt_builder,
        )
        self._prompt_builder = load_prompt_builder(
            self.search_name,
            self.database_options,
            num_context_programs=self.num_context_programs,
            evaluator_timeout_s=self._evaluator_timeout_s,
        )
        self._population = CandidatePopulation(
            search_name=self.search_name,
            num_context_programs=self.num_context_programs,
            database_options=self.database_options,
            prompt_builder=self._prompt_builder,
            system_message=_CIRCLE_PACKING_SYSTEM_PROMPT,
            retry_times=self.retry_times,
            candidate_budget=self.candidate_budget,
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
                self._population.sample(state)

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
            return _task_metadata_for_state(
                state,
                resolve_candidate_id=self._candidate_id_for_program,
            )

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
            return _observe_candidate(
                self._population,
                state,
                workflow_input=workflow_input,
                branch_index=branch_index,
                step_id=step_id,
                output=output,
                candidate_budget=self.candidate_budget,
                observe_memory=lambda canonical: super(MathMemorySession, self).observe_output(
                    workflow_input,
                    branch_index=branch_index,
                    step_id=step_id,
                    output=canonical,
                ),
                save_database=self._save_database,
                append_journal=self._append_journal,
            )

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
            return _finalize_branch_state(
                state,
                workflow_input=workflow_input,
                branch_index=branch_index,
                candidate_budget=self.candidate_budget,
                resolve_candidate_id=self._candidate_id_for_program,
                append_journal=self._append_journal,
            )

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
        state = _create_branch_state(
            self._session_config,
            journal_path=self.journal_path,
            run_id=self.run_id,
            workflow_input=workflow_input,
            branch_index=branch_index,
        )
        events = self._search_events(workflow_input, branch_index=branch_index)
        has_checkpoint_evidence = any(
            isinstance(event.get("kind"), str) and event["kind"].startswith("math_")
            for _line_number, event in events
        )
        if _programs(state.database) or has_checkpoint_evidence:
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
        _restore_search_state(
            self._session_config,
            workflow_input,
            branch_index=branch_index,
            state=state,
            events=events,
        )

    def _search_events(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> tuple[tuple[int, Mapping[str, object]], ...]:
        return _read_branch_events(
            self.journal_path,
            run_id=self.run_id,
            workflow_input=workflow_input,
            branch_index=branch_index,
        )

    def _seed_initial_program(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        state: _SearchState,
    ) -> None:
        _seed_initial_program(
            self._session_config,
            workflow_input,
            branch_index=branch_index,
            state=state,
            evaluate_initial=lambda: self._evaluate_initial_program(
                workflow_input, branch_index=branch_index
            ),
            with_state_random=self._with_state_random,
            observe_initial=lambda result: WorkflowMemorySession.observe_output(
                self,
                workflow_input,
                branch_index=branch_index,
                step_id=_INITIAL_PROGRAM_STEP_ID,
                output=result,
            ),
            append_journal=self._append_journal,
        )

    def _evaluate_initial_program(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
    ) -> AgentResult:
        return _evaluate_initial_program(
            self._session_config,
            workflow_input,
            branch_index=branch_index,
            environment_factory=self._environment_factory,
        )

    def _with_state_random(self, state: _SearchState, operation: Callable[[], Any]) -> Any:
        return self._population.with_state_random(state, operation)

    def _build_official_prompt(self, state: _SearchState) -> str:
        return self._population.build_prompt(state)

    def _ensure_ada_islands_seeded(self, state: _SearchState) -> None:
        self._population.seed_islands(
            state, lambda program_id: self._candidate_id_for_program(state, program_id)
        )

    def _generate_ada_paradigms_if_needed(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        state: _SearchState,
    ) -> None:
        _generate_ada_paradigms_if_needed(
            workflow_input,
            branch_index=branch_index,
            state=state,
            runtime=self._runtime,
            evaluator_timeout_s=self._evaluator_timeout_s,
            database_options=self.database_options,
            append_journal=self._append_journal,
        )

    _ada_paradigm = staticmethod(CandidatePopulation.active_paradigm)
    _candidate_id_for_program = staticmethod(_candidate_id_for_program)
    _save_database = staticmethod(_save_database)

    def _journal_selection(
        self,
        workflow_input: WorkflowInput,
        *,
        branch_index: int,
        step_id: str,
        state: _SearchState,
    ) -> None:
        self._append_journal(
            _selection_event(
                workflow_input=workflow_input,
                branch_index=branch_index,
                step_id=step_id,
                search_name=self.search_name,
                state=state,
            )
        )
