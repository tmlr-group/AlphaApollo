"""Candidate step transitions: diff-projection metadata, observation, and finalization."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.search.population import (
    SKYDISCOVER_MAX_SOLUTION_LENGTH,
    CandidatePopulation,
    _programs,
)
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.memory._math.evidence import (
    _candidate_changes_summary,
    _candidate_evidence,
    _candidate_id_for_program,
    _canonical_candidate_result,
    _observation_text,
    _solution_text,
)
from alphaapollo.workflows.memory._math.journal import (
    _observed_event,
    _save_database,
    _selected_event,
)
from alphaapollo.workflows.memory._math.settings import _SearchState


def _task_metadata_for_state(
    state: _SearchState,
    *,
    resolve_candidate_id: Callable[[_SearchState, str], str | None],
) -> Mapping[str, object]:
    if state.pending is None or state.pending.parent_id is None:
        raise RuntimeError("MathMemory has no selected parent for diff projection")
    parent = _programs(state.database).get(state.pending.parent_id)
    if parent is None:
        raise RuntimeError("MathMemory selected parent is absent from the database")
    return {
        "math_mutation_projection": {
            "mode": "search_replace",
            "parent_program_id": parent.id,
            "parent_candidate_id": resolve_candidate_id(state, parent.id),
            "parent_solution": parent.solution,
            "max_solution_length": SKYDISCOVER_MAX_SOLUTION_LENGTH,
            "logical_iteration": state.logical_iteration,
            "attempt_number": state.pending_attempts + 1,
        }
    }


def _record_candidate_outcome(
    population: CandidatePopulation,
    state: _SearchState,
    *,
    step_id: str,
    attempt_number: int,
    output: AgentResult,
    canonical_output: AgentResult,
    metrics: Mapping[str, object],
    valid: bool,
    error: str | None,
) -> bool:
    if valid:
        return population.admit(
            state,
            candidate_id=output.task_id,
            step_id=step_id,
            solution=_solution_text(canonical_output.final_text),
            changes=_candidate_changes_summary(canonical_output),
            metrics=metrics,
            termination_reason=canonical_output.turns[-1].environment_transition.termination_reason,
            feedback=_observation_text(
                canonical_output.turns[-1].environment_transition.observation
            ),
        )
    state.last_error = error
    assert state.failed_attempts is not None
    state.failed_attempts.append(
        {
            "solution": canonical_output.final_text,
            "llm_response": output.final_text,
            "metrics": metrics,
            "metadata": {"error": error, "attempt_number": attempt_number},
        }
    )
    return False


def _observe_candidate(
    population: CandidatePopulation,
    state: _SearchState,
    *,
    workflow_input: WorkflowInput,
    branch_index: int,
    step_id: str,
    output: AgentResult,
    candidate_budget: int,
    observe_memory: Callable[[AgentResult], str | None],
    save_database: Callable[[_SearchState, int], None],
    append_journal: Callable[[Mapping[str, object]], None],
) -> str | None:
    if state.pending is None:
        raise RuntimeError("MathMemory observed a candidate without a sampled context")
    if state.evaluations >= candidate_budget:
        raise RuntimeError(f"MathMemory candidate budget of {candidate_budget} is exhausted")
    assert state.results is not None
    assert state.rewards is not None
    if output.task_id in state.results:
        raise RuntimeError(f"duplicate Math candidate id {output.task_id!r}")

    canonical_output = _canonical_candidate_result(output)
    entry_id = observe_memory(canonical_output)
    reward, metrics, valid, error = _candidate_evidence(canonical_output)
    candidate_index = state.evaluations
    logical_iteration = state.logical_iteration
    attempt_number = state.pending_attempts + 1
    pending = state.pending
    state.evaluations += 1
    state.results[output.task_id] = canonical_output
    state.rewards[output.task_id] = reward
    admitted = _record_candidate_outcome(
        population,
        state,
        step_id=step_id,
        attempt_number=attempt_number,
        output=output,
        canonical_output=canonical_output,
        metrics=metrics,
        valid=valid,
        error=error,
    )
    iteration_finished = population.finish_attempt(
        state,
        valid=valid,
        attempt_number=attempt_number,
    )
    save_database(state, candidate_index)
    append_journal(
        _observed_event(
            workflow_input=workflow_input,
            branch_index=branch_index,
            step_id=step_id,
            candidate_index=candidate_index,
            logical_iteration=logical_iteration,
            attempt_number=attempt_number,
            iteration_finished=iteration_finished,
            output=output,
            canonical_output=canonical_output,
            entry_id=entry_id,
            pending=pending,
            state=state,
            reward=reward,
            metrics=metrics,
            valid=valid,
            admitted=admitted,
            error=error,
        )
    )
    return entry_id


def _finalize_branch_state(
    state: _SearchState,
    *,
    workflow_input: WorkflowInput,
    branch_index: int,
    candidate_budget: int,
    resolve_candidate_id: Callable[[_SearchState, str], str | None],
    append_journal: Callable[[Mapping[str, object]], None],
) -> AgentResult:
    if state.pending is not None and (state.pending_recovered or state.pending_attempts == 0):
        raise RuntimeError("MathMemory cannot finalize an unobserved selection")
    if state.evaluations == 0:
        raise RuntimeError("MathMemory cannot finalize without an evaluated candidate")
    assert state.results is not None
    assert state.rewards is not None
    if state.finalized_id is None:
        best_program = state.database.get_best_program()  # type: ignore[attr-defined]
        selected_id = (
            resolve_candidate_id(state, best_program.id) if best_program is not None else None
        )
        if selected_id is None:
            selected_id = max(state.rewards, key=state.rewards.__getitem__)
        state.finalized_id = selected_id
        append_journal(
            _selected_event(
                workflow_input=workflow_input,
                branch_index=branch_index,
                candidate_budget=candidate_budget,
                evaluations=state.evaluations,
                selected_id=selected_id,
                reward=state.rewards[selected_id],
            )
        )
    return state.results[state.finalized_id]


__all__ = [
    "_candidate_id_for_program",
    "_finalize_branch_state",
    "_observe_candidate",
    "_record_candidate_outcome",
    "_save_database",
    "_task_metadata_for_state",
]
