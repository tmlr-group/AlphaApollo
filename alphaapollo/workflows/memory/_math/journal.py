"""Search database checkpoint persistence and math journal event codecs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.reasoning.search.population import SampledContext as _SampledContext
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.memory._journal import JournalDecodeError, read_journal_records
from alphaapollo.workflows.memory._math.evidence import _candidate_id_for_program
from alphaapollo.workflows.memory._math.settings import _SearchState, _SessionConfig
from alphaapollo.workflows.memory._math_records import (
    _agent_result_record,
    _random_state_record,
    _workflow_input_sha256,
)


def _save_database(state: _SearchState, iteration: int) -> None:
    save = getattr(state.database, "save", None)
    if not callable(save):
        raise RuntimeError("pinned search database lacks save()")
    save(path=str(state.checkpoint_path), iteration=iteration)


def _read_branch_events(
    journal_path: Path,
    *,
    run_id: str,
    workflow_input: WorkflowInput,
    branch_index: int,
) -> tuple[tuple[int, Mapping[str, object]], ...]:
    if not journal_path.exists():
        return ()
    try:
        records = read_journal_records(journal_path)
    except JournalDecodeError as exc:
        raise RuntimeError(f"invalid workflow memory journal at line {exc.line_number}") from exc
    return tuple(
        (record.line_number, record.value)
        for record in records
        if record.value.get("run_id") == run_id
        and record.value.get("input_id") == workflow_input.input_id
        and record.value.get("branch_index") == branch_index
    )


def _selection_event(
    *,
    workflow_input: WorkflowInput,
    branch_index: int,
    step_id: str,
    search_name: str,
    state: _SearchState,
) -> dict[str, object]:
    assert state.pending is not None
    return {
        "kind": "math_candidate_sampled",
        "input_id": workflow_input.input_id,
        "branch_index": branch_index,
        "step_id": step_id,
        "candidate_index": state.evaluations,
        "logical_iteration": state.logical_iteration,
        "attempt_number": state.pending_attempts + 1,
        "selection_reused": state.pending_attempts > 0 and search_name != "adaevolve",
        "search_name": search_name,
        "parent_id": state.pending.parent_id,
        "parent_candidate_id": (
            _candidate_id_for_program(state, state.pending.parent_id)
            if state.pending.parent_id is not None
            else None
        ),
        "parent_label": state.pending.parent_label,
        "context": [
            {
                "label": label,
                "program_id": program_id,
                "candidate_id": _candidate_id_for_program(state, program_id),
            }
            for label, program_id in state.pending.context_info
        ],
        "sibling_ids": list(state.pending.sibling_ids),
        "sibling_candidate_ids": [
            _candidate_id_for_program(state, program_id) for program_id in state.pending.sibling_ids
        ],
        "sampling_mode": state.pending.sampling_mode,
        "paradigm": _thaw_json(state.pending.paradigm),
        "random_state": _random_state_record(state.random_state),
    }


def _observed_event(
    *,
    workflow_input: WorkflowInput,
    branch_index: int,
    step_id: str,
    candidate_index: int,
    logical_iteration: int,
    attempt_number: int,
    iteration_finished: bool,
    output: AgentResult,
    canonical_output: AgentResult,
    entry_id: str | None,
    pending: _SampledContext,
    state: _SearchState,
    reward: float,
    metrics: Mapping[str, object],
    valid: bool,
    admitted: bool,
    error: str | None,
) -> dict[str, object]:
    return {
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
        "parent_candidate_id": (
            _candidate_id_for_program(state, pending.parent_id)
            if pending.parent_id is not None
            else None
        ),
        "context_ids": [program_id for _label, program_id in pending.context_info],
        "context_candidate_ids": [
            _candidate_id_for_program(state, program_id)
            for _label, program_id in pending.context_info
        ],
        "reward": reward,
        "metrics": metrics,
        "valid": valid,
        "admitted": admitted,
        "error": error,
        "raw_response_sha256": hashlib.sha256(output.final_text.encode("utf-8")).hexdigest(),
        "evaluated_solution_sha256": hashlib.sha256(
            canonical_output.final_text.encode("utf-8")
        ).hexdigest(),
        "random_state": _random_state_record(state.random_state),
        "result": _agent_result_record(canonical_output),
    }


def _selected_event(
    *,
    workflow_input: WorkflowInput,
    branch_index: int,
    candidate_budget: int,
    evaluations: int,
    selected_id: str,
    reward: float,
) -> dict[str, object]:
    termination_reason = "candidate_budget" if evaluations >= candidate_budget else "workflow"
    return {
        "kind": "math_candidate_selected",
        "input_id": workflow_input.input_id,
        "branch_index": branch_index,
        "candidate_budget": candidate_budget,
        "evaluated_candidates": evaluations,
        "termination_reason": termination_reason,
        "candidate_id": selected_id,
        "reward": reward,
    }


def _initial_candidate_event(
    session_config: _SessionConfig,
    *,
    workflow_input: WorkflowInput,
    branch_index: int,
    candidate_id: str,
    entry_id: str | None,
    program_id: str,
    reward: float,
    metrics: Mapping[str, object],
    random_state: object,
    result: AgentResult,
) -> dict[str, object]:
    return {
        "kind": "math_initial_candidate_observed",
        "workflow_name": session_config.workflow_name,
        "search_name": session_config.search_name,
        "candidate_budget": session_config.candidate_budget,
        "checkpoint_config_sha256": session_config.checkpoint_config_sha256,
        "workflow_input_sha256": _workflow_input_sha256(workflow_input),
        "input_id": workflow_input.input_id,
        "branch_index": branch_index,
        "candidate_id": candidate_id,
        "entry_id": entry_id,
        "program_id": program_id,
        "source_path": str(session_config.initial_program_path),
        "source_sha256": session_config.initial_program_sha256,
        "reward": reward,
        "metrics": metrics,
        "valid": True,
        "random_state": _random_state_record(random_state),
        "result": _agent_result_record(result),
    }
