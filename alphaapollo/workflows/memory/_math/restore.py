"""Checkpoint and journal prefix restoration for MathMemory branches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alphaapollo.reasoning.search.population import _programs
from alphaapollo.records.workflow.models import WorkflowInput, WorkflowResumeStep
from alphaapollo.workflows.memory._math.evidence import _candidate_evidence
from alphaapollo.workflows.memory._math.settings import _SearchState, _SessionConfig
from alphaapollo.workflows.memory._math.verify import (
    _apply_candidate_admission,
    _restore_best_of_n_state,
    _verify_candidate_evidence,
    _verify_candidate_sample_binding,
    _verify_database_program_sources,
)
from alphaapollo.workflows.memory._math_records import (
    _random_state_from_record,
    _required_event_int,
    _required_event_text,
    _result_from_journal,
    _sampled_context_from_record,
    _workflow_input_sha256,
)


def _restore_search_state(
    session_config: _SessionConfig,
    workflow_input: WorkflowInput,
    *,
    branch_index: int,
    state: _SearchState,
    events: Sequence[tuple[int, Mapping[str, object]]],
) -> None:
    """Restore one completed-attempt prefix against its saved database."""

    programs = _programs(state.database)
    _restore_initial_candidate(
        session_config,
        workflow_input,
        branch_index=branch_index,
        state=state,
        events=events,
        programs=programs,
    )
    recovered, sampled_events, candidate_events, candidate_position = _replay_candidate_events(
        session_config,
        state=state,
        events=events,
        programs=programs,
    )
    _restore_pending_selection(
        session_config,
        state=state,
        programs=programs,
        sampled_events=sampled_events,
        candidate_events=candidate_events,
        candidate_position=candidate_position,
    )
    if session_config.search_name == "best_of_n":
        _restore_best_of_n_state(state.database, events=events, programs=programs)
    _restore_final_selection(session_config, state=state, events=events)
    _verify_database_program_sources(state=state, programs=programs)
    state.recovered_steps = tuple(recovered)


def _restore_initial_candidate(
    session_config: _SessionConfig,
    workflow_input: WorkflowInput,
    *,
    branch_index: int,
    state: _SearchState,
    events: Sequence[tuple[int, Mapping[str, object]]],
    programs: Mapping[str, object],
) -> None:
    initial_events = [
        (line_number, event)
        for line_number, event in events
        if event.get("kind") == "math_initial_candidate_observed"
    ]
    if not initial_events:
        raise RuntimeError("MathMemory checkpoint has no canonical initial-candidate binding")
    initial_line, initial_event = initial_events[-1]
    if (
        initial_event.get("workflow_name") != session_config.workflow_name
        or initial_event.get("search_name") != session_config.search_name
        or initial_event.get("candidate_budget") != session_config.candidate_budget
        or initial_event.get("checkpoint_config_sha256") != session_config.checkpoint_config_sha256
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
        f"initial-program:{session_config.initial_program_sha256[:16]}"
    )
    if initial_result.task_id != initial_id or initial_id != expected_initial_id:
        raise RuntimeError("MathMemory initial checkpoint identity does not match its result")

    initial_program = programs.get(initial_id)
    if (
        initial_program is None
        or getattr(initial_program, "solution", "").strip()
        != session_config.initial_program.strip()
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
        or initial_event.get("source_sha256") != session_config.initial_program_sha256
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
        != session_config.initial_program_sha256
        or not isinstance(initial_program_metrics, Mapping)
        or dict(initial_program_metrics) != initial_metrics
    ):
        raise RuntimeError("MathMemory initial search program does not match its journal evidence")
    assert state.results is not None
    assert state.rewards is not None
    assert state.program_sources is not None
    state.results[initial_id] = initial_result
    state.rewards[initial_id] = initial_reward
    state.program_sources[initial_id] = initial_id
    state.initial_candidate_id = initial_id
    state.logical_iteration = 1
    state.random_state = _random_state_from_record(
        initial_event.get("random_state"),
        line_number=initial_line,
    )


def _replay_candidate_events(
    session_config: _SessionConfig,
    *,
    state: _SearchState,
    events: Sequence[tuple[int, Mapping[str, object]]],
    programs: Mapping[str, object],
) -> tuple[
    list[WorkflowResumeStep],
    list[tuple[int, int, Mapping[str, object]]],
    list[tuple[int, Mapping[str, object]]],
    int,
]:
    recovered: list[WorkflowResumeStep] = []
    step_counts: dict[str, int] = {}
    candidate_position = -1
    candidate_events: list[tuple[int, Mapping[str, object]]] = []
    sampled_events: list[tuple[int, int, Mapping[str, object]]] = []
    for position, (line_number, event) in enumerate(events):
        kind = event.get("kind")
        if kind == "math_candidate_sampled":
            if event.get("search_name") != session_config.search_name:
                raise RuntimeError(
                    "MathMemory checkpoint search policy does not match configuration"
                )
            sampled_events.append((position, line_number, event))
            continue
        if kind != "math_candidate_observed":
            continue
        candidate_events.append((line_number, event))
        step = _replay_candidate_event(
            session_config,
            state=state,
            event=event,
            line_number=line_number,
            position=position,
            expected_index=len(candidate_events) - 1,
            sampled_events=sampled_events,
            programs=programs,
            step_counts=step_counts,
        )
        recovered.append(step)
        candidate_position = position
    return recovered, sampled_events, candidate_events, candidate_position


def _replay_candidate_event(
    session_config: _SessionConfig,
    *,
    state: _SearchState,
    event: Mapping[str, object],
    line_number: int,
    position: int,
    expected_index: int,
    sampled_events: Sequence[tuple[int, int, Mapping[str, object]]],
    programs: Mapping[str, object],
    step_counts: dict[str, int],
) -> WorkflowResumeStep:
    assert state.results is not None
    assert state.failed_attempts is not None
    candidate_index = _required_event_int(
        event,
        "candidate_index",
        line_number=line_number,
        minimum=0,
    )
    if candidate_index != expected_index or candidate_index >= session_config.candidate_budget:
        raise RuntimeError("MathMemory checkpoint candidate indices are not contiguous")
    result = _result_from_journal(event, line_number=line_number)
    candidate_id = _required_event_text(event, "candidate_id", line_number=line_number)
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
        or attempt_number > session_config.retry_times
    ):
        raise RuntimeError("MathMemory checkpoint candidate lifecycle is not contiguous")
    _verify_candidate_sample_binding(
        event,
        position=position,
        candidate_index=candidate_index,
        logical_iteration=logical_iteration,
        attempt_number=attempt_number,
        step_id=step_id,
        sampled_events=sampled_events,
        programs=programs,
    )
    reward, metrics, valid, error = _verify_candidate_evidence(event, result=result)
    _apply_candidate_admission(
        state=state,
        event=event,
        line_number=line_number,
        candidate_id=candidate_id,
        step_id=step_id,
        result=result,
        reward=reward,
        metrics=metrics,
        valid=valid,
        error=error,
        programs=programs,
    )
    step_counts[step_id] = step_counts.get(step_id, 0) + 1
    iteration_finished = event.get("iteration_finished")
    expected_iteration_finished = (
        valid
        or attempt_number >= session_config.retry_times
        or candidate_index + 1 >= session_config.candidate_budget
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
    return WorkflowResumeStep(step_id=step_id, iteration=step_counts[step_id], output=result)


def _restore_pending_selection(
    session_config: _SessionConfig,
    *,
    state: _SearchState,
    programs: Mapping[str, object],
    sampled_events: Sequence[tuple[int, int, Mapping[str, object]]],
    candidate_events: Sequence[tuple[int, Mapping[str, object]]],
    candidate_position: int,
) -> None:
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
            and session_config.search_name != "adaevolve"
        ):
            index = last_candidate.get("candidate_index")
            attempt = last_candidate.get("attempt_number")
            matches = [
                (line_number, event)
                for _position, line_number, event in sampled_events
                if event.get("candidate_index") == index and event.get("attempt_number") == attempt
            ]
            if not matches:
                raise RuntimeError(
                    f"MathMemory checkpoint line {last_line} has no sampled parent binding"
                )
            pending_event = matches[-1]

    if pending_event is None:
        return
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


def _restore_final_selection(
    session_config: _SessionConfig,
    *,
    state: _SearchState,
    events: Sequence[tuple[int, Mapping[str, object]]],
) -> None:
    assert state.results is not None
    assert state.rewards is not None
    selected_events = [
        (line_number, event)
        for line_number, event in events
        if event.get("kind") == "math_candidate_selected"
    ]
    if len(selected_events) > 1:
        raise RuntimeError("MathMemory checkpoint contains duplicate final selections")
    if not selected_events:
        return
    selected_line, selected_event = selected_events[0]
    selected_id = _required_event_text(
        selected_event,
        "candidate_id",
        line_number=selected_line,
    )
    expected_reason = (
        "candidate_budget" if state.evaluations >= session_config.candidate_budget else "workflow"
    )
    if (
        selected_id not in state.results
        or selected_event.get("reward") != state.rewards[selected_id]
        or selected_event.get("evaluated_candidates") != state.evaluations
        or selected_event.get("candidate_budget") != session_config.candidate_budget
        or selected_event.get("termination_reason") != expected_reason
    ):
        raise RuntimeError(
            "MathMemory checkpoint final selection does not match candidate evidence"
        )
    state.finalized_id = selected_id
