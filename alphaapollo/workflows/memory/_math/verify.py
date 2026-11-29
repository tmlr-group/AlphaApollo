"""Verification of checkpoint candidate evidence, DB programs, and BestOfN counters."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

from alphaapollo.reasoning.agents import AgentResult
from alphaapollo.workflows.memory._math.evidence import (
    _candidate_changes_summary,
    _candidate_evidence,
    _raw_model_response,
    _solution_text,
)
from alphaapollo.workflows.memory._math.settings import _SearchState
from alphaapollo.workflows.memory._math_records import (
    _required_event_text,
    _sampled_context_from_record,
)


def _verify_candidate_sample_binding(
    event: Mapping[str, object],
    *,
    position: int,
    candidate_index: int,
    logical_iteration: int,
    attempt_number: int,
    step_id: str,
    sampled_events: Sequence[tuple[int, int, Mapping[str, object]]],
    programs: Mapping[str, object],
) -> None:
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
        raise RuntimeError("MathMemory checkpoint candidate does not match its sampled context")


def _verify_candidate_evidence(
    event: Mapping[str, object],
    *,
    result: AgentResult,
) -> tuple[float, dict[str, object], bool, str | None]:
    reward, metrics, valid, error = _candidate_evidence(result)
    if (
        event.get("reward") != reward
        or event.get("metrics") != metrics
        or event.get("valid") is not valid
        or event.get("error") != error
    ):
        raise RuntimeError("MathMemory checkpoint evidence does not match its canonical result")
    raw_sha = hashlib.sha256(_raw_model_response(result).encode("utf-8")).hexdigest()
    solution_sha = hashlib.sha256(result.final_text.encode("utf-8")).hexdigest()
    if (
        event.get("raw_response_sha256") != raw_sha
        or event.get("evaluated_solution_sha256") != solution_sha
    ):
        raise RuntimeError("MathMemory checkpoint result digest mismatch")
    return reward, metrics, valid, error


def _apply_candidate_admission(
    *,
    state: _SearchState,
    event: Mapping[str, object],
    line_number: int,
    candidate_id: str,
    step_id: str,
    result: AgentResult,
    reward: float,
    metrics: Mapping[str, object],
    valid: bool,
    error: str | None,
    programs: Mapping[str, object],
) -> None:
    assert state.results is not None
    assert state.rewards is not None
    assert state.program_sources is not None
    assert state.failed_attempts is not None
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
            raise RuntimeError("MathMemory checkpoint admission does not match the search database")
        if program is not None:
            parent_id = event.get("parent_id")
            parent = programs.get(parent_id) if isinstance(parent_id, str) else None
            _validate_recovered_program(
                program,
                candidate_id=candidate_id,
                step_id=step_id,
                parent_id=parent_id,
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


def _verify_database_program_sources(
    *,
    state: _SearchState,
    programs: Mapping[str, object],
) -> None:
    assert state.results is not None
    assert state.program_sources is not None
    for program_id, program in programs.items():
        metadata = getattr(program, "metadata", None)
        candidate_id = (
            metadata.get("alphaapollo_candidate_id") if isinstance(metadata, Mapping) else None
        )
        if candidate_id is None:
            continue
        if not isinstance(candidate_id, str) or candidate_id not in state.results:
            raise RuntimeError(
                "MathMemory search database contains a candidate without canonical journal evidence"
            )
        state.program_sources[program_id] = candidate_id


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
