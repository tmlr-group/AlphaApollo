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

"""Batch-round turn execution, history continuation, and transition recording."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import (
    EnvironmentProjector,
    _EnvironmentBatch,
    _normalize_messages,
    _normalize_transition,
    _validate_tasks,
)
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.generation import (
    _align_transitions,
    _content_of,
    _is_cancellation,
    _terminate_slots_once,
    _termination_reason,
    _validate_generation_requests,
    _validate_generation_responses,
)
from alphaapollo.reasoning.agents.agent_runtime import AgentResult, AgentTask, AgentTurn
from alphaapollo.reasoning.agents.environment_lifecycle import normalize_environment_init
from alphaapollo.reasoning.agents.events import RuntimeStage
from alphaapollo.reasoning.agents.trajectory_slot import _TrajectorySlot
from alphaapollo.reasoning.model_call_clock import model_call
from alphaapollo.tool_execution.environments.base import EnvironmentCleanupPending


def _initialize_batch_slots(
    runtime: Any,
    environment_batch: _EnvironmentBatch,
    tasks: Sequence[AgentTask],
    slots: Sequence[_TrajectorySlot],
) -> None:
    started = time.perf_counter()
    initial = list(environment_batch.init(tasks))
    runtime._observe(RuntimeStage.INIT, tasks, time.perf_counter() - started)
    if len(initial) != len(slots):
        raise RuntimeError(
            f"Environment batch returned {len(initial)} init results for {len(slots)} tasks"
        )
    for slot, init_result in zip(slots, initial, strict=True):
        slot.initialize(normalize_environment_init(init_result))


def _apply_execution_control_history(
    execution_control: Any,
    slots: Sequence[_TrajectorySlot],
    *,
    max_turns: int,
) -> bool:
    """Apply optional continuation or history prefixes; return ``answer_only``."""

    continuation = (
        execution_control.continuation_messages() if execution_control is not None else None
    )
    answer_only = continuation is not None
    history = execution_control.history_messages() if execution_control is not None else None
    if history is not None:
        if answer_only or len(slots) != 1:
            raise ValueError("Conversation history requires one ordinary execution slot")
        initial_messages = slots[0].message_snapshot()
        prefix = _normalize_messages(history)
        if (
            not prefix
            or initial_messages[-1].get("role") != "user"
            or tuple(m for m in prefix if m.get("role") == "system")
            != tuple(m for m in initial_messages if m.get("role") == "system")
        ):
            raise ValueError("Conversation system context differs from current policy")
        slots[0].messages = [dict(m) for m in (*prefix, initial_messages[-1])]
        history_answer_only = execution_control.history_answer_only()
    else:
        history_answer_only = (
            execution_control.history_answer_only() if execution_control is not None else False
        )
    if answer_only:
        if len(slots) != 1 or max_turns < 2:
            raise ValueError("Answer continuation requires one slot and remaining turn budget")
        slots[0].messages = [dict(message) for message in _normalize_messages(continuation)]
    return answer_only or history_answer_only


def _generate_round_responses(
    runtime: Any,
    environment_batch: _EnvironmentBatch,
    active_slots: Sequence[_TrajectorySlot],
    *,
    answer_only: bool,
) -> tuple[list[Any], list[Any]]:
    requests = [
        runtime._request_for(slot, answer_only=answer_only, environment_batch=environment_batch)
        for slot in active_slots
    ]
    _validate_generation_requests(requests)
    if runtime._execution_control is not None:
        runtime._execution_control.check()
    started = time.perf_counter()
    with model_call():
        responses = list(runtime._generation.generate_batch(requests))
    runtime._observe(
        RuntimeStage.GENERATE,
        tuple(slot.task for slot in active_slots),
        time.perf_counter() - started,
    )
    _validate_generation_responses(requests, responses)
    if runtime._event_observer is not None:
        from alphaapollo.reasoning.agents.evidence import generation_response_record

        for response in responses:
            runtime._emit_event(
                {
                    "kind": "generation_completed",
                    "request_id": response.request_id,
                    "response": generation_response_record(response),
                }
            )
    if answer_only and any(response.tool_calls for response in responses):
        raise ValueError("Answer continuation permits no new tool calls; nothing executed")
    return requests, responses


def _project_round_actions(
    runtime: Any,
    environment_batch: _EnvironmentBatch,
    active_slots: Sequence[_TrajectorySlot],
    responses: Sequence[Any],
    *,
    total_slots: int,
) -> tuple[dict[int, EnvironmentProjector], list[Any | None]]:
    projectors: dict[int, EnvironmentProjector] = {}
    actions: list[Any | None] = [None] * total_slots
    for slot, response in zip(active_slots, responses, strict=True):
        projector = runtime._projector_for(environment_batch, slot.position)
        projectors[slot.position] = projector
        action = projector.project_response(response)
        if runtime._execution_control is not None:
            runtime._execution_control.validate_action(action)
        if action is None:
            raise RuntimeError("Environment projector returned no action for active slot")
        actions[slot.position] = action
    return projectors, actions


def _record_round_transitions(
    runtime: Any,
    active_slots: Sequence[_TrajectorySlot],
    requests: Sequence[Any],
    responses: Sequence[Any],
    projectors: dict[int, EnvironmentProjector],
    transitions: Sequence[Any | None],
    *,
    answer_only: bool,
) -> None:
    for slot, request, response in zip(active_slots, requests, responses, strict=True):
        transition = _normalize_transition(transitions[slot.position])
        continuation: tuple[Any, ...] = ()
        if (
            not answer_only
            and not transition.done
            and slot.next_turn_index + 1 < runtime._max_turns
        ):
            continuation = _normalize_messages(
                projectors[slot.position].continuation_messages(response, transition)
            )
        slot.record(
            AgentTurn(
                index=slot.next_turn_index,
                generation_request=request,
                generation_response=response,
                environment_transition=transition,
            ),
            final_text=_content_of(response),
            continuation_messages=continuation,
        )
        if transition.done:
            slot.finish(_termination_reason(transition))
        if runtime._event_observer is not None:
            from alphaapollo.reasoning.agents.evidence import environment_transition_record

            runtime._emit_event(
                {
                    "kind": "turn_completed",
                    "request_id": request.request_id,
                    "transition": environment_transition_record(transition),
                }
            )
        if continuation and runtime._execution_control is not None:
            runtime._execution_control.commit_turn(slot.turns[-1], slot.message_snapshot())


def _step_and_record_round(
    runtime: Any,
    environment_batch: _EnvironmentBatch,
    slots: Sequence[_TrajectorySlot],
    active_slots: Sequence[_TrajectorySlot],
    active_mask: Sequence[bool],
    requests: Sequence[Any],
    responses: Sequence[Any],
    *,
    answer_only: bool,
) -> None:
    projectors, actions = _project_round_actions(
        runtime, environment_batch, active_slots, responses, total_slots=len(slots)
    )
    # Exactly one masked Environment batch step follows each active
    # Generation batch. Inactive slots are never projected or stepped.
    started = time.perf_counter()
    if runtime._execution_control is not None:
        runtime._execution_control.check()
    transitions = _align_transitions(
        list(environment_batch.step(actions, active_mask)), active_mask
    )
    runtime._observe(
        RuntimeStage.ENVIRONMENT_STEP,
        tuple(slot.task for slot in active_slots),
        time.perf_counter() - started,
    )
    _record_round_transitions(
        runtime,
        active_slots,
        requests,
        responses,
        projectors,
        transitions,
        answer_only=answer_only,
    )


def run_batch_rounds(runtime: Any, tasks: Sequence[AgentTask]) -> list[AgentResult]:
    """Run synchronous masked batch rounds for ``tasks`` with deterministic teardown."""

    validated = _validate_tasks(tasks)
    if not validated:
        return []
    runtime._validate_task_tool_grants(validated)
    slots = [_TrajectorySlot(task=task, position=index) for index, task in enumerate(validated)]
    environment_batch = runtime._make_environment_batch(validated)
    primary_error: BaseException | None = None
    init_completed = False
    current_stage = RuntimeStage.INIT
    try:
        _initialize_batch_slots(runtime, environment_batch, validated, slots)
        init_completed = True
        answer_only = _apply_execution_control_history(
            runtime._execution_control, slots, max_turns=runtime._max_turns
        )
        for _ in range(1 if answer_only else runtime._max_turns):
            active_mask = [slot.active for slot in slots]
            if not any(active_mask):
                break
            if runtime._execution_control is not None:
                runtime._execution_control.check()
            active_slots = [slot for slot in slots if slot.active]
            current_stage = RuntimeStage.GENERATE
            requests, responses = _generate_round_responses(
                runtime, environment_batch, active_slots, answer_only=answer_only
            )
            current_stage = RuntimeStage.ENVIRONMENT_STEP
            _step_and_record_round(
                runtime,
                environment_batch,
                slots,
                active_slots,
                active_mask,
                requests,
                responses,
                answer_only=answer_only,
            )
        remaining_mask = [slot.active for slot in slots]
        if any(remaining_mask):
            _terminate_slots_once(environment_batch, slots, remaining_mask, "max_turns")
            for slot in slots:
                if slot.active:
                    slot.finish("max_turns")
        return [slot.result() for slot in slots]
    except BaseException as exc:
        primary_error = exc
        # Preserve the original exception type and cleanup semantics while
        # letting Learning attribute a shared failure to its Runtime stage.
        try:
            exc.runtime_stage = current_stage
        except Exception:
            # Some backend exception types prohibit new attributes. Failure
            # attribution must never replace the error or skip cleanup.
            pass
        active_mask = [slot.active for slot in slots] if init_completed else [True] * len(slots)
        reason = "cancelled" if _is_cancellation(exc) else "runtime_error"
        try:
            if any(active_mask):
                _terminate_slots_once(environment_batch, slots, active_mask, reason)
        except BaseException:
            pass
        raise
    finally:
        try:
            environment_batch.close()
        except BaseException as cleanup_error:
            if primary_error is None:
                raise
            if isinstance(cleanup_error, EnvironmentCleanupPending):
                primary_error.environment_cleanup_pending = cleanup_error
