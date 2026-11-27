# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Single-turn step execution pipeline for :class:`RobotEnvironment`."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.environment._environment.dispatch import (
    execute_bridge_tool,
    execute_local_feedback_or_skill,
    execute_observation_tool,
    validate_tool_request,
)
from alphaapollo.domains.robotics.environment._environment.evidence import (
    handle_workflow_control_error,
)
from alphaapollo.domains.robotics.environment._environment.feedback import (
    PendingActionFeedback,
    TurnFeedback,
    build_observation_payload,
    record_action_feedback,
    select_step_images,
)
from alphaapollo.domains.robotics.environment._environment.setup import (
    TERMINATION_ENVIRONMENT,
    TERMINATION_STEPS,
    TERMINATION_TURNS,
)
from alphaapollo.domains.robotics.environment._environment.transitions import (
    build_inactive_session_terminal,
    build_running_transition,
    end_after_program,
    end_episode,
    fail_episode,
    stop_payload,
)
from alphaapollo.domains.robotics.environment._recording import (
    capture_model_action,
    capture_tool_error,
    capture_tool_request,
)
from alphaapollo.domains.robotics.environment.projection import project_model_action
from alphaapollo.domains.robotics.runtime.evidence import execution_scope
from alphaapollo.tool_execution import ToolError, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments.base import EnvironmentState, EnvironmentTransition


@dataclass(frozen=True, slots=True)
class ProgramActionResult:
    """Relay activity consumed by the workspace call's enclosing environment step."""

    actions: int
    terminal: EnvironmentTransition | None
    workflow_pause: dict[str, Any] | None
    workflow_push: dict[str, Any] | None


def _record_normalization_evidence(env: Any, projected: Any, evidence: dict[str, Any]) -> None:
    if isinstance(projected, ToolRequest):
        # First successful normalization, before budget/catalog/grant gates.
        env._request_sequence += 1
        if env._action_feedback is not None:
            from alphaapollo.domains.robotics.environment.action_feedback import ACTION_TOOL_IDS

            if projected.tool_id in ACTION_TOOL_IDS:
                env._pending_action_feedback = PendingActionFeedback(
                    request=projected,
                    before_observation=env._feedback_observation,
                    before_steps=env._steps_used,
                )
        evidence.update(
            normalization="request",
            request_id=f"{env._environment_execution_id}/request/{env._request_sequence}",
            request_sequence=env._request_sequence,
            request=deepcopy(capture_tool_request(projected)),
            disposition="normalized",
        )
    elif isinstance(projected, ToolError):
        evidence.update(normalization="malformed", tool_error=capture_tool_error(projected))
    else:
        evidence["normalization"] = "prose"
    env._execution_ledger.publish(evidence)


def _pre_dispatch_budget_stop(env: Any, *, consume_turn: bool = True) -> str | None:
    if consume_turn and env._max_turns is not None and env._turns_used >= env._max_turns:
        return TERMINATION_TURNS
    if env._remaining_steps() == 0:
        return TERMINATION_STEPS
    return None


def _preflight_request(
    env: Any,
    request: ToolRequest,
    *,
    allowed_tool_ids: frozenset[str] | None,
    evidence: dict[str, Any],
    external_rejection: bool,
    is_relayed: bool,
) -> tuple[ToolError | None, dict[str, Any] | None]:
    outcome = validate_tool_request(env, request, allowed_tool_ids)
    workflow_pause: dict[str, Any] | None = None
    if external_rejection:
        evidence["external_rejection"] = True
        if outcome is None:
            # SDK and Environment validators may differ. Never replay
            # an SDK-refused call as motion, even if our schema accepts it.
            outcome = ToolError(
                stage="policy",
                code="external_tool_rejection",
                message="the external agent SDK rejected this tool call",
                tool_id=request.tool_id,
                call_id=request.call_id,
            )
    if (
        outcome is None
        and env._workflow_control is not None
        and request.tool_id not in {env._finish_tool_id, "vla_act"}
    ):
        try:
            pre_pause = env._workflow_control.before_tool(
                request.tool_id, request.arguments, is_relayed=is_relayed
            )
        except Exception as exc:  # noqa: BLE001 - control plane must fail open
            handle_workflow_control_error(env, "before_tool", exc)
            pre_pause = None
        if pre_pause is not None:
            workflow_pause = pre_pause
            outcome = ToolError(
                stage="policy",
                code="workflow_pause",
                message=str(pre_pause.get("hint") or "workflow paused before dispatch"),
                tool_id=request.tool_id,
                call_id=request.call_id,
            )
    return outcome, workflow_pause


def _resolve_post_tool_workflow(
    env: Any,
    *,
    payload: Mapping[str, Any],
    request: ToolRequest | None,
    outcome: ToolResponse | ToolError | None,
    program: ProgramActionResult | None,
    workflow_pause: dict[str, Any] | None,
    workflow_push: dict[str, Any] | None,
    is_relayed: bool,
    is_orchestrated: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if program is not None and (
        program.workflow_pause is not None or program.workflow_push is not None
    ):
        workflow_pause = program.workflow_pause
        if workflow_pause is None:
            workflow_push = program.workflow_push
        return workflow_pause, workflow_push
    if (
        env._workflow_control is not None
        and request is not None
        and program is None
        and workflow_pause is None
        and not isinstance(outcome, ToolError)
        and request.tool_id != env._finish_tool_id
    ):
        receipt = getattr(outcome, "public_receipt", None)
        if not isinstance(receipt, Mapping):
            tool_section = payload.get("tool")
            if isinstance(tool_section, Mapping) and isinstance(
                tool_section.get("result"), Mapping
            ):
                receipt = tool_section["result"]
        after_kwargs: dict[str, Any] = {
            "steps_used": env._steps_used,
            "remaining_steps": env._remaining_steps(),
            "is_relayed": is_relayed,
        }
        if is_orchestrated:
            after_kwargs["is_orchestrated"] = True
        try:
            post_pause, post_push = env._workflow_control.after_tool(
                request.tool_id,
                request.arguments,
                receipt if isinstance(receipt, Mapping) else None,
                **after_kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - control plane must fail open
            handle_workflow_control_error(env, "after_tool", exc)
            post_pause, post_push = None, None
        # Hard guard (PR #887): vla_act only resyncs arm telemetry; never attach pause/push.
        if request.tool_id != "vla_act":
            if post_pause is not None:
                workflow_pause = post_pause
            if post_push is not None:
                workflow_push = post_push
    return workflow_pause, workflow_push


@dataclass(frozen=True, slots=True)
class _DispatchResult:
    """Outcome of validating and dispatching one structured model action."""

    request: ToolRequest | None = None
    outcome: ToolResponse | ToolError | None = None
    call_id: str | None = None
    image_blocks: tuple[Mapping[str, Any], ...] | None = None
    program: ProgramActionResult | None = None
    workflow_pause: dict[str, Any] | None = None
    terminal_transition: EnvironmentTransition | None = None


def _dispatch_bridge_request(
    env: Any,
    session: Any,
    request: ToolRequest,
    evidence: dict[str, Any],
    workflow_pause: dict[str, Any] | None,
) -> _DispatchResult:
    outcome: ToolResponse | ToolError | None = None
    image_blocks: tuple[Mapping[str, Any], ...] | None = None
    program: ProgramActionResult | None = None
    try:
        evidence["disposition"] = "dispatch_entered"
        if env._pending_action_feedback is not None:
            env._pending_action_feedback.dispatched = True
        env._execution_ledger.publish(evidence)
        with execution_scope(env._boundary_journal, evidence["request_id"]):
            outcome = execute_bridge_tool(env, request, session)
        if env._harness is not None:
            image_blocks = env._harness.image_blocks(request)
        evidence["disposition"] = "dispatch_returned"
        program = env._program_calls.pop(request.call_id, None)
        if program is not None:
            evidence["program_actions"] = program.actions
            # The program's own steps used these; this call is not an action.
            env._pending_action_feedback = None
            env._last_action_feedback = None
        env._execution_ledger.publish(evidence)
    except Exception as exc:  # noqa: BLE001 - dispatch faults end only this Episode
        return _DispatchResult(
            terminal_transition=fail_episode(env, exc, request=request, outcome=outcome)
        )
    terminal = (
        program.terminal
        if program is not None and program.terminal is not None
        else build_inactive_session_terminal(session)
        if session.state is not EnvironmentState.ACTIVE
        else None
    )
    if terminal is not None:
        return _DispatchResult(
            terminal_transition=end_after_program(env, terminal, request=request, outcome=outcome)
        )
    return _DispatchResult(
        request=request,
        outcome=outcome,
        call_id=request.call_id,
        image_blocks=image_blocks,
        program=program,
        workflow_pause=workflow_pause,
    )


def _dispatch_projected_action(
    env: Any,
    session: Any,
    projected: ToolRequest | ToolError,
    *,
    allowed_tool_ids: frozenset[str] | None,
    evidence: dict[str, Any],
    external_rejection: bool,
    is_relayed: bool,
    consume_turn: bool = True,
) -> _DispatchResult:
    if consume_turn:
        env._turns_used += 1
    image_blocks: tuple[Mapping[str, Any], ...] | None = None
    workflow_pause: dict[str, Any] | None = None
    if isinstance(projected, ToolError):
        request, call_id, outcome = None, None, projected
    else:
        request, call_id = projected, projected.call_id
        outcome, workflow_pause = _preflight_request(
            env,
            request,
            allowed_tool_ids=allowed_tool_ids,
            evidence=evidence,
            external_rejection=external_rejection,
            is_relayed=is_relayed,
        )
    if isinstance(outcome, ToolError):
        evidence.update(disposition="rejected", tool_error=capture_tool_error(outcome))
        env._execution_ledger.publish(evidence)
        call_id = outcome.call_id
        env._recorder.record_tool_rejection(session, outcome)
        if request is not None and request.tool_id in env._observation_tool_ids:
            image_blocks = ()
        elif request is not None and env._harness is not None:
            # A rejected workspace call moves nothing either, so it
            # carries no frames; robot tools keep ``None``.
            image_blocks = env._harness.image_blocks(request)
    elif request.tool_id == env._finish_tool_id:
        claim = request.arguments.get("status")
        env._agent_claim = claim if isinstance(claim, str) and claim.strip() else None
        evidence["disposition"] = "finish_claim"
        env._execution_ledger.publish(evidence)
        env._recorder.record_finish_claim(session, request)
    elif (request.tool_id == "read_feedback" and env._feedback_artifacts is not None) or (
        request.tool_id == "read_robotics_skill" and env._prompt_layers is not None
    ):
        outcome = execute_local_feedback_or_skill(env, session, request, evidence)
    elif request.tool_id in env._observation_tool_ids:
        outcome, image_blocks = execute_observation_tool(env, session, request, evidence)
    else:
        return _dispatch_bridge_request(env, session, request, evidence, workflow_pause)
    return _DispatchResult(request, outcome, call_id, image_blocks, workflow_pause=workflow_pause)


def _assemble_turn_payload(
    env: Any,
    action: Any,
    projected: Any,
    dispatch: _DispatchResult,
    observation: Any,
    status: Any,
    evidence: dict[str, Any],
    is_relayed: bool,
    is_orchestrated: bool = False,
) -> dict[str, Any]:
    payload = build_observation_payload(
        env,
        dispatch.outcome,
        request=dispatch.request,
        observation=observation,
        environment_terminated=status.done,
        environment_success=status.success,
        next_action_required=not status.done,
    )
    if projected is None:
        payload["planner_text"] = capture_model_action(action)
    elif env._agent_claim is not None:
        payload["agent_claim"] = env._agent_claim
    env._add_observation_context(payload, observation, dispatch.request)
    record_action_feedback(env, payload, observation)
    workflow_pause, workflow_push = _resolve_post_tool_workflow(
        env,
        payload=payload,
        request=dispatch.request,
        outcome=dispatch.outcome,
        program=dispatch.program,
        workflow_pause=dispatch.workflow_pause,
        workflow_push=None,
        is_relayed=is_relayed,
        is_orchestrated=is_orchestrated,
    )
    for key, value in (("workflow_pause", workflow_pause), ("workflow_push", workflow_push)):
        if value is not None:
            payload[key] = deepcopy(value)
            evidence[key] = deepcopy(value)
    env._toolset_outcome = dispatch.outcome
    return payload


def _finalize_turn_transition(
    env: Any,
    payload: dict[str, Any],
    dispatch: _DispatchResult,
    observation: Any,
    status: Any,
    selected_images: tuple[Mapping[str, Any], ...],
    budget_overrun: bool,
    steps_exhausted: bool,
) -> EnvironmentTransition:
    # An overrun invalidates even backend success; success exactly at the
    # limit is valid. Exhaustion stops only an otherwise live Episode.
    req, out = dispatch.request, dispatch.outcome
    if budget_overrun or steps_exhausted:
        transition = end_episode(
            env, TERMINATION_STEPS, success=False, payload=payload, request=req, outcome=out
        )
    elif status.done:
        reason = status.termination_reason or (
            TERMINATION_ENVIRONMENT if status.terminated else "truncated"
        )
        transition = end_episode(
            env, reason, success=status.success, payload=payload, request=req, outcome=out
        )
    else:
        transition = build_running_transition(env, payload, request=req, outcome=out)
    env._harness_observation = observation
    env._feedback = TurnFeedback(
        req, out, dispatch.call_id, transition.observation, selected_images
    )
    return transition


def execute_step(
    env: Any,
    action: Any,
    *,
    allowed_tool_ids: frozenset[str] | None,
    evidence: dict[str, Any],
    external_rejection: bool = False,
    consume_turn: bool = True,
) -> EnvironmentTransition:
    """Validate/dispatch, snapshot the Episode, then publish one turn.

    Prose only requests feedback. ``finish`` records a claim without tool
    execution. Neither is allowed to decide the simulator's success result.
    """

    session = env._require_session()
    session.advance()
    env._recorder.record_action(session, action)
    env._feedback = env._toolset_outcome = None
    env._pending_action_feedback = env._last_action_feedback = None
    scope = evidence.get("scope")
    origin = scope.get("origin") if isinstance(scope, Mapping) else None
    via = origin.get("via") if isinstance(origin, Mapping) else None
    is_relayed = via == "bash"
    is_orchestrated = via == "workflow_v4"

    try:
        projected = project_model_action(action)
    except Exception as exc:  # noqa: BLE001 - malformed actions fail only this Episode
        evidence["normalization"] = "error"
        return fail_episode(env, exc, request=None, outcome=None)

    _record_normalization_evidence(env, projected, evidence)

    # Check existing budgets before consuming another structured decision.
    budget_stop = _pre_dispatch_budget_stop(env, consume_turn=consume_turn)
    if budget_stop is not None:
        evidence.update(disposition="budget_rejected", rejection_reason=budget_stop)
        env._execution_ledger.publish(evidence)
        # Retain the received call so Runtime can bind this refusal without
        # implying dispatch or inventing a tool response.
        request = projected if isinstance(projected, ToolRequest) else None
        return end_episode(
            env, budget_stop, success=False, payload=stop_payload(), request=request, outcome=None
        )

    dispatch = (
        _dispatch_projected_action(
            env,
            session,
            projected,
            allowed_tool_ids=allowed_tool_ids,
            evidence=evidence,
            external_rejection=external_rejection,
            is_relayed=is_relayed,
            consume_turn=consume_turn,
        )
        if projected is not None
        else _DispatchResult()
    )
    if dispatch.terminal_transition is not None:
        return dispatch.terminal_transition

    # A single status snapshot owns the post-operation step count, including
    # progress made before an observation failure. Text consumes no tool turn.
    try:
        observation, status = env._observe_episode()
        budget_overrun = projected is not None and (
            env._max_episode_steps is not None and env._steps_used > env._max_episode_steps
        )
        steps_exhausted = projected is not None and not status.done and env._remaining_steps() == 0
        selected_images = select_step_images(
            env,
            observation,
            done=status.done,
            budget_overrun=budget_overrun,
            steps_exhausted=steps_exhausted,
            outcome=dispatch.outcome,
            program_ran=dispatch.program is not None,
            request=dispatch.request,
            image_blocks=dispatch.image_blocks,
        )
    except Exception as exc:  # noqa: BLE001 - observation faults end only this Episode
        return fail_episode(env, exc, request=dispatch.request, outcome=dispatch.outcome)

    payload = _assemble_turn_payload(
        env,
        action,
        projected,
        dispatch,
        observation,
        status,
        evidence,
        is_relayed,
        is_orchestrated=is_orchestrated,
    )
    return _finalize_turn_transition(
        env,
        payload,
        dispatch,
        observation,
        status,
        selected_images,
        budget_overrun,
        steps_exhausted,
    )
