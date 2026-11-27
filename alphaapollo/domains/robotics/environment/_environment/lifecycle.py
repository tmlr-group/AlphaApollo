# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Episode session lifecycle: ``init()``, ``current_input()``, and ``close()``."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.environment._environment.evidence import (
    handle_workflow_control_error,
)
from alphaapollo.domains.robotics.environment._environment.feedback import (
    build_observation_payload,
    load_images,
)
from alphaapollo.domains.robotics.environment._environment.setup import TERMINATION_INTERNAL
from alphaapollo.domains.robotics.environment._environment.transitions import input_metadata
from alphaapollo.domains.robotics.environment.projection import (
    format_observation,
    initial_model_content,
)
from alphaapollo.domains.robotics.runtime import PublicRobotObservation
from alphaapollo.records.trajectory.recorder import (
    EnvironmentEventKind,
    ensure_safe_environment_input,
)
from alphaapollo.tool_execution.environments.base import (
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentLifecycleError,
    EnvironmentSession,
    EnvironmentState,
)

logger = logging.getLogger(__name__)


def _build_prompt_layers_context(
    env: Any, public_observation: PublicRobotObservation
) -> dict[str, Any]:
    """Build the opening ``prompt_layers`` block for ``init()``."""

    from alphaapollo.domains.robotics.prompt_layers import (
        UNKNOWN,
        VERSION,
        enabled,
        robot_card,
        skills,
    )

    context_layers: dict[str, Any] = {
        "version": VERSION,
        "levels": env._prompt_layers["levels"],
    }
    if enabled(env._prompt_layers, "L1"):
        context_layers["robot_card"] = robot_card(env._episode, public_observation)
        context_layers["robot_card"]["vla_execution"] = env._vla_public_facts or UNKNOWN
    if enabled(env._prompt_layers, "L2"):
        context_layers["task_requirements"] = {
            "instruction": env._instruction,
            "max_episode_steps": (
                env._max_episode_steps if env._max_episode_steps is not None else UNKNOWN
            ),
            "max_calls": env._max_turns if env._max_turns is not None else UNKNOWN,
            "original_time_budget_s": (
                env._original_time_budget_s if env._original_time_budget_s is not None else UNKNOWN
            ),
        }
    if enabled(env._prompt_layers, "L4"):
        context_layers["skills"] = {
            name: doc["summary"]
            for name, doc in skills(spec.tool_id for spec in env.tool_specs()).items()
        }
    env._initial_prompt_context = deepcopy(context_layers)
    return context_layers


def _apply_opening_physical_form_route(env: Any, initial_view: Any) -> Any:
    """Resolve and optionally publish the opening physical-form route during ``init()``."""

    from alphaapollo.domains.robotics.environment.physical_form_routing import (
        resolve_opening_route,
    )

    vla_ready = (
        env._physical_form_routing_vla_available
        if env._physical_form_routing_config.mode == "vla_direct"
        else (
            env._physical_form_routing_vla_available
            or "vla_act" in {spec.tool_id for spec in env.tool_specs()}
        )
    )
    route_decision, route_evidence = resolve_opening_route(
        env._instruction,
        env._physical_form_routing_config,
        vla_available=vla_ready,
    )
    env._physical_form_routing_evidence = route_evidence
    if env._physical_form_routing_config.publish_in_observation:
        updated_view = dict(initial_view)
        updated_view["physical_form_route"] = route_decision.public_observation_hint(
            vla_available=vla_ready
        )
        return updated_view
    return initial_view


def _verify_body_control_capabilities(episode: Any) -> None:
    """Confirm the bound episode exposes required body-control action capabilities."""

    from alphacore.environments.robotics.protocol import require_action_capabilities

    from alphaapollo.domains.robotics.runtime import read_robot_action_capabilities
    from alphaapollo.domains.robotics.tools.control_body import CONTROL_BODY_ACTION_REQUIREMENTS

    require_action_capabilities(
        CONTROL_BODY_ACTION_REQUIREMENTS,
        read_robot_action_capabilities(episode),
    )


def _prepare_workspace_if_present(env: Any, session: EnvironmentSession) -> None:
    """Prepare the optional episode workspace with its bounded setup timeout."""

    if env._readonly_workspace is None:
        return
    # Setting up the container may take longer than one tool call on a
    # loaded host; the workspace bounds it (setup_timeout_s).
    setup_s = getattr(env._readonly_workspace, "setup_timeout_s", None)
    timeout_s = env._tool_timeout_s
    if setup_s is not None and timeout_s is not None:
        timeout_s = max(timeout_s, setup_s)
    env._readonly_workspace.prepare(session.execution_context(timeout_s=timeout_s))


def init_environment(env: Any, context: EnvironmentContext) -> EnvironmentInitResult:
    """Reset the bound episode, prepare optional workspace, and emit opening input."""

    if env._session is not None or env._closed:
        raise EnvironmentLifecycleError(f"init requires created state, got {env.state.value}")
    if context.user_prompt != env._instruction:
        raise ValueError("environment user_prompt must match the bound episode instruction")
    if context.task_id is not None and context.task_id != env._task_id:
        raise ValueError("environment task_id must match the bound episode task_id")
    session = EnvironmentSession(
        session_id=context.session_id,
        actor=context.actor,
        branch_id=context.branch_id,
    )
    session.activate()
    env._session = session
    try:
        _prepare_workspace_if_present(env, session)
        reset = env._episode.reset()
        if env._receipt_hints is not None:
            env._receipt_hints.reset()
        if reset.status.done:
            raise RuntimeError("robot episode reset returned an already-terminal status")
        if env._body_control:
            _verify_body_control_capabilities(env._episode)
        if env._action_feedback is not None:
            env._action_feedback.reset()
            env._feedback_observation = reset.observation
        env._steps_used = reset.status.episode_steps_used
        public_observation = reset.observation
        image_blocks = (
            load_images(env, public_observation)
            if env._toolset is None
            else env._toolset.image_blocks(public_observation, None, env._load_artifact)
        )
        initial_observation = build_observation_payload(
            env,
            None,
            observation=public_observation,
            environment_terminated=False,
            environment_success=None,
            next_action_required=True,
        )
        env._add_observation_context(initial_observation, public_observation)
        if env._prompt_layers is not None:
            initial_observation["prompt_layers"] = _build_prompt_layers_context(
                env, public_observation
            )
        if env._harness is not None:
            env._harness.start(
                instruction=env._instruction,
                payload=initial_observation,
                observation=public_observation,
                context=initial_observation.get("prompt_layers"),
            )
            pointer = env._harness.take_image_pointer()
            if pointer is not None and image_blocks:
                image_blocks = (pointer, *image_blocks)
        initial_view = (
            initial_observation
            if env._toolset is None
            else env._toolset.initial_text(public_observation, initial_observation)
        )
        if env._physical_form_routing_config is not None:
            initial_view = _apply_opening_physical_form_route(env, initial_view)
        if env._workflow_control is not None:
            try:
                env._workflow_control.reset(
                    instruction=env._instruction,
                    initial_arms=initial_view.get("arms")
                    if isinstance(initial_view, Mapping)
                    else None,
                )
                set_budget = getattr(env._workflow_control, "set_step_budget", None)
                if callable(set_budget):
                    set_budget(env._max_episode_steps)
            except Exception as exc:  # noqa: BLE001 - control plane must fail open
                handle_workflow_control_error(env, "reset", exc)
        observation_text = format_observation(initial_view)
        model_content = initial_model_content(
            instruction=env._instruction,
            observation_text=observation_text,
            image_blocks=image_blocks,
        )
        ensure_safe_environment_input(
            {"model_input": {"role": "environment", "content": model_content}}
        )
    except Exception as exc:
        if env._readonly_workspace is not None:
            try:
                env._readonly_workspace.close()
            except Exception as cleanup_error:
                session.cleanup_errors.append(str(cleanup_error))
        session.fail(TERMINATION_INTERNAL)
        env._recorder.emit(
            EnvironmentEventKind.FAILED,
            session,
            {"stage": "init", "error_type": type(exc).__name__},
        )
        raise
    env._recorder.record_initialization(
        session,
        task_id=env._task_id,
        benchmark=env._benchmark,
        observation_text=observation_text,
        observation=public_observation,
    )
    return EnvironmentInitResult(
        observation=model_content,
        metadata=input_metadata(env, session, initial_observation),
    )


def build_current_input(env: Any) -> EnvironmentInitResult:
    """Project the live episode for another agent without resetting its state.

    The caller borrows this Environment; it does not acquire another reset
    or cleanup right. Observation history and the last public tool feedback
    remain attached to the same episode.
    """

    session = env._require_session()
    observation, status = env._observe_episode()
    if status.done:
        raise EnvironmentLifecycleError("cannot start another agent on a terminal episode")
    feedback = env._feedback
    payload = build_observation_payload(
        env,
        feedback.outcome if feedback is not None else None,
        request=feedback.request if feedback is not None else None,
        observation=observation,
        environment_terminated=False,
        environment_success=None,
        next_action_required=True,
    )
    env._add_observation_context(payload, observation)
    if env._action_feedback is not None:
        env._feedback_observation = observation
        if env._last_action_feedback is not None:
            from alphaapollo.domains.robotics.environment.projection import attach_action_feedback

            pending = env._pending_action_feedback
            if pending is not None:
                request = pending.request
                payload.setdefault("tool", {"tool_id": request.tool_id, "call_id": request.call_id})
            attach_action_feedback(payload, env._last_action_feedback)
    if env._initial_prompt_context is not None:
        payload["prompt_layers"] = deepcopy(env._initial_prompt_context)
    if env._toolset is not None:
        observation_text = format_observation(env._toolset.initial_text(observation, payload))
        image_blocks = env._toolset.image_blocks(observation, None, env._load_artifact)
    else:
        observation_text = format_observation(payload)
        image_blocks = load_images(env, observation)
    return EnvironmentInitResult(
        observation=initial_model_content(
            instruction=env._instruction,
            observation_text=observation_text,
            image_blocks=image_blocks,
        ),
        metadata=input_metadata(env, session, payload),
    )


def close_environment(env: Any) -> None:
    """Close owned tool/episode/workspace resources and emit the CLOSED event."""

    if env._closed:
        if env._readonly_workspace is not None:
            # A failed engine cleanup stays visible and can be retried even
            # after the native episode/session have already closed.
            env._readonly_workspace.close()
        return
    env._closed = True
    if env._observation_tools is not None:
        env._observation_tools.close()
    if env._feedback_artifacts is not None:
        env._feedback_artifacts.close()
    session = env._session
    cleanup_errors = session.cleanup_errors if session is not None else []
    if env._harness is not None and env._workspace_archive_dir is not None:
        # Archive before the workspace container and its files are removed.
        target = Path(env._workspace_archive_dir) / env._environment_execution_id
        env._harness.export(target)
    if env._harness is not None:
        env._harness.report_incomplete()
    try:
        close = getattr(env._tool_bridge, "close", None)
        if callable(close):
            close()
    except Exception as exc:  # noqa: BLE001 - later cleanup must still run
        cleanup_errors.append(f"{type(exc).__name__}: tool bridge cleanup failed")
        logger.exception("tool bridge cleanup failed before environment close")
    try:
        env._episode.close()
    except Exception as exc:  # noqa: BLE001 - the session must still close
        cleanup_errors.append(f"{type(exc).__name__}: episode cleanup failed")
        logger.exception("episode cleanup failed before environment close")
    if session is not None and session.state is not EnvironmentState.CLOSED:
        session.close()
    env._recorder.emit(
        EnvironmentEventKind.CLOSED,
        session,
        {
            "cleanup_errors": list(cleanup_errors),
            "event_errors": list(session.event_errors) if session is not None else [],
            **(
                {env._workspace_evidence_key: env._readonly_workspace.execution_evidence}
                if env._readonly_workspace is not None
                else {}
            ),
        },
    )
