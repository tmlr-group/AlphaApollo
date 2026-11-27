# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Live EpisodeResult serialization (schema-v5 payload) and in-memory projection."""

from __future__ import annotations

from typing import Any

from alphacore.environments.robotics.schemas import PublicRobotObservation

from alphaapollo.domains.robotics.planning._manifests.models import EpisodeProjection
from alphaapollo.domains.robotics.planning._manifests.schema import (
    ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
    is_non_empty_string,
)
from alphaapollo.domains.robotics.planning.controller import (
    DriverRequest,
    EpisodeResult,
    EpisodeValidity,
)
from alphaapollo.reasoning._immutable import _thaw_json


def build_episode_evidence_payload(
    result: EpisodeResult,
    *,
    evaluator_identity: str,
) -> dict[str, Any]:
    """Project one in-memory Episode into the established schema-v5 payload."""

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    if not is_non_empty_string(evaluator_identity):
        raise ValueError("evaluator_identity must be a non-empty string")
    return {
        "episode_evidence_schema_version": ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION,
        "evaluator_identity": evaluator_identity,
        "execution": {
            "schema_version": 2 if result.execution_evidence else 1,
            "episode_execution_id": result.episode_execution_id,
            "retry_ordinal": result.retry_ordinal,
            "coverage": "partial" if result.episode_execution_id else "unavailable",
            "unavailable": [
                "unreported_remote_model_execution",
                "earlier_retries",
                "external_ingress",
            ],
            "boundaries": _thaw_json(result.execution_evidence),
        },
        "episode": result.spec.to_dict(),
        "reset": None if result.reset is None else result.reset.to_dict(),
        "result": {
            "validity": result.validity.value,
            "outcome": None if result.outcome is None else result.outcome.value,
            "correct": result.correct,
            "failure_stage": (None if result.failure_stage is None else result.failure_stage.value),
            "terminal_reason": result.terminal_reason,
            "policy_steps": result.policy_steps,
            "error": result.error,
        },
        "actions": [
            {
                "phase": action.phase.value,
                "phase_index": action.phase_index,
                "action": action.action.to_dict(),
                "steps_before": action.steps_before,
                "transition": action.transition.to_dict(),
            }
            for action in result.actions
        ],
        "action_attempts": [
            {
                "phase": attempt.phase.value,
                "phase_index": attempt.phase_index,
                "action": attempt.action.to_dict(),
                "steps_before": attempt.steps_before,
                "steps_after": attempt.steps_after,
                "consumed": attempt.consumed,
                "transition": (
                    None if attempt.transition is None else attempt.transition.to_dict()
                ),
                "error": attempt.error,
                "backend_entered": attempt.backend_entered,
                "failure_stage": attempt.failure_stage,
                "action_attempt_id": (
                    f"{result.episode_execution_id}/action/{index}"
                    if result.episode_execution_id is not None
                    else None
                ),
            }
            for index, attempt in enumerate(result.action_attempts)
        ],
        "driver_attempts": [
            {
                "request": _driver_request_payload(attempt.request),
                "execution": {
                    "episode_execution_id": attempt.request.episode_execution_id,
                    "driver_call_id": (
                        f"{attempt.request.episode_execution_id}/driver/{attempt.request.call_index}"
                        if attempt.request.episode_execution_id is not None
                        else None
                    ),
                },
                "decision": (
                    None
                    if attempt.decision is None
                    else {
                        "actions": [action.to_dict() for action in attempt.decision.actions],
                        "stop_reason": (
                            None
                            if attempt.decision.stop_reason is None
                            else attempt.decision.stop_reason.value
                        ),
                        "usage": dict(attempt.decision.usage),
                        "evidence": _thaw_json(attempt.decision.evidence),
                    }
                ),
                "executed_actions": attempt.executed_actions,
                "discarded_actions": _driver_discarded_actions(attempt),
                "error": attempt.error,
            }
            for attempt in result.driver_attempts
        ],
    }


def project_episode_result(result: EpisodeResult) -> EpisodeProjection:
    """Return the scoring projection of a validated in-memory Episode result."""

    if not isinstance(result, EpisodeResult):
        raise TypeError("result must be an EpisodeResult")
    usage: dict[str, int] = {}
    for attempt in result.driver_attempts:
        if attempt.decision is None:
            continue
        for key, value in attempt.decision.usage.items():
            usage[key] = usage.get(key, 0) + value
    invalid_reason = None
    if result.validity is not EpisodeValidity.VALID:
        invalid_reason = result.error or result.terminal_reason
    spec = result.spec
    return EpisodeProjection(
        episode_id=spec.episode_id,
        reset_seed=spec.reset_seed,
        profile_id=spec.profile_id,
        profile_digest=spec.profile_digest,
        suite=spec.suite,
        task_uid=spec.task_uid,
        task_index=spec.task_index,
        rollout_index=spec.rollout_index,
        initial_state_index=spec.initial_state_index,
        driver_identity=spec.driver_identity,
        requested_scope=spec.requested_scope,
        run_manifest_digest=spec.run_manifest_digest,
        formal_scope=spec.formal_scope,
        validity=result.validity.value,
        invalid_reason=invalid_reason,
        outcome=None if result.outcome is None else result.outcome.value,
        failure_stage=None if result.failure_stage is None else result.failure_stage.value,
        terminal_reason=result.terminal_reason,
        error=result.error,
        correct=result.correct,
        policy_steps=result.policy_steps,
        driver_calls=len(result.driver_attempts),
        action_calls=len(result.action_attempts),
        action_failures=sum(attempt.error is not None for attempt in result.action_attempts),
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )


def _driver_discarded_actions(attempt: object) -> int | None:
    decision = getattr(attempt, "decision", None)
    if decision is None:
        return None
    if decision.evidence.get("execution_mode") == "interactive":
        return 0
    return len(decision.actions) - attempt.executed_actions


def _driver_request_payload(request: DriverRequest) -> dict[str, Any]:
    if not isinstance(request, DriverRequest):
        raise TypeError("Driver evidence request must be a DriverRequest")
    return {
        "episode_id": request.episode_id,
        "instruction": request.instruction,
        "suite": request.suite,
        "task_index": request.task_index,
        "rollout_index": request.rollout_index,
        "initial_state_index": request.initial_state_index,
        "observation": public_observation_payload(request.observation),
        "prediction_horizon": request.prediction_horizon,
        "remaining_policy_steps": request.remaining_policy_steps,
        "call_index": request.call_index,
    }


def public_observation_payload(observation: PublicRobotObservation) -> dict[str, Any]:
    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    proprioception = observation.proprioception
    proprioception_payload = None
    if proprioception is not None:
        proprioception_payload = {
            name: list(value)
            for name in (
                "joint_positions_rad",
                "gripper_joint_positions_m",
                "end_effector_position_m",
                "end_effector_quaternion_xyzw",
            )
            if (value := getattr(proprioception, name)) is not None
        }
        proprioception_payload["end_effector_frame"] = proprioception.end_effector_frame
        if proprioception.gripper_closed is not None:
            proprioception_payload["gripper_closed"] = proprioception.gripper_closed
    return {
        "rgb_views": [
            {
                "name": view.name,
                "role": view.role.value,
                "orientation": None if view.orientation is None else view.orientation.value,
                "image_handle": {
                    "artifact_id": view.artifact_ref.id,
                    "media_type": view.artifact_ref.type,
                },
            }
            for view in observation.rgb_views
        ],
        "proprioception": proprioception_payload,
    }
