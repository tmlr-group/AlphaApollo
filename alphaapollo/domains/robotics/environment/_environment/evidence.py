# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Thread-safe execution-evidence snapshots and step-level ledger recording."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from threading import Lock
from typing import Any

from alphaapollo.domains.robotics.environment._environment.feedback import PendingActionFeedback
from alphaapollo.domains.robotics.environment._environment.setup import TERMINATION_INTERNAL
from alphaapollo.domains.robotics.environment._recording import (
    capture_tool_error,
    capture_tool_request,
)
from alphaapollo.tool_execution import ToolError, ToolRequest
from alphaapollo.tool_execution.environments.base import EnvironmentTransition

logger = logging.getLogger(__name__)


def record_normalization_evidence(env: Any, projected: Any, evidence: dict[str, Any]) -> None:
    """Record first-pass action normalization into the turn ledger before dispatch gates."""

    if isinstance(projected, ToolRequest):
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


def handle_workflow_control_error(env: Any, stage: str, exc: Exception) -> None:
    """Fail open on a workflow-control exception, record it, and disable for this episode."""

    errors = getattr(env, "_workflow_control_errors", None)
    if isinstance(errors, list):
        errors.append(
            {
                "stage": stage,
                "type": type(exc).__name__,
                "message": str(exc)[:200],
            }
        )
    logger.warning(
        "workflow_control raised %s at %s; failing open and disabling for this episode",
        type(exc).__name__,
        stage,
        exc_info=True,
    )
    env._workflow_control = None


class ExecutionTurnLedger:
    """Own the sequence and immutable published snapshots of environment turns."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._turns: list[dict[str, Any]] = []

    def start_turn(self, evidence: dict[str, Any]) -> None:
        """Assign the next occurrence number and publish its initial state."""

        with self._lock:
            evidence["environment_turn"] = len(self._turns) + 1
            self._turns.append(deepcopy(evidence))

    def publish(self, evidence: dict[str, Any]) -> None:
        """Replace one published row without exposing the caller's mutable state."""

        row = deepcopy(evidence)
        with self._lock:
            self._turns[evidence["environment_turn"] - 1] = row

    def snapshot(self) -> list[dict[str, Any]]:
        # Published rows never mutate. Copy references under the short lock,
        # then copy payloads outside it so a worker can publish while we copy.
        with self._lock:
            turns = list(self._turns)
        return deepcopy(turns)


def build_execution_evidence(env: Any) -> dict[str, Any]:
    """Snapshot C-observed facts; caller copies cannot mutate the live ledger.

    This is also available after close or a failed Runtime invocation. A
    dispatch return does not prove entry into any B-owned handler/model.
    """

    evidence: dict[str, Any] = {
        "schema_version": 1,
        "episode_execution_id": env._episode_execution_id,
        "environment_execution_id": env._environment_execution_id,
        "coverage": "partial",
        "unavailable": [
            "external_ingress",
            "unreported_remote_model_execution",
            "earlier_retries",
        ],
        "turns": env._execution_ledger.snapshot(),
        "boundaries": env._boundary_journal.snapshot(),
    }
    if env._action_feedback is not None:
        evidence["action_feedback"] = env._action_feedback.snapshot()
    if env._readonly_workspace is not None:
        evidence[env._workspace_evidence_key] = env._readonly_workspace.execution_evidence
    if env._robot_relay is not None:
        evidence["robot_relay"] = env._robot_relay.execution_evidence
    if env._harness is not None:
        workspace_evidence = evidence[env._workspace_evidence_key]
        workspace_evidence["harness_errors"] = env._harness.errors
        # False when any receipt, frame or summary could not be written.
        workspace_evidence["harness_complete"] = not workspace_evidence["harness_errors"]
    if env._physical_form_routing_evidence is not None:
        evidence["physical_form_routing"] = deepcopy(env._physical_form_routing_evidence)
    wf_errors = getattr(env, "_workflow_control_errors", None)
    if env._workflow_control is not None:
        try:
            wf_snapshot = env._workflow_control.snapshot()
        except Exception as exc:  # noqa: BLE001 - control plane must fail open
            handle_workflow_control_error(env, "snapshot", exc)
            wf_snapshot = {"disabled_after_error": True}
        if wf_errors:
            wf_snapshot = {**wf_snapshot, "errors": deepcopy(wf_errors)}
        evidence["workflow_control"] = wf_snapshot
    elif wf_errors:
        evidence["workflow_control"] = {
            "disabled_after_error": True,
            "errors": deepcopy(wf_errors),
        }
    return evidence


def record_step(
    env: Any,
    action: Any,
    *,
    allowed_tool_ids: frozenset[str] | None = None,
    workflow_scope: Mapping[str, Any] | None = None,
    external_rejection: bool = False,
    consume_turn: bool = True,
) -> EnvironmentTransition:
    """Record the actual Environment invocation without changing its outcome."""

    session = env._require_session()
    evidence: dict[str, Any] = {
        "session_step_before": session.step_index,
        "scope": deepcopy(dict(workflow_scope)) if workflow_scope is not None else None,
        "normalization": "unavailable",
        "completion": "pending",
        "structured_turns_before": env._turns_used,
        "structured_turn_limit": env._max_turns,
        "episode_steps_before": env._steps_used,
        "episode_step_limit": env._max_episode_steps,
    }
    env._execution_ledger.start_turn(evidence)
    try:
        transition = env._step(
            action,
            allowed_tool_ids=allowed_tool_ids,
            evidence=evidence,
            external_rejection=external_rejection,
            consume_turn=consume_turn,
        )
    except BaseException as exc:
        evidence["completion"] = "raised"
        evidence["error"] = {"type": type(exc).__name__, "message": str(exc)}
        env._execution_ledger.publish(evidence)
        raise
    evidence["structured_turns_after"] = env._turns_used
    evidence["episode_steps_after"] = env._steps_used
    evidence["completion"] = (
        "failed" if transition.termination_reason == TERMINATION_INTERNAL else "returned"
    )
    # The transition's existing request/error payload stays authoritative;
    # this ledger adds only occurrence/scope and observed entry boundaries.
    for field in ("tool_error", "tool_response"):
        if field in transition.metadata:
            evidence[field] = deepcopy(transition.metadata[field])
    if transition.termination_reason == TERMINATION_INTERNAL:
        evidence["error"] = deepcopy(transition.metadata["internal_error"])
    if env._harness is not None:
        env._harness.turn(evidence, transition, env._harness_observation)
        env._harness_observation = None
        pointer = env._harness.take_image_pointer()
        feedback = env._feedback
        if pointer is not None and feedback is not None and feedback.image_blocks:
            # Frames are written only by a step that also set this turn's feedback.
            env._feedback = replace(feedback, image_blocks=(pointer, *feedback.image_blocks))
    env._execution_ledger.publish(evidence)
    return replace(
        transition,
        metadata={
            **transition.metadata,
            "robotics_execution": {
                "schema_version": 1,
                "episode_execution_id": env._episode_execution_id,
                "environment_execution_id": env._environment_execution_id,
                "turn": deepcopy(evidence),
                "boundaries": env._boundary_journal.snapshot(),
            },
        },
    )
