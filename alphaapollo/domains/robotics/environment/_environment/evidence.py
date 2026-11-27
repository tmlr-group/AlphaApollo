# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Thread-safe execution-evidence snapshots and step-level ledger recording."""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from alphaapollo.domains.robotics.environment._environment.setup import TERMINATION_INTERNAL
from alphaapollo.tool_execution.environments.base import EnvironmentTransition

_FACADE_MODULE_NAME = "alphaapollo.domains.robotics.environment.environment"


def _deepcopy(value: Any) -> Any:
    """Resolve ``deepcopy`` via the facade module when loaded so test overrides apply."""

    facade = sys.modules.get(_FACADE_MODULE_NAME)
    copy_fn = getattr(facade, "deepcopy", copy.deepcopy) if facade is not None else copy.deepcopy
    return copy_fn(value)


def publish_execution_turn(env: Any, evidence: dict[str, Any]) -> None:
    """Replace one immutable published row at an observed boundary."""

    row = _deepcopy(evidence)
    with env._execution_lock:
        env._execution_turns[evidence["environment_turn"] - 1] = row


def build_execution_evidence(env: Any) -> dict[str, Any]:
    """Snapshot C-observed facts; caller copies cannot mutate the live ledger.

    This is also available after close or a failed Runtime invocation. A
    dispatch return does not prove entry into any B-owned handler/model.
    """

    # Published rows never mutate. Copy references under the short lock,
    # then copy their payload outside it; a timed-out caller never waits
    # for the Environment/tool worker to finish.
    with env._execution_lock:
        turns = list(env._execution_turns)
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
        "turns": _deepcopy(turns),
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
        evidence["physical_form_routing"] = _deepcopy(env._physical_form_routing_evidence)
    if env._workflow_control is not None:
        evidence["workflow_control"] = env._workflow_control.snapshot()
    return evidence


def record_step(
    env: Any,
    action: Any,
    *,
    allowed_tool_ids: frozenset[str] | None = None,
    workflow_scope: Mapping[str, Any] | None = None,
    external_rejection: bool = False,
) -> EnvironmentTransition:
    """Record the actual Environment invocation without changing its outcome."""

    session = env._require_session()
    evidence: dict[str, Any] = {
        "session_step_before": session.step_index,
        "scope": _deepcopy(dict(workflow_scope)) if workflow_scope is not None else None,
        "normalization": "unavailable",
        "completion": "pending",
        "structured_turns_before": env._turns_used,
        "structured_turn_limit": env._max_turns,
        "episode_steps_before": env._steps_used,
        "episode_step_limit": env._max_episode_steps,
    }
    with env._execution_lock:
        evidence["environment_turn"] = len(env._execution_turns) + 1
        env._execution_turns.append(_deepcopy(evidence))
    try:
        transition = env._step(
            action,
            allowed_tool_ids=allowed_tool_ids,
            evidence=evidence,
            external_rejection=external_rejection,
        )
    except BaseException as exc:
        evidence["completion"] = "raised"
        evidence["error"] = {"type": type(exc).__name__, "message": str(exc)}
        publish_execution_turn(env, evidence)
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
            evidence[field] = _deepcopy(transition.metadata[field])
    if transition.termination_reason == TERMINATION_INTERNAL:
        evidence["error"] = _deepcopy(transition.metadata["internal_error"])
    if env._harness is not None:
        env._harness.turn(evidence, transition, env._harness_observation)
        env._harness_observation = None
        pointer = env._harness.take_image_pointer()
        feedback = env._feedback
        if pointer is not None and feedback is not None and feedback.image_blocks:
            # Frames are written only by a step that also set this turn's feedback.
            env._feedback = replace(feedback, image_blocks=(pointer, *feedback.image_blocks))
    publish_execution_turn(env, evidence)
    return replace(
        transition,
        metadata={
            **transition.metadata,
            "robotics_execution": {
                "schema_version": 1,
                "episode_execution_id": env._episode_execution_id,
                "environment_execution_id": env._environment_execution_id,
                "turn": _deepcopy(evidence),
                "boundaries": env._boundary_journal.snapshot(),
            },
        },
    )
