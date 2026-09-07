# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Reset evidence validation and settling action execution."""

from __future__ import annotations

from collections.abc import Mapping

from alphaapollo.common.execution.robotics.protocol import (
    RobotBackend,
)
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTransition,
)
from alphaapollo.reasoning.robotics._controller.contracts import (
    ActionAttemptEvidence,
    ActionEvidence,
    ActionPhase,
    EpisodeFailureStage,
    EpisodeSpec,
    _EpisodeEvidence,
    _EpisodeEvidenceError,
    _EpisodeProtocolError,
)
from alphaapollo.reasoning.robotics.interaction import EpisodeInteraction


def prepare_episode(backend: RobotBackend, evidence: _EpisodeEvidence) -> EpisodeInteraction:
    """Reset, validate, and settle an Episode while retaining partial failure evidence."""

    spec = evidence.spec
    reset_context = EpisodeResetContext(
        episode_id=spec.episode_id,
        initial_state_index=spec.initial_state_index,
        simulator_seed=spec.reset_seed,
    )
    candidate_reset = backend.reset(spec.task, reset_context)
    if not isinstance(candidate_reset, RobotResetResult):
        raise _EpisodeProtocolError(
            "backend.reset() must return RobotResetResult", stage=EpisodeFailureStage.RESET
        )
    evidence.reset = candidate_reset
    _validate_backend_state(backend, expected_steps=0, stage=EpisodeFailureStage.RESET)
    observed = backend.observe()
    if not isinstance(observed, RobotObservation) or observed != evidence.reset.observation:
        raise _EpisodeProtocolError(
            "backend.observe() must reproduce the reset observation",
            stage=EpisodeFailureStage.RESET,
        )
    if backend.terminated or backend.truncated or backend.success is not None:
        raise _EpisodeProtocolError(
            "reset must be non-terminal with unknown success", stage=EpisodeFailureStage.RESET
        )
    if spec.formal_scope:
        _validate_formal_reset_evidence(spec, evidence.reset, reset_context)
    observation = evidence.reset.observation
    evidence.stage = EpisodeFailureStage.SETTLING
    for index in range(spec.settling_steps):
        action_evidence, transition = _execute_settling_action(
            backend,
            spec.settling_action,
            phase_index=index,
            attempts=evidence.action_attempts,
        )
        evidence.actions.append(action_evidence)
        observation = transition.observation
        if transition.done or transition.success is not None:
            raise _EpisodeProtocolError(
                "settling must not terminate or decide benchmark success",
                stage=EpisodeFailureStage.SETTLING,
            )
    return EpisodeInteraction(
        backend=backend,
        task=spec.task,
        reset_context=reset_context,
        reset=evidence.reset,
        observation=observation,
        policy_horizon=spec.policy_horizon,
    )


def _validate_formal_reset_evidence(
    spec: EpisodeSpec,
    reset: RobotResetResult,
    context: EpisodeResetContext,
) -> None:
    """Reject formal Episodes whose reset provenance cannot be audited."""

    info = reset.info
    expected_context = context.to_dict()
    if "reset_context" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing reset_context")
    if info["reset_context"] != expected_context:
        raise _EpisodeProtocolError(
            "formal reset evidence reset_context does not match the scheduled Episode",
            stage=EpisodeFailureStage.RESET,
        )

    if "initial_success" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing initial_success")
    if info["initial_success"] is not False:
        raise _EpisodeProtocolError(
            "formal reset evidence must record initial_success=false",
            stage=EpisodeFailureStage.RESET,
        )

    if "initial_states_available" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing initial_states_available")
    available = info["initial_states_available"]
    if (
        isinstance(available, bool)
        or not isinstance(available, int)
        or available <= spec.initial_state_index
    ):
        raise _EpisodeProtocolError(
            "formal reset selected an unavailable Initial State",
            stage=EpisodeFailureStage.RESET,
        )

    if "seed_lifecycle" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing seed_lifecycle")
    lifecycle = info["seed_lifecycle"]
    if not isinstance(lifecycle, Mapping):
        raise _EpisodeProtocolError(
            "formal reset seed_lifecycle must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    missing_lifecycle = sorted(
        {
            "simulator_seed_applied",
            "environment_reused",
            "seed_scope",
        }
        - set(lifecycle)
    )
    if missing_lifecycle:
        raise _EpisodeEvidenceError(
            f"formal reset seed_lifecycle is missing fields: {missing_lifecycle}"
        )
    applied = lifecycle["simulator_seed_applied"]
    reused = lifecycle["environment_reused"]
    seed_scope = lifecycle["seed_scope"]
    if not isinstance(applied, bool) or not isinstance(reused, bool):
        raise _EpisodeProtocolError(
            "formal reset seed_lifecycle application and reuse flags must be booleans",
            stage=EpisodeFailureStage.RESET,
        )
    if seed_scope != spec.simulator_seed_scope:
        raise _EpisodeProtocolError(
            "formal reset seed_scope does not match the evaluation Profile",
            stage=EpisodeFailureStage.RESET,
        )
    if seed_scope == "task_environment":
        expected_applied = spec.rollout_index == 0
        expected_reused = spec.rollout_index > 0
        if applied is not expected_applied or reused is not expected_reused:
            raise _EpisodeProtocolError(
                "formal task_environment seed evidence must apply the seed only for "
                "rollout 0 and reuse that Task environment for later rollouts",
                stage=EpisodeFailureStage.RESET,
            )
    if seed_scope == "episode" and not applied:
        raise _EpisodeProtocolError(
            "formal per-Episode seed evidence must apply the Simulator seed at reset",
            stage=EpisodeFailureStage.RESET,
        )

    if "environment" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing environment identity")
    environment = info["environment"]
    if not isinstance(environment, Mapping):
        raise _EpisodeProtocolError(
            "formal reset environment identity must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    expected_environment = {
        "benchmark": spec.task.benchmark,
        "task_id": spec.task.task_id,
        "environment_version": spec.task.environment_version,
        "reset_context": expected_context,
        "seed_lifecycle": lifecycle,
    }
    for key, expected in expected_environment.items():
        if key not in environment:
            raise _EpisodeEvidenceError(f"formal reset environment evidence is missing {key!r}")
        if environment[key] != expected:
            raise _EpisodeProtocolError(
                f"formal reset environment evidence {key!r} does not match the Episode",
                stage=EpisodeFailureStage.RESET,
            )

    if "runtime_provenance" not in info:
        raise _EpisodeEvidenceError("formal reset evidence is missing runtime_provenance")
    provenance = info["runtime_provenance"]
    if not isinstance(provenance, Mapping):
        raise _EpisodeProtocolError(
            "formal reset runtime_provenance must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    source_revision = spec.task.backend_metadata.get("source_revision")
    if not isinstance(source_revision, str) or not source_revision.strip():
        raise _EpisodeEvidenceError("formal task evidence is missing a prepared source_revision")
    for key in ("benchmark", "revision"):
        if key not in provenance:
            raise _EpisodeEvidenceError(f"formal runtime_provenance is missing {key!r}")
    if provenance["benchmark"] != spec.task.benchmark:
        raise _EpisodeProtocolError(
            "formal runtime benchmark does not match the prepared task benchmark",
            stage=EpisodeFailureStage.RESET,
        )
    if provenance["revision"] != source_revision:
        raise _EpisodeProtocolError(
            "formal runtime revision does not match the prepared task source_revision",
            stage=EpisodeFailureStage.RESET,
        )


def _validate_backend_state(
    backend: RobotBackend,
    *,
    expected_steps: int,
    stage: EpisodeFailureStage,
) -> None:
    if backend.steps_used != expected_steps:
        raise _EpisodeProtocolError(
            f"backend cumulative steps must be {expected_steps}, got {backend.steps_used}",
            stage=stage,
        )


def _execute_settling_action(
    backend: RobotBackend,
    action: RobotAction,
    *,
    phase_index: int,
    attempts: list[ActionAttemptEvidence],
) -> tuple[ActionEvidence, RobotTransition]:
    before = backend.steps_used
    transition: RobotTransition | None = None
    try:
        candidate = backend.execute(action)
        if not isinstance(candidate, RobotTransition):
            raise _EpisodeProtocolError(
                "backend.execute() must return RobotTransition", stage=EpisodeFailureStage.SETTLING
            )
        transition = candidate
        after = backend.steps_used
        if after != before + 1 or transition.steps_used != after:
            raise _EpisodeProtocolError(
                "each native Action must advance cumulative Backend steps exactly once",
                stage=EpisodeFailureStage.SETTLING,
            )
        if (
            transition.terminated != backend.terminated
            or transition.truncated != backend.truncated
            or transition.success != backend.success
            or transition.termination_reason != backend.termination_reason
        ):
            raise _EpisodeProtocolError(
                "RobotTransition disagrees with authoritative Backend state",
                stage=EpisodeFailureStage.SETTLING,
            )
    except Exception as exc:
        attempts.append(
            ActionAttemptEvidence(
                phase=ActionPhase.SETTLING,
                phase_index=phase_index,
                action=action,
                steps_before=before,
                steps_after=_backend_steps_after_failure(backend),
                transition=transition,
                error=f"{type(exc).__name__}: {exc}",
            )
        )
        raise

    evidence = ActionEvidence(
        phase=ActionPhase.SETTLING,
        phase_index=phase_index,
        action=action,
        steps_before=before,
        transition=transition,
    )
    attempts.append(
        ActionAttemptEvidence(
            phase=ActionPhase.SETTLING,
            phase_index=phase_index,
            action=action,
            steps_before=before,
            steps_after=after,
            transition=transition,
            error=None,
        )
    )
    return evidence, transition


def _backend_steps_after_failure(backend: RobotBackend) -> int | None:
    try:
        return backend.steps_used
    except Exception:  # noqa: BLE001 - preserve the original execution failure
        return None
