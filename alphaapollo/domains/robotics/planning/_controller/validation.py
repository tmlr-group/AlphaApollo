# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Reset provenance, backend invariant auditing, and public DriverRequest projection."""

from __future__ import annotations

from collections.abc import Mapping

from alphacore.environments.robotics.protocol import RobotBackend
from alphacore.environments.robotics.schemas import (
    EpisodeResetContext,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
    to_public_robot_observation,
)

from alphaapollo.domains.robotics.planning._controller.schemas import (
    _ZERO_SETTLING_BENCHMARKS,
    DriverRequest,
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeSpec,
    _EpisodeEvidenceError,
    _EpisodeProtocolError,
)
from alphaapollo.domains.robotics.planning.interaction import EpisodeInteraction

_NON_TERMINAL_STATE = (False, False, None, None)


def _backend_terminal_state(
    backend: RobotBackend,
) -> tuple[bool, bool, bool | None, str | None]:
    return (
        backend.terminated,
        backend.truncated,
        backend.success,
        backend.termination_reason,
    )


def _transition_terminal_state(
    transition: RobotTransition,
) -> tuple[bool, bool, bool | None, str | None]:
    return (
        transition.terminated,
        transition.truncated,
        transition.success,
        transition.termination_reason,
    )


def _classify_backend_terminal(
    *,
    benchmark: str,
    success: bool | None,
    terminated: bool,
    truncated: bool,
    termination_reason: str | None,
    horizon_exhausted: bool,
) -> tuple[EpisodeOutcome, str] | None:
    """Classify the Backend oracle without depending on a Driver execution mode."""

    if success is True:
        return EpisodeOutcome.SUCCESS, termination_reason or "task_success"
    if benchmark == "robodojo" and (terminated or truncated):
        # Native completion can be a measured failure; the episode owner
        # verifies the flushed native result during finalization.
        return EpisodeOutcome.FAILURE, termination_reason or "native_terminal"
    if benchmark == "robopaint" and terminated:
        # The simulator scored the sheet that was handed in and it did not pass.
        return EpisodeOutcome.FAILURE, termination_reason or "graded_failure"
    if not (terminated or truncated):
        return None
    if (
        benchmark in {"robocasa", "vlabench"}
        and horizon_exhausted
        and truncated
        and success is False
        and termination_reason == "native_horizon"
    ):
        return None
    raise _EpisodeProtocolError(
        "backend terminated without benchmark success before the evaluator-owned policy horizon",
        stage=EpisodeFailureStage.POLICY,
    )


def _instruction(task: RobotTask, observation: RobotObservation) -> str:
    if task.benchmark not in _ZERO_SETTLING_BENCHMARKS:
        return task.instruction
    state = observation.state
    instruction = state.get("instruction") if isinstance(state, Mapping) else None
    if not isinstance(instruction, str) or not instruction.strip():
        raise _EpisodeProtocolError(
            f"{task.benchmark} reset requires its actual public instruction",
            stage=EpisodeFailureStage.RESET,
        )
    return instruction


def _public_driver_request(
    spec: EpisodeSpec,
    observation: RobotObservation,
    *,
    remaining_policy_steps: int,
    call_index: int,
    episode_execution_id: str,
) -> DriverRequest:
    """Project private evaluator state onto the only object a Driver receives."""

    try:
        public_observation = to_public_robot_observation(observation)
    except (TypeError, ValueError) as exc:
        raise _EpisodeProtocolError(
            f"Backend observation cannot satisfy the public Driver contract: {exc}",
            stage=EpisodeFailureStage.DRIVER,
        ) from exc
    return DriverRequest(
        episode_id=spec.episode_id,
        instruction=_instruction(spec.task, observation),
        suite=spec.suite,
        task_index=spec.task_index,
        rollout_index=spec.rollout_index,
        initial_state_index=spec.initial_state_index,
        observation=public_observation,
        prediction_horizon=spec.prediction_horizon,
        remaining_policy_steps=remaining_policy_steps,
        call_index=call_index,
        episode_execution_id=episode_execution_id,
    )


def _validate_step_count(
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


def _validate_backend_state(
    backend: RobotBackend,
    *,
    expected_steps: int,
    expected_observation: RobotObservation,
    expected_terminal: tuple[bool, bool, bool | None, str | None],
    observation_error: str,
    terminal_error: str,
    stage: EpisodeFailureStage = EpisodeFailureStage.DRIVER,
) -> None:
    """Verify authoritative Backend step count, observation, and terminal state."""

    _validate_step_count(backend, expected_steps=expected_steps, stage=stage)
    observed = backend.observe()
    if not isinstance(observed, RobotObservation) or observed != expected_observation:
        raise _EpisodeProtocolError(observation_error, stage=stage)
    if _backend_terminal_state(backend) != expected_terminal:
        raise _EpisodeProtocolError(terminal_error, stage=stage)


def _validate_interaction_matches_backend(
    interaction: EpisodeInteraction,
    backend: RobotBackend,
) -> None:
    """Detect raw Backend mutation that bypassed the interaction ledger."""

    interaction.raise_if_fatal()
    expected_terminal = (
        _transition_terminal_state(interaction.actions[-1].transition)
        if interaction.actions
        else _NON_TERMINAL_STATE
    )
    _validate_backend_state(
        backend,
        expected_steps=interaction.raw_step_origin + interaction.policy_steps,
        expected_observation=interaction.observation,
        expected_terminal=expected_terminal,
        observation_error="raw Backend observation changed outside EpisodeInteraction",
        terminal_error="raw Backend terminal state changed outside EpisodeInteraction",
    )


def _validate_driver_did_not_mutate_backend(
    backend: RobotBackend,
    *,
    expected_steps: int,
    expected_observation: RobotObservation,
) -> None:
    """Enforce that Drivers produce decisions and never execute the Backend."""

    _validate_backend_state(
        backend,
        expected_steps=expected_steps,
        expected_observation=expected_observation,
        expected_terminal=_NON_TERMINAL_STATE,
        observation_error="driver.decide() mutated the authoritative Backend observation",
        terminal_error="driver.decide() mutated authoritative Backend terminal state",
    )


def _validate_auditable_method_budget(evidence: Mapping[str, object]) -> None:
    budget = evidence.get("method_budget")
    if not isinstance(budget, Mapping):
        raise _EpisodeEvidenceError(
            "METHOD_BUDGET_EXHAUSTED requires method_budget evidence",
            stage=EpisodeFailureStage.DRIVER,
        )
    if set(budget) != {"kind", "limit", "used", "exhausted"}:
        raise _EpisodeEvidenceError(
            "method_budget evidence must contain kind, limit, used, and exhausted",
            stage=EpisodeFailureStage.DRIVER,
        )
    limit = budget["limit"]
    used = budget["used"]
    # A turn budget stops exactly at its limit; a context budget is exhausted once
    # the counted prompt no longer fits the declared context window.
    if (
        budget["kind"] not in ("agent_turns", "environment_turns", "context_tokens")
        or isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit <= 0
        or isinstance(used, bool)
        or not isinstance(used, int)
        or (used < limit if budget["kind"] == "context_tokens" else used != limit)
        or budget["exhausted"] is not True
    ):
        raise _EpisodeEvidenceError(
            "method_budget does not prove exhaustion of the declared method budget",
            stage=EpisodeFailureStage.DRIVER,
        )


def _require_reset_mapping(
    info: Mapping[str, object],
    key: str,
    *,
    label: str | None = None,
) -> Mapping[str, object]:
    name = label or key
    if key not in info:
        raise _EpisodeEvidenceError(f"formal reset evidence is missing {name}")
    value = info[key]
    if not isinstance(value, Mapping):
        raise _EpisodeProtocolError(
            f"formal reset {name} must be a mapping",
            stage=EpisodeFailureStage.RESET,
        )
    return value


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

    # OpenPI samples a stream and checks success only after policy actions.
    if spec.task.benchmark != "robocasa":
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

    lifecycle = _require_reset_mapping(info, "seed_lifecycle")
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

    environment = _require_reset_mapping(info, "environment", label="environment identity")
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

    provenance = _require_reset_mapping(info, "runtime_provenance")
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
