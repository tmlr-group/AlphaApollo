"""Constructed Episode fixtures shared by execution and reset contract tests."""

from __future__ import annotations

from dataclasses import replace

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.reasoning.robotics import (
    DriverDecision,
    EpisodeSpec,
)


def _observation(step: int = 0) -> RobotObservation:
    return RobotObservation(state={"step": step})


def _transition(step: int, *, success: bool | None = None) -> RobotTransition:
    done = success is not None
    return RobotTransition(
        observation=_observation(step),
        steps_used=step,
        terminated=done,
        truncated=False,
        success=success,
        termination_reason="task_success" if success else "failure" if done else None,
    )


def _action(name: str = "move") -> RobotAction:
    return RobotAction(kind=name, provenance={"provider": "test"})


def _spec(**changes: object) -> EpisodeSpec:
    base = EpisodeSpec(
        episode_id="run:suite:000:000",
        profile_id="profile-v1",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="suite:0:task",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        simulator_seed_scope="task_environment",
        settling_action=_action("settle"),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="a" * 64,
        driver_identity="fake-v1",
        task=RobotTask(
            task_id="row-0",
            benchmark="libero",
            instruction="do task",
            environment_version="libero-v1",
            backend_metadata={"source_revision": "b" * 40},
        ),
    )
    return replace(base, **changes)


def _formal_reset_info(spec: EpisodeSpec) -> dict[str, object]:
    reset_context = {
        "episode_id": spec.episode_id,
        "initial_state_index": spec.initial_state_index,
        "simulator_seed": spec.reset_seed,
    }
    seed_lifecycle = {
        "simulator_seed_applied": spec.rollout_index == 0,
        "environment_reused": spec.rollout_index > 0,
        "seed_scope": spec.simulator_seed_scope,
    }
    return {
        "reset_context": reset_context,
        "initial_success": False,
        "initial_states_available": 50,
        "seed_lifecycle": seed_lifecycle,
        "environment": {
            "benchmark": spec.task.benchmark,
            "task_id": spec.task.task_id,
            "environment_version": spec.task.environment_version,
            "reset_context": reset_context,
            "seed_lifecycle": seed_lifecycle,
        },
        "runtime_provenance": {
            "benchmark": spec.task.benchmark,
            "revision": spec.task.backend_metadata["source_revision"],
        },
    }


class _Driver:
    def __init__(self, decision: DriverDecision) -> None:
        self.decision = decision
        self.calls = 0

    def decide(self, _request: object) -> DriverDecision:
        self.calls += 1
        return self.decision
