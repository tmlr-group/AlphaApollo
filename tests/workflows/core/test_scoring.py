from __future__ import annotations

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend
from alphaapollo.reasoning.robotics import DriverDecision, EpisodeSpec, run_robot_episode
from alphaapollo.workflows.scoring import robotics_episode_to_run_record


class _Driver:
    def decide(self, _request: object) -> DriverDecision:
        return DriverDecision(
            actions=(
                RobotAction(kind="move", provenance={"provider": "test"}),
                RobotAction(kind="move", provenance={"provider": "test"}),
            ),
            evidence={"driver": "test", "native_action_count": 2},
        )


def _observation(step: int) -> RobotObservation:
    return RobotObservation(state={"step": step})


def test_robotics_scoring_binds_scope_and_run_manifest_digest() -> None:
    manifest_digest = "b" * 64
    spec = EpisodeSpec(
        episode_id="episode",
        profile_id="profile",
        profile_digest="a" * 64,
        suite="suite",
        task_uid="task",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        reset_seed=7,
        simulator_seed_scope="task_environment",
        settling_action=RobotAction(kind="settle", provenance={"provider": "test"}),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=1,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest=manifest_digest,
        driver_identity="method",
        task=RobotTask(
            task_id="task",
            benchmark="libero",
            instruction="pick up the block",
            environment_version="v1",
            backend_metadata={"source_revision": "c" * 40},
        ),
    )
    backend = FakeBackend(
        initial_observation=_observation(0),
        transitions=(
            RobotTransition(
                observation=_observation(1),
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
            RobotTransition(
                observation=_observation(2),
                steps_used=2,
                terminated=True,
                truncated=False,
                success=True,
                termination_reason="task_success",
            ),
        ),
    )
    result = run_robot_episode(spec, _Driver(), backend)

    record = robotics_episode_to_run_record(
        result,
        problem_index=0,
        suite_task_count=1,
        rollouts_per_task=1,
        formal_suites=(),
        evidence_digest="d" * 64,
        trajectory_location="episode.json",
        wall_seconds=0.1,
    )

    assert record.evaluation is not None
    assert record.evaluation.requested_scope == "diagnostic"
    assert record.evaluation.run_manifest_digest == manifest_digest
    assert record.evaluation.driver_identity == "method"
