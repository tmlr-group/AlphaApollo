"""Tests for the public, episode-bound backend adapter."""

from __future__ import annotations

import pytest

from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import FakeBackend


def _episode() -> tuple[BackendRobotEpisode, FakeBackend]:
    observation = RobotObservation(
        state={
            "proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]},
            "private_oracle": "PRIVATE-ORACLE-CANARY",
        },
        backend_metadata={"private_scene": "PRIVATE-SCENE-CANARY"},
    )
    backend = FakeBackend(
        initial_observation=observation,
        transitions=(
            RobotTransition(
                observation=observation,
                steps_used=1,
                terminated=True,
                truncated=False,
                success=True,
                termination_reason="task_success",
                info={"private_oracle": "PRIVATE-TRANSITION-CANARY"},
            ),
        ),
        reset_info={"private_seed": "PRIVATE-RESET-CANARY"},
    )
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="task-1",
            benchmark="fake",
            instruction="pick the cup",
            environment_version="test-v1",
            backend_metadata={"private_task": "PRIVATE-TASK-CANARY"},
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-1",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )
    return episode, backend


def test_bound_episode_returns_only_public_dtos_and_atomic_status() -> None:
    episode, backend = _episode()

    reset = episode.reset()
    transition = episode.execute(RobotAction(kind="continuous"))

    assert reset.observation.proprioception is not None
    assert not hasattr(reset, "info")
    assert transition.simulator_steps_executed == 1
    assert transition.status.episode_steps_used == 1
    assert transition.status.done is True
    assert transition.status.success is True
    assert backend.steps_used == 1
    public_values = repr((reset, transition))
    for canary in (
        "PRIVATE-ORACLE-CANARY",
        "PRIVATE-SCENE-CANARY",
        "PRIVATE-RESET-CANARY",
        "PRIVATE-TRANSITION-CANARY",
        "PRIVATE-TASK-CANARY",
    ):
        assert canary not in public_values


def test_bound_episode_allows_one_reset_attempt_and_idempotent_close() -> None:
    episode, _ = _episode()
    episode.reset()

    with pytest.raises(RuntimeError, match="already attempted reset"):
        episode.reset()

    episode.close()
    episode.close()
    with pytest.raises(RuntimeError, match="closed"):
        episode.observe()


def test_bound_episode_stays_inactive_when_public_reset_validation_fails() -> None:
    # A Backend reset that succeeds privately but fails public validation must
    # leave the exported capability permanently non-executable: nothing else
    # closes this path when the episode is handed out on its own.
    bad_observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2]}},
    )
    backend = FakeBackend(
        initial_observation=bad_observation,
        transitions=(
            RobotTransition(
                observation=bad_observation,
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="task-1",
            benchmark="fake",
            instruction="pick the cup",
            environment_version="test-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-1",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )

    with pytest.raises(ValueError, match="exactly 3"):
        episode.reset()

    assert backend.steps_used == 0
    with pytest.raises(RuntimeError, match="reset must be called before execute"):
        episode.execute(RobotAction(kind="continuous"))
    with pytest.raises(RuntimeError, match="reset must be called before observe"):
        episode.observe()
    with pytest.raises(RuntimeError, match="already attempted reset"):
        episode.reset()
    episode.close()


class _ShiftingCameraBackend:
    """Minimal backend whose available camera set changes between observations."""

    def __init__(self) -> None:
        self.camera_sets: list[dict[str, str]] = []
        self.steps_used = 0
        self.terminated = False
        self.truncated = False
        self.success: bool | None = None
        self.termination_reason: str | None = None

    def _observation(self) -> RobotObservation:
        roles = self.camera_sets[0] if self.camera_sets else {}
        return RobotObservation(
            state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
            artifact_refs=tuple(
                {"id": artifact_id, "type": "image/png", "created_by": "test"}
                for artifact_id in roles.values()
            ),
            backend_metadata={"artifact_roles": dict(roles)},
        )

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> object:
        from alphaapollo.common.execution.robotics import RobotResetResult

        return RobotResetResult(observation=self._observation())

    def observe(self) -> RobotObservation:
        return self._observation()

    def execute(self, action: RobotAction, *, max_steps: int | None = None) -> object:
        raise NotImplementedError

    def status(self) -> object:
        from alphaapollo.common.execution.robotics import RobotEpisodeStatus

        return RobotEpisodeStatus(
            terminated=False,
            truncated=False,
            success=None,
            termination_reason=None,
            episode_steps_used=self.steps_used,
        )

    def close(self) -> None:
        return None


def test_bound_episode_camera_aliases_are_never_reassigned() -> None:
    # Review finding: a per-observation alias map lets camera_view_1 silently
    # begin referring to a different physical camera when the Backend camera
    # set changes. The episode registry is extend-only: first alias wins for
    # the whole episode, vanished keys stay reserved, new keys get new names.
    backend = _ShiftingCameraBackend()
    backend.camera_sets = [
        {"cam_a_image": "a" * 64, "cam_z_image": "b" * 64},
    ]
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="task-1",
            benchmark="fake",
            instruction="pick the cup",
            environment_version="test-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-1",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )
    reset = episode.reset()
    assert [view.name for view in reset.observation.rgb_views] == [
        "camera_view_1",
        "camera_view_2",
    ]
    assert episode.camera_names() == ("camera_view_1", "camera_view_2")

    # cam_a disappears: camera_view_2 must keep meaning cam_z, and the
    # vanished cam_a keeps camera_view_1 reserved instead of freeing it.
    backend.camera_sets = [{"cam_z_image": "b" * 64}]
    observation = episode.observe()
    assert [view.name for view in observation.rgb_views] == ["camera_view_2"]
    assert episode.camera_names() == ("camera_view_1", "camera_view_2")

    # A new camera appearing mid-episode gets a fresh alias, never a reused one.
    backend.camera_sets = [{"cam_b_image": "c" * 64, "cam_z_image": "b" * 64}]
    observation = episode.observe()
    assert sorted(view.name for view in observation.rgb_views) == [
        "camera_view_2",
        "camera_view_3",
    ]
    assert set(episode.camera_names()) == {"camera_view_1", "camera_view_2", "camera_view_3"}


def test_unclaimed_image_artifacts_are_not_advertised_as_views() -> None:
    from alphaapollo.common.execution.robotics import to_public_robot_observation

    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        artifact_refs=({"id": "e" * 64, "type": "image/png", "created_by": "test"},),
        backend_metadata={"backend": "fake"},
    )

    public = to_public_robot_observation(observation)

    # No role declaration means no reversible Backend camera key: the artifact
    # must not surface as a camera view the Agent could try to round-trip.
    assert public.rgb_views == ()


class _DoubleStepBackend:
    """Backend whose action advances both transition and status by two."""

    def __init__(self) -> None:
        self.execute_calls = 0
        self.steps_used = 0
        self.terminated = False
        self.truncated = False
        self.success: bool | None = None
        self.termination_reason: str | None = None
        self._observation = RobotObservation(
            state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        )

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> object:
        from alphaapollo.common.execution.robotics import RobotResetResult

        return RobotResetResult(observation=self._observation)

    def observe(self) -> RobotObservation:
        return self._observation

    def execute(self, action: RobotAction, **_kwargs: object) -> RobotTransition:
        self.execute_calls += 1
        self.steps_used += 2
        return RobotTransition(
            observation=self._observation,
            steps_used=self.steps_used,
            terminated=False,
            truncated=False,
            success=None,
        )

    def status(self) -> object:
        from alphaapollo.common.execution.robotics import RobotEpisodeStatus

        return RobotEpisodeStatus(
            terminated=self.terminated,
            truncated=self.truncated,
            success=self.success,
            termination_reason=self.termination_reason,
            episode_steps_used=self.steps_used,
        )

    def close(self) -> None:
        return None


def test_bound_episode_is_poisoned_after_an_unvalidated_dispatched_action() -> None:
    # Once an action has been dispatched, a failed post-action validation
    # means the episode's true progress is unknown: it must enter an
    # irreversible poisoned state that blocks every further Backend-reaching
    # call while still allowing cleanup.
    backend = _DoubleStepBackend()
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="task-1",
            benchmark="fake",
            instruction="pick the cup",
            environment_version="test-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-1",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )
    episode.reset()

    with pytest.raises(RuntimeError, match="exactly one, got delta=2"):
        episode.execute(RobotAction(kind="continuous"))
    assert backend.execute_calls == 1

    # A second action must never reach the backend.
    with pytest.raises(RuntimeError, match="poisoned"):
        episode.execute(RobotAction(kind="continuous"))
    assert backend.execute_calls == 1
    with pytest.raises(RuntimeError, match="poisoned"):
        episode.observe()
    with pytest.raises(RuntimeError, match="poisoned"):
        episode.status()

    episode.close()


def test_camera_metadata_projects_only_public_calibration_fields() -> None:
    # A backend camera record may carry private fields (its raw camera name,
    # provenance, oracle data); the exported capability must project only the
    # explicit calibration allowlist, and back-projection errors must speak
    # the public alias, never the Backend key.
    digest = "f" * 64
    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        artifact_refs=({"id": digest, "type": "image/png", "created_by": "test"},),
        backend_metadata={
            "artifact_roles": {"robot0_agentview_image": digest},
            "cameras": {
                "robot0_agentview_image": {
                    "name": "robot0_agentview",
                    "private_scene_id": "PRIVATE-CANARY",
                    "width": 4,
                    "height": 4,
                    "intrinsics": [[1, 0, 2], [0, 1, 2], [0, 0, 1]],
                    "extrinsics": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                }
            },
        },
    )
    backend = FakeBackend(initial_observation=observation)
    episode = BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id="task-1",
            benchmark="fake",
            instruction="pick the cup",
            environment_version="test-v1",
        ),
        reset_context=EpisodeResetContext(
            episode_id="episode-1",
            initial_state_index=0,
            simulator_seed=7,
        ),
    )
    episode.reset()

    cameras = episode.camera_metadata()
    assert set(cameras) == {"fixed_camera"}
    record = dict(cameras["fixed_camera"])
    assert set(record) == {"width", "height", "intrinsics", "extrinsics"}
    assert "PRIVATE-CANARY" not in repr(cameras)
    assert "robot0_agentview" not in repr(cameras)
    episode.close()
