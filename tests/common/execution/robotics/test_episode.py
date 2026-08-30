"""Tests for the public, episode-bound backend adapter."""

from __future__ import annotations

import traceback

import pytest

from alphaapollo.common.execution.robotics import (
    ROBOT_EPISODE_CAPABILITY,
    BackendRobotEpisode,
    EpisodeResetContext,
    PublicRobotObservation,
    PublicRobotResetResult,
    PublicRobotTransition,
    RobotAction,
    RobotBackend,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotTask,
    RobotTransition,
    is_robot_episode,
    is_robot_inspection_episode,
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


def _bound_episode(backend: RobotBackend) -> BackendRobotEpisode:
    return BackendRobotEpisode(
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


class _ExternalRobotEpisode:
    """Structurally valid public episode supplied outside the built-in adapter."""

    _alphaapollo_robot_episode_capability = ROBOT_EPISODE_CAPABILITY

    def reset(self) -> PublicRobotResetResult:
        raise NotImplementedError

    def observe(self) -> PublicRobotObservation:
        raise NotImplementedError

    def execute(self, action: RobotAction) -> PublicRobotTransition:
        raise NotImplementedError

    def status(self) -> RobotEpisodeStatus:
        raise NotImplementedError

    def close(self) -> None:
        return None


def test_episode_capability_is_disjoint_from_raw_backend() -> None:
    episode, backend = _episode()

    assert not is_robot_episode(backend)
    assert not is_robot_inspection_episode(backend)
    assert is_robot_episode(episode)
    assert is_robot_inspection_episode(episode)


def test_episode_capability_preserves_external_structural_implementations() -> None:
    episode = _ExternalRobotEpisode()

    assert is_robot_episode(episode)
    assert not is_robot_inspection_episode(episode)


def test_episode_capability_rejects_unknown_marker_versions() -> None:
    class FutureEpisode(_ExternalRobotEpisode):
        _alphaapollo_robot_episode_capability = "alphaapollo.robot_episode.v2"

    assert not is_robot_episode(FutureEpisode())


def test_episode_capability_does_not_evaluate_marker_descriptors() -> None:
    class PropertyMarkedEpisode(_ExternalRobotEpisode):
        @property
        def _alphaapollo_robot_episode_capability(self) -> str:
            raise AssertionError("runtime validation must not evaluate descriptors")

    assert not is_robot_episode(PropertyMarkedEpisode())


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
    assert episode.status() == transition.status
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
        self.back_project_calls: list[str] = []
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

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint:
        self.back_project_calls.append(camera)
        return RobotGroundedPoint(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_width=4,
            image_height=4,
            depth_m=0.5,
            world_xyz=(0.1, 0.2, 0.3),
            steps_used=self.steps_used,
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

    # cam_a disappears: camera_view_2 must keep meaning cam_z, while the
    # vanished alias is reserved but no longer advertised or accepted.
    backend.camera_sets = [{"cam_z_image": "b" * 64}]
    observation = episode.observe()
    assert [view.name for view in observation.rgb_views] == ["camera_view_2"]
    assert episode.camera_names() == ("camera_view_2",)
    with pytest.raises(ValueError, match="unknown camera 'camera_view_1'"):
        episode.back_project(camera="camera_view_1", pixel_x=0, pixel_y=0)
    assert backend.back_project_calls == []

    # A new camera appearing mid-episode gets a fresh alias, never a reused one.
    backend.camera_sets = [{"cam_b_image": "c" * 64, "cam_z_image": "b" * 64}]
    observation = episode.observe()
    assert sorted(view.name for view in observation.rgb_views) == [
        "camera_view_2",
        "camera_view_3",
    ]
    assert set(episode.camera_names()) == {"camera_view_2", "camera_view_3"}

    # If the original Backend key returns, its reserved alias becomes active again.
    backend.camera_sets = [
        {
            "cam_a_image": "a" * 64,
            "cam_b_image": "c" * 64,
            "cam_z_image": "b" * 64,
        }
    ]
    observation = episode.observe()
    assert {view.name for view in observation.rgb_views} == {
        "camera_view_1",
        "camera_view_2",
        "camera_view_3",
    }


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
    assert episode.status().episode_steps_used == 2

    episode.close()


class _RejectOnceBackend(FakeBackend):
    """Backend that rejects its first action before native dispatch."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        self.rejections = 0

    def execute(self, action: RobotAction) -> RobotTransition:
        if self.rejections == 0:
            self.rejections += 1
            raise ValueError("action rejected before dispatch")
        return super().execute(action)


def test_bound_episode_recovers_from_a_proven_pre_dispatch_rejection() -> None:
    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
    )
    backend = _RejectOnceBackend(
        initial_observation=observation,
        transitions=(
            RobotTransition(
                observation=observation,
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    episode = _bound_episode(backend)
    episode.reset()
    action = RobotAction(kind="continuous")

    with pytest.raises(ValueError, match="rejected before dispatch"):
        episode.execute(action)

    assert episode.status().episode_steps_used == 0
    assert episode.observe().proprioception is not None
    transition = episode.execute(action)
    assert transition.status.episode_steps_used == 1
    assert backend.actions == (action,)


class _LostActionResponseBackend(FakeBackend):
    """Backend that applies one native action before losing its response."""

    def execute(self, action: RobotAction) -> RobotTransition:
        super().execute(action)
        raise TimeoutError("PRIVATE-LOST-ACTION-RESPONSE-CANARY")


def test_bound_episode_is_poisoned_when_an_action_response_is_lost() -> None:
    observation = RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
    )
    backend = _LostActionResponseBackend(
        initial_observation=observation,
        transitions=(
            RobotTransition(
                observation=observation,
                steps_used=1,
                terminated=False,
                truncated=False,
                success=None,
            ),
        ),
    )
    episode = _bound_episode(backend)
    episode.reset()
    action = RobotAction(kind="continuous")

    with pytest.raises(TimeoutError, match="PRIVATE-LOST-ACTION-RESPONSE-CANARY"):
        episode.execute(action)
    assert backend.actions == (action,)
    assert backend.steps_used == 1

    assert episode.status().episode_steps_used == 1
    blocked_calls = (
        lambda: episode.execute(action),
        episode.observe,
        episode.camera_metadata,
        episode.camera_names,
        lambda: episode.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0),
    )
    for operation in blocked_calls:
        with pytest.raises(RuntimeError, match="poisoned"):
            operation()

    assert backend.actions == (action,)
    assert backend.steps_used == 1
    episode.close()
    episode.close()


def _valid_camera_calibration() -> dict[str, object]:
    return {
        "width": 4,
        "height": 4,
        "intrinsics": [[1, 0, 2], [0, 1, 2], [0, 0, 1]],
        "extrinsics": [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
    }


class _PrivateComparisonInt(int):
    def __lt__(self, other: object) -> bool:
        del other
        raise RuntimeError("PRIVATE-WIDTH-OP-CANARY")


class _PrivateConversionFloat(float):
    def __float__(self) -> float:
        raise RuntimeError("PRIVATE-MATRIX-OP-CANARY")


def _camera_observation(
    fixed_calibration: object,
    *,
    include_wrist: bool = False,
    orientation: str | None = None,
) -> RobotObservation:
    fixed_digest = "f" * 64
    artifact_roles = {"robot0_agentview_image": fixed_digest}
    cameras = {"robot0_agentview_image": fixed_calibration}
    artifact_refs: list[dict[str, str]] = [
        {"id": fixed_digest, "type": "image/png", "created_by": "test"}
    ]
    if include_wrist:
        wrist_digest = "e" * 64
        artifact_roles["robot0_eye_in_hand_image"] = wrist_digest
        cameras["robot0_eye_in_hand_image"] = _valid_camera_calibration()
        artifact_refs.append({"id": wrist_digest, "type": "image/png", "created_by": "test"})
    backend_metadata: dict[str, object] = {
        "artifact_roles": artifact_roles,
        "cameras": cameras,
    }
    if orientation is not None:
        backend_metadata["environment"] = {"image_orientation": orientation}
    return RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        artifact_refs=tuple(artifact_refs),
        backend_metadata=backend_metadata,
    )


def _camera_observation_without_calibration(
    *,
    orientation: str | None,
    include_artifact: bool = True,
    include_unrelated_camera: bool = False,
) -> RobotObservation:
    digest = "f" * 64
    backend_metadata: dict[str, object] = {
        "artifact_roles": {"robot0_agentview_image": digest},
    }
    if orientation is not None:
        backend_metadata["environment"] = {"image_orientation": orientation}
    if include_unrelated_camera:
        backend_metadata["cameras"] = {
            "robot0_eye_in_hand_image": {"width": 7, "height": 3},
        }
    return RobotObservation(
        state={"proprio": {"robot0_eef_pos": [0.1, 0.2, 0.3]}},
        artifact_refs=(
            ({"id": digest, "type": "image/png", "created_by": "test"},) if include_artifact else ()
        ),
        backend_metadata=backend_metadata,
    )


class _RecordingGeometryBackend(FakeBackend):
    """Geometry backend that records its private stored-pixel requests."""

    def __init__(
        self,
        *,
        initial_observation: RobotObservation,
        returned_camera: str | None = None,
        returned_pixel: tuple[int, int] | None = None,
        returned_size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(initial_observation=initial_observation)
        self.back_project_calls: list[tuple[str, int, int]] = []
        self.returned_camera = returned_camera
        self.returned_pixel = returned_pixel
        self.returned_size = returned_size

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint:
        self.back_project_calls.append((camera, pixel_x, pixel_y))
        result_x, result_y = self.returned_pixel or (pixel_x, pixel_y)
        width, height = self.returned_size or (5, 4)
        return RobotGroundedPoint(
            camera=self.returned_camera or camera,
            pixel_x=result_x,
            pixel_y=result_y,
            image_width=width,
            image_height=height,
            depth_m=0.5,
            world_xyz=(float(pixel_x), float(pixel_y), 0.5),
            steps_used=self.steps_used,
        )


@pytest.mark.parametrize(
    ("orientation", "expected_backend_pixel"),
    (
        ("raw", (1, 2)),
        ("rotate_180", (3, 1)),
        ("upright", (1, 1)),
        (None, (1, 1)),
    ),
    ids=("raw", "rotate-180", "upright", "undeclared"),
)
def test_back_project_converts_visible_pixels_to_stored_coordinates(
    orientation: str | None,
    expected_backend_pixel: tuple[int, int],
) -> None:
    calibration: dict[str, object] = {"width": 5, "height": 4}
    backend = _RecordingGeometryBackend(
        initial_observation=_camera_observation(
            calibration,
            orientation=orientation,
        )
    )
    episode = _bound_episode(backend)
    episode.reset()

    point = episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)

    backend_x, backend_y = expected_backend_pixel
    assert backend.back_project_calls == [("robot0_agentview_image", backend_x, backend_y)]
    assert point.camera == "fixed_camera"
    assert (point.pixel_x, point.pixel_y) == (1, 1)
    assert (point.image_width, point.image_height) == (5, 4)
    assert point.world_xyz == (float(backend_x), float(backend_y), 0.5)


@pytest.mark.parametrize("orientation", ("upright", None), ids=("upright", "undeclared"))
@pytest.mark.parametrize(
    "include_unrelated_camera",
    (False, True),
    ids=("no-camera-metadata", "unrelated-camera-metadata"),
)
def test_back_project_preserves_v1_geometry_backends_without_calibration(
    orientation: str | None,
    include_unrelated_camera: bool,
) -> None:
    backend = _RecordingGeometryBackend(
        initial_observation=_camera_observation_without_calibration(
            orientation=orientation,
            include_unrelated_camera=include_unrelated_camera,
        )
    )
    episode = _bound_episode(backend)
    episode.reset()

    point = episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)

    assert backend.back_project_calls == [("robot0_agentview_image", 1, 1)]
    assert point.camera == "fixed_camera"
    assert (point.pixel_x, point.pixel_y) == (1, 1)
    assert (point.image_width, point.image_height) == (5, 4)


@pytest.mark.parametrize("orientation", ("raw", "rotate_180"))
@pytest.mark.parametrize("include_artifact", (True, False), ids=("visible-view", "no-view"))
def test_back_project_requires_dimensions_for_nonidentity_orientations(
    orientation: str,
    include_artifact: bool,
) -> None:
    backend = _RecordingGeometryBackend(
        initial_observation=_camera_observation_without_calibration(
            orientation=orientation,
            include_artifact=include_artifact,
        )
    )
    episode = _bound_episode(backend)
    episode.reset()

    with pytest.raises(
        RuntimeError,
        match="back_project failed for public camera 'fixed_camera'",
    ) as caught:
        episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert backend.back_project_calls == []


@pytest.mark.parametrize(
    "backend_options",
    (
        {"returned_camera": "PRIVATE-WRONG-CAMERA"},
        {"returned_pixel": (2, 1)},
    ),
    ids=("camera", "pixel"),
)
def test_back_project_v1_fallback_rejects_mismatched_backend_results(
    backend_options: dict[str, object],
) -> None:
    backend = _RecordingGeometryBackend(
        initial_observation=_camera_observation_without_calibration(orientation=None),
        **backend_options,
    )
    episode = _bound_episode(backend)
    episode.reset()

    with pytest.raises(
        RuntimeError,
        match="back_project failed for public camera 'fixed_camera'",
    ) as caught:
        episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    _assert_private_camera_details_are_absent(_formatted_exception(caught.value))


@pytest.mark.parametrize(
    "calibration",
    (
        {key: value for key, value in _valid_camera_calibration().items() if key != "width"},
        {**_valid_camera_calibration(), "height": 4.0},
    ),
    ids=("missing-width", "non-integer-height"),
)
def test_back_project_rejects_untrusted_camera_dimensions_before_backend_dispatch(
    calibration: dict[str, object],
) -> None:
    backend = _RecordingGeometryBackend(
        initial_observation=_camera_observation(calibration, orientation="raw")
    )
    episode = _bound_episode(backend)
    episode.reset()

    with pytest.raises(
        RuntimeError,
        match="back_project failed for public camera 'fixed_camera'",
    ) as caught:
        episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert backend.back_project_calls == []


@pytest.mark.parametrize(
    "backend_options",
    (
        {"returned_camera": "PRIVATE-WRONG-CAMERA"},
        {"returned_pixel": (2, 2)},
        {"returned_size": (6, 4)},
    ),
    ids=("camera", "pixel", "size"),
)
def test_back_project_rejects_mismatched_backend_results(
    backend_options: dict[str, object],
) -> None:
    calibration: dict[str, object] = {"width": 5, "height": 4}
    backend = _RecordingGeometryBackend(
        initial_observation=_camera_observation(calibration, orientation="raw"),
        **backend_options,
    )
    episode = _bound_episode(backend)
    episode.reset()

    with pytest.raises(
        RuntimeError,
        match="back_project failed for public camera 'fixed_camera'",
    ) as caught:
        episode.back_project(camera="fixed_camera", pixel_x=1, pixel_y=1)

    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    _assert_private_camera_details_are_absent(_formatted_exception(caught.value))


def test_camera_metadata_projects_only_public_calibration_fields() -> None:
    # A backend camera record may carry private fields (its raw camera name,
    # provenance, oracle data); the exported capability must project only the
    # explicit calibration allowlist, and back-projection errors must speak
    # the public alias, never the Backend key.
    calibration = {
        **_valid_camera_calibration(),
        "name": "robot0_agentview",
        "private_scene_id": "PRIVATE-CANARY",
    }
    observation = _camera_observation(calibration)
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
    assert record["width"] == 4
    assert record["height"] == 4
    assert record["intrinsics"][0][0] == 1.0
    assert isinstance(record["intrinsics"][0][0], float)
    assert "PRIVATE-CANARY" not in repr(cameras)
    assert "robot0_agentview" not in repr(cameras)
    episode.close()


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    (
        ("width", "PRIVATE-WIDTH-CANARY"),
        ("width", True),
        ("width", 4.0),
        ("width", _PrivateComparisonInt(4)),
        ("height", 0),
        ("intrinsics", [["PRIVATE-INTRINSICS-CANARY"]]),
        ("intrinsics", [[_PrivateConversionFloat(1), 0, 2], [0, 1, 2], [0, 0, 1]]),
        ("intrinsics", [[1, 0, 2], [0, 1, 2]]),
        ("extrinsics", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        ("intrinsics", [[10**1000, 0, 2], [0, 1, 2], [0, 0, 1]]),
    ),
    ids=(
        "private-width",
        "boolean-width",
        "float-width",
        "numeric-subclass-width",
        "zero-height",
        "private-intrinsics",
        "numeric-subclass-intrinsics",
        "short-intrinsics",
        "short-extrinsics",
        "overflowing-intrinsics",
    ),
)
def test_camera_metadata_rejects_malformed_public_calibration(
    field: str,
    invalid_value: object,
) -> None:
    calibration = _valid_camera_calibration()
    calibration[field] = invalid_value
    backend = FakeBackend(initial_observation=_camera_observation(calibration))
    episode = _bound_episode(backend)
    episode.reset()

    with pytest.raises(ValueError) as caught:
        episode.camera_metadata()

    message = str(caught.value)
    assert field in message
    assert "fixed_camera" in message
    assert "PRIVATE-" not in message
    assert "robot0_agentview" not in message
    _assert_private_camera_details_are_absent(_formatted_exception(caught.value))
    episode.close()


class _PrivateCameraFailureBackend(FakeBackend):
    """Backend whose camera failures contain private names and provenance."""

    fail_observe = False

    def observe(self) -> RobotObservation:
        if self.fail_observe:
            raise RuntimeError(
                "capture failed for robot0_agentview_image; "
                "available=['robot0_eye_in_hand_image']; "
                "provenance=PRIVATE-OBSERVE-CANARY"
            )
        return super().observe()

    def back_project(
        self,
        *,
        camera: str,
        pixel_x: int,
        pixel_y: int,
    ) -> RobotGroundedPoint:
        del camera, pixel_x, pixel_y
        raise RuntimeError(
            "selected=robot0_agentview_image; "
            "available=['robot0_agentview_image', 'robot0_eye_in_hand_image']; "
            "provenance=PRIVATE-BACK-PROJECT-CANARY"
        )


def _formatted_exception(exc: BaseException) -> str:
    return "".join(traceback.TracebackException.from_exception(exc).format())


def _assert_private_camera_details_are_absent(text: str) -> None:
    assert "robot0_agentview_image" not in text
    assert "robot0_eye_in_hand_image" not in text
    assert "PRIVATE-" not in text


def test_camera_observation_failures_are_opaque(caplog: pytest.LogCaptureFixture) -> None:
    backend = _PrivateCameraFailureBackend(
        initial_observation=_camera_observation(
            _valid_camera_calibration(),
            include_wrist=True,
        )
    )
    episode = _bound_episode(backend)
    episode.reset()
    backend.fail_observe = True

    operations = (
        (episode.camera_metadata, "camera metadata read failed"),
        (episode.camera_names, "camera discovery failed"),
        (
            lambda: episode.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0),
            "back_project failed for public camera 'fixed_camera'",
        ),
    )
    for operation, expected_message in operations:
        with pytest.raises(RuntimeError) as caught:
            operation()
        assert str(caught.value) == expected_message
        assert caught.value.__cause__ is None
        assert caught.value.__context__ is None
        _assert_private_camera_details_are_absent(_formatted_exception(caught.value))

    _assert_private_camera_details_are_absent(caplog.text)
    episode.close()


def test_back_project_backend_failures_are_opaque(caplog: pytest.LogCaptureFixture) -> None:
    backend = _PrivateCameraFailureBackend(
        initial_observation=_camera_observation(
            _valid_camera_calibration(),
            include_wrist=True,
        )
    )
    episode = _bound_episode(backend)
    episode.reset()

    with pytest.raises(RuntimeError) as caught:
        episode.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)

    assert str(caught.value) == "back_project failed for public camera 'fixed_camera'"
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    _assert_private_camera_details_are_absent(_formatted_exception(caught.value))
    _assert_private_camera_details_are_absent(caplog.text)
    episode.close()
