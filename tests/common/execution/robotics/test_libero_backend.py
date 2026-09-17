"""In-process LIBERO backend tests against the #260 prepared-payload contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from alphaapollo.common.execution.robotics import (
    BackendRobotEpisode,
    EpisodeResetContext,
    RobotAction,
    RobotBackend,
    RobotEvidenceError,
    RobotGeometryBackend,
    RobotImageOrientation,
    RobotProtocolError,
    RobotTask,
    to_public_robot_observation,
)
from alphaapollo.common.execution.robotics.backends.libero import (
    LiberoBackend,
    LiberoConformanceError,
)
from alphaapollo.common.execution.robotics.backends.libero import runtime as libero_backend
from alphaapollo.common.execution.robotics.backends.libero import tasks as libero_tasks
from alphaapollo.common.execution.robotics.backends.liberopro import LiberoProBackend
from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
from alphaapollo.common.execution.tools.robotics import PerceptionResult, PerceptionTools
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.data_preprocess.robotics import prepare_libero, prepare_liberopro
from alphaapollo.reasoning.robotics import (
    DriverDecision,
    EpisodeFailureStage,
    EpisodeInteraction,
    EpisodeSpec,
    EpisodeValidity,
    run_robot_episode,
)

_INSTRUCTION = "pick up the black bowl and place it on the plate"
_TASK_NAME = "pick_up_the_black_bowl_and_place_it_on_the_plate"
_ACTION = (0.1, -0.2, 0.0, 0.0, 0.0, 0.0, -1.0)


@pytest.fixture(autouse=True)
def upstream(monkeypatch, tmp_path):
    """Keep pinned upstream reset/step real; supply only its optional imports."""
    package = ModuleType("libero.libero")
    package.get_libero_path = lambda key: str(tmp_path)
    envs = ModuleType("libero.libero.envs")

    def unused(**options):
        raise AssertionError("the explicit construction hook must own creation")

    envs.OffScreenRenderEnv = unused
    monkeypatch.setitem(sys.modules, "libero", ModuleType("libero"))
    monkeypatch.setitem(sys.modules, "libero.libero", package)
    monkeypatch.setitem(sys.modules, "libero.libero.envs", envs)


def test_liberopro_namespace_guard_rejects_mixed_checkout_paths(tmp_path: Path) -> None:
    pro_root = tmp_path / "liberopro" / "libero"
    standard_root = tmp_path / "libero" / "libero"
    pro_root.mkdir(parents=True)
    standard_root.mkdir(parents=True)

    mixed = SimpleNamespace(__file__=None, __path__=(str(pro_root), str(standard_root)))
    pro_only = SimpleNamespace(__file__=None, __path__=(str(pro_root),))

    assert not libero_backend._module_uses_only_root(mixed, pro_root.parent)
    assert libero_backend._module_uses_only_root(pro_only, pro_root.parent)


def _task(**metadata: Any) -> RobotTask:
    values = {
        "suite": "libero_spatial",
        "task_order_index": 0,
        "task_index": 3,
        "task_name": _TASK_NAME,
        "problem_folder": "libero_spatial",
        "bddl_file": f"{_TASK_NAME}.bddl",
        "init_states_file": f"{_TASK_NAME}.pruned_init",
        "source_revision": libero_tasks._OFFICIAL_LIBERO_REVISION,
        "demonstration_id": "demo_0",
        "demonstration_path": f"libero_spatial/{_TASK_NAME}_demo.hdf5",
    }
    values.update(metadata)
    return RobotTask(
        task_id="libero-spatial-3-1",
        benchmark="libero",
        instruction=_INSTRUCTION,
        environment_version="libero-v1.0.1",
        backend_metadata=values,
    )


def _context(
    *,
    episode_id: str = "libero-episode-1",
    initial_state_index: int = 1,
    simulator_seed: int = 7,
) -> EpisodeResetContext:
    return EpisodeResetContext(
        episode_id=episode_id,
        initial_state_index=initial_state_index,
        simulator_seed=simulator_seed,
    )


class _SuiteTask:
    name = _TASK_NAME
    language = _INSTRUCTION
    problem_folder = "libero_spatial"
    bddl_file = f"{_TASK_NAME}.bddl"
    init_states_file = f"{_TASK_NAME}.pruned_init"


class _Suite:
    def __init__(self) -> None:
        self.requested: list[int] = []
        self.task = _SuiteTask()

    def get_task(self, index: int) -> _SuiteTask:
        self.requested.append(index)
        return self.task

    def get_task_init_states(self, index: int) -> list[list[float]]:
        return [[0.0, 0.0], [1.0, 2.0]]


class _Env:
    def __init__(
        self,
        *,
        succeeds_after: int | None = 2,
        native_horizon: int | None = None,
    ) -> None:
        self.succeeds_after = succeeds_after
        self.native_horizon = native_horizon
        self.env = SimpleNamespace(done=False)
        self.steps = 0
        self.closed = False
        self.init_state: Any = None
        self.actions: list[list[float]] = []
        self.seeds: list[int] = []
        self.reset_calls = 0

    @property
    def done(self) -> bool:
        return self.env.done

    def seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def _obs(self) -> dict[str, Any]:
        return {
            "agentview_image": [[[self.steps, 0, 0]]],
            "agentview_depth": [[[0.5]]],
            "robot0_eye_in_hand_image": None,
            "robot0_joint_pos": [0.1] * 7,
            "robot0_eef_pos": [0.0, 0.1, 0.2],
        }

    def reset(self) -> dict[str, Any]:
        self.reset_calls += 1
        self.steps = 0
        self.env.done = False
        return self._obs()

    def set_init_state(self, state: Any) -> dict[str, Any]:
        self.init_state = state
        return self._obs()

    def step(self, action: list[float]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        assert len(action) == 7
        self.actions.append(list(action))
        self.steps += 1
        succeeded = self.succeeds_after is not None and self.steps >= self.succeeds_after
        self.env.done = self.native_horizon is not None and self.steps >= self.native_horizon
        return self._obs(), 1.0 if succeeded else 0.0, succeeded, {"native_step": self.steps}

    def check_success(self) -> bool:
        return self.succeeds_after is not None and self.steps >= self.succeeds_after

    def close(self) -> None:
        self.closed = True


def _action(values: Any = _ACTION) -> RobotAction:
    return RobotAction(
        kind="continuous",
        arguments={"values": list(values)},
        provenance={"provider": "fake-vla"},
    )


def _malformed_action(case: str) -> RobotAction:
    if case == "wrong_kind":
        return RobotAction(
            kind="opaque",
            arguments={"values": list(_ACTION)},
            provenance={"provider": "fake-vla"},
        )
    if case == "missing_values":
        return RobotAction(kind="continuous", provenance={"provider": "fake-vla"})
    if case == "empty_values":
        return _action([])
    if case == "nested_values":
        return _action([list(_ACTION)])
    if case == "nonnumeric_value":
        values = list(_ACTION)
        values[2] = "bad"
        return _action(values)
    if case == "wrong_dimension":
        return _action(_ACTION[:-1])
    if case == "nonfinite_value":
        action = _action()
        # RobotAction rejects non-finite JSON at construction. Corrupt the
        # frozen boundary deliberately to verify the Backend still fails closed.
        values = list(_ACTION)
        values[2] = float("nan")
        object.__setattr__(action, "arguments", {"values": values})
        return action
    raise AssertionError(f"unknown malformed action case {case!r}")


def _episode_spec(
    *,
    task: RobotTask | None = None,
    initial_state_index: int = 1,
) -> EpisodeSpec:
    return EpisodeSpec(
        episode_id="libero-episode-1",
        profile_id="libero-profile-v1",
        profile_digest="a" * 64,
        suite="libero_spatial",
        task_uid="libero_spatial:3:task",
        task_index=3,
        rollout_index=0,
        initial_state_index=initial_state_index,
        reset_seed=7,
        simulator_seed_scope="task_environment",
        settling_action=_action(),
        settling_steps=1,
        prediction_horizon=2,
        replan_steps=1,
        policy_horizon=2,
        requested_scope="diagnostic",
        formal_scope=False,
        run_manifest_digest="a" * 64,
        driver_identity="never-called-v1",
        task=task or _task(),
    )


class _NeverCalledDriver:
    def decide(self, _request: object) -> DriverDecision:
        raise AssertionError("driver must not run when LIBERO reset is invalid")


class _ActionDriver:
    def __init__(self, action: RobotAction) -> None:
        self._action = action

    def decide(self, _request: object) -> DriverDecision:
        return DriverDecision(actions=(self._action, self._action))


def _backend(
    env: _Env,
    artifact_dir: Path | None,
    *,
    suite: _Suite | None = None,
    backend_class=LiberoBackend,
    **kwargs: Any,
) -> LiberoBackend:
    store = None if artifact_dir is None else ArtifactStore(artifact_dir)
    kwargs.setdefault("seed_scope", "task_environment")
    kwargs.setdefault("gripper_rule", "continuous")
    return backend_class(
        artifact_store=store,
        suite_loader=lambda name, order: suite or _Suite(),
        env_factory=lambda folder, bddl, **options: env,
        image_encoder=lambda image: f"png:{image}".encode(),
        clock=lambda: "2026-08-16T00:00:00Z",
        **kwargs,
    )


def test_libero_backend_uses_simulator_success_signal_and_publishes_artifacts(
    tmp_path: Path,
) -> None:
    env = _Env()
    suite = _Suite()
    backend = _backend(env, tmp_path / "artifacts", suite=suite)

    reset = backend.reset(_task(), _context())
    assert env.steps == 0
    assert env.actions == []
    assert backend.steps_used == 0
    first = backend.execute(_action())
    second = backend.execute(_action())

    assert isinstance(backend, RobotBackend)
    assert suite.requested == [3]
    assert env.seeds == [7]
    assert env.reset_calls == 1
    assert env.init_state == [1.0, 2.0]
    assert reset.info["environment"]["task_index"] == 3
    # The resource route owns formal/diagnostic eligibility, not generic reset.
    for identity in (reset.info["environment"], reset.observation.backend_metadata["environment"]):
        assert "diagnostic_only" not in identity
        assert "formal_scope" not in identity
    assert reset.info["initial_states_available"] == 2
    assert reset.info["reset_context"] == _context().to_dict()
    assert reset.info["seed_lifecycle"] == {
        "simulator_seed_applied": True,
        "environment_reused": False,
        "seed_scope": "task_environment",
    }
    assert reset.observation.state["proprio"]["robot0_eef_pos"] == (0.0, 0.1, 0.2)
    assert reset.observation.artifact_refs[0].type == "image/png"
    assert reset.observation.backend_metadata["artifact_roles"]["fixed_camera"]
    assert first.done is False
    assert first.success is None
    assert first.steps_used == 1
    assert first.info["native_step"] == 1
    assert first.info["official_done"] is False
    assert first.info["official_success"] is False
    assert first.info["native_done"] is False
    assert second.terminated is True
    assert second.success is True
    assert second.steps_used == 2
    assert second.termination_reason == "task_success"
    assert backend.steps_used == 2


def test_libero_backend_reuses_one_seeded_environment_for_fifty_task_episodes(
    tmp_path: Path,
) -> None:
    env = _Env(succeeds_after=None)
    factory_calls = 0

    def factory(folder: str, bddl: str, **options: Any) -> _Env:
        nonlocal factory_calls
        factory_calls += 1
        return env

    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        suite_loader=lambda name, order: _Suite(),
        env_factory=factory,
        image_encoder=lambda image: b"png",
    )

    resets = [
        backend.reset(
            _task(),
            _context(
                episode_id=f"episode-{index}",
                initial_state_index=index % 2,
            ),
        )
        for index in range(50)
    ]

    assert factory_calls == 1
    assert env.seeds == [7]
    assert env.reset_calls == 50
    assert resets[0].info["seed_lifecycle"]["simulator_seed_applied"] is True
    assert resets[0].info["seed_lifecycle"]["environment_reused"] is False
    assert all(
        reset.info["seed_lifecycle"]["simulator_seed_applied"] is False for reset in resets[1:]
    )
    assert all(reset.info["seed_lifecycle"]["environment_reused"] is True for reset in resets[1:])
    assert backend.steps_used == 0


def test_libero_backend_rebuilds_the_task_environment_when_the_seed_changes(
    tmp_path: Path,
) -> None:
    environments: list[_Env] = []

    def factory(folder: str, bddl: str, **options: Any) -> _Env:
        environment = _Env(succeeds_after=None)
        environments.append(environment)
        return environment

    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        suite_loader=lambda name, order: _Suite(),
        env_factory=factory,
        image_encoder=lambda image: b"png",
    )

    backend.reset(_task(), _context(episode_id="episode-7", simulator_seed=7))
    reset = backend.reset(_task(), _context(episode_id="episode-8", simulator_seed=8))

    assert len(environments) == 2
    assert environments[0].closed is True
    assert environments[0].seeds == [7]
    assert environments[1].seeds == [8]
    assert reset.info["seed_lifecycle"]["environment_reused"] is False
    assert reset.info["seed_lifecycle"]["simulator_seed_applied"] is True


def test_libero_backend_refuses_an_environment_without_a_seed_api(tmp_path: Path) -> None:
    env = _Env()
    env.seed = None  # type: ignore[method-assign]
    backend = _backend(env, tmp_path / "artifacts")

    with pytest.raises(RuntimeError, match=r"no seed\(seed\) API"):
        backend.reset(_task(), _context())

    assert env.closed is True
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_libero_back_project_uses_current_metric_depth_and_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _Env(succeeds_after=None)
    factory_options: list[dict[str, Any]] = []

    def factory(folder: str, bddl: str, **options: Any) -> _Env:
        factory_options.append(options)
        return env

    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.libero.observation._camera_metadata",
        lambda *args, **kwargs: {
            "fixed_camera": {
                "name": "agentview",
                "height": 1,
                "width": 1,
                "intrinsics": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "extrinsics": [
                    [1.0, 0.0, 0.0, 0.1],
                    [0.0, 1.0, 0.0, 0.2],
                    [0.0, 0.0, 1.0, 0.3],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        },
    )
    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        enable_depth=True,
        suite_loader=lambda name, order: _Suite(),
        env_factory=factory,
        image_encoder=lambda image: b"png",
        depth_converter=lambda environment, depth: depth,
        clock=lambda: "2026-08-18T00:00:00Z",
    )

    backend.reset(_task(), _context())
    point = backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)

    assert isinstance(backend, RobotGeometryBackend)
    assert factory_options == [{"camera_height": 256, "camera_width": 256, "camera_depths": True}]
    assert point.depth_m == 0.5
    assert point.world_xyz == pytest.approx((0.1, 0.2, 0.8))
    assert point.observation_timestamp == "2026-08-18T00:00:00Z"


# One 8x8 camera whose calibration is a plain pinhole at the image centre, so a
# hand-derived world point pins the pixel conventions on its own.
_GEOMETRY_SIZE = 8
_GEOMETRY_FOCAL = 8.0
_GEOMETRY_CENTRE = 4.0
# Ground truth: the object sits at upright pixel (6, 1), two metres along the
# optical axis.  With f=8 and the principal point at (4, 4) that is
# ((6-4)/8*2, (1-4)/8*2, 2) = (0.5, -0.75, 2.0) in the camera frame, which the
# identity extrinsic leaves unchanged in the world frame.
_GEOMETRY_UPRIGHT_PIXEL = (6, 1)
_GEOMETRY_DEPTH = 2.0
_GEOMETRY_WORLD = (0.5, -0.75, 2.0)
# MuJoCo renders bottom-up, so the depth sample lives in the mirrored row.
_GEOMETRY_RAW_PIXEL = (6, _GEOMETRY_SIZE - 1 - _GEOMETRY_UPRIGHT_PIXEL[1])
_GEOMETRY_CAMERA = {
    "fixed_camera": {
        "name": "agentview",
        "height": _GEOMETRY_SIZE,
        "width": _GEOMETRY_SIZE,
        "intrinsics": [
            [_GEOMETRY_FOCAL, 0.0, _GEOMETRY_CENTRE],
            [0.0, _GEOMETRY_FOCAL, _GEOMETRY_CENTRE],
            [0.0, 0.0, 1.0],
        ],
        "extrinsics": [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    }
}


class _GeometryEnv(_Env):
    """Render an 8x8 frame whose depth buffer marks exactly one raw pixel."""

    def _obs(self) -> dict[str, Any]:
        size = _GEOMETRY_SIZE
        raw_x, raw_y = _GEOMETRY_RAW_PIXEL
        return {
            "agentview_image": [[[0, 0, 0] for _ in range(size)] for _ in range(size)],
            "agentview_depth": [
                [
                    _GEOMETRY_DEPTH if (row, column) == (raw_y, raw_x) else 9.0
                    for column in range(size)
                ]
                for row in range(size)
            ],
            "robot0_eye_in_hand_image": None,
            "robot0_joint_pos": [0.1] * 7,
        }


def _geometry_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LiberoBackend:
    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.libero.observation._camera_metadata",
        lambda *args, **kwargs: _GEOMETRY_CAMERA,
    )
    return LiberoBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        camera_height=_GEOMETRY_SIZE,
        camera_width=_GEOMETRY_SIZE,
        enable_depth=True,
        suite_loader=lambda name, order: _Suite(),
        env_factory=lambda folder, bddl, **options: _GeometryEnv(succeeds_after=None),
        image_encoder=lambda image: b"png",
        depth_converter=lambda environment, depth: depth,
        clock=lambda: "2026-08-18T00:00:00Z",
    )


def test_libero_back_project_maps_raw_camera_pixel_to_world_point(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The depth row and the calibration row are mirror images, never the same row.

    Indexing the depth buffer with the calibration row (or calibrating with the
    raw row) still returns a finite, plausible point — it just sits on the wrong
    side of the optical axis, which is why this pins both rows at once.
    """

    backend = _geometry_backend(tmp_path, monkeypatch)
    backend.reset(_task(), _context())

    point = backend.back_project(
        camera="fixed_camera",
        pixel_x=_GEOMETRY_RAW_PIXEL[0],
        pixel_y=_GEOMETRY_RAW_PIXEL[1],
    )

    assert point.depth_m == _GEOMETRY_DEPTH
    assert point.world_xyz == pytest.approx(_GEOMETRY_WORLD)


def test_public_back_project_maps_the_upright_pixel_to_libero_raw_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public episode owns the visible-to-stored coordinate boundary."""

    episode = BackendRobotEpisode(
        backend=_geometry_backend(tmp_path, monkeypatch),
        task=_task(),
        reset_context=_context(),
    )
    episode.reset()

    point = episode.back_project(
        camera="fixed_camera",
        pixel_x=_GEOMETRY_UPRIGHT_PIXEL[0],
        pixel_y=_GEOMETRY_UPRIGHT_PIXEL[1],
    )

    assert (point.pixel_x, point.pixel_y) == _GEOMETRY_UPRIGHT_PIXEL
    assert point.depth_m == _GEOMETRY_DEPTH
    assert point.world_xyz == pytest.approx(_GEOMETRY_WORLD)


@pytest.mark.parametrize("missing_depth", [False, True])
def test_evaluation_segment_grounds_current_depth_through_controller_attachment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_depth: bool
) -> None:
    """Constructed camera fixture exercises the actual evaluation attachment.

    SAM3's visible pixel must reach the raw depth pixel once, and settling must
    not make a current point look stale. Missing depth keeps the 2D detection.
    """
    backend = _geometry_backend(tmp_path, monkeypatch)
    if missing_depth:
        monkeypatch.setattr(backend._view, "_depth_converter", lambda env, value: None)
    reset = backend.reset(_task(), _context())
    action = RobotAction(kind="continuous", arguments={"values": list(_ACTION)})
    for _ in range(10):
        backend.execute(action)
    interaction = EpisodeInteraction(
        backend=backend,
        task=_task(),
        reset_context=_context(),
        reset=reset,
        observation=backend.observe(),
        policy_horizon=20,
    )
    episode = BackendRobotEpisode(
        backend=interaction.attach_backend(),
        task=_task(),
        reset_context=_context(),
    )
    episode.reset()

    class Provider:
        def inspect(self, request):
            return PerceptionResult(
                items=(
                    {
                        "camera": "fixed_camera",
                        "centroid_pixel": list(_GEOMETRY_UPRIGHT_PIXEL),
                        "label": "bowl",
                        "score": 0.9,
                    },
                ),
                provider="constructed-sam3-pixel",
            )

    tools = PerceptionTools(provider=Provider(), episode=episode)
    for policy_step in (0, 1):
        response = tools.execute(
            ToolRequest(call_id="segment-test", tool_id="segment", arguments={"query": "bowl"}),
            ExecutionContext(session_id="geometry-test"),
        )
        payload = json.loads(response.stdout)
        assert payload.get("count") == 1, payload
        item = payload["items"][0]
        assert item["grounding_valid"] is not missing_depth
        if missing_depth:
            assert item["world_xyz"] is None
            assert item["grounding_error"]
        else:
            assert item["world_xyz"] == pytest.approx(_GEOMETRY_WORLD)
            assert item["depth_m"] == _GEOMETRY_DEPTH
            assert item["grounding_episode_steps_used"] == policy_step
            assert item["grounding_observation_timestamp"] == backend.observe().timestamp
        assert backend.steps_used == 10 + policy_step
        assert len(interaction.actions) == policy_step
        if policy_step == 0:
            episode.execute(action)
    episode.close()
    backend.close()


def test_libero_depth_failure_keeps_images_and_the_terminal_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Depth is opt-in grounding, so its faults must not cost the observation."""

    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.libero.observation._camera_metadata",
        lambda *args, **kwargs: _GEOMETRY_CAMERA,
    )
    converted = 0

    def failing_converter(environment: Any, depth: Any) -> Any:
        nonlocal converted
        converted += 1
        if converted > 1:
            raise RuntimeError("depth conversion failed")
        return depth

    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        camera_height=_GEOMETRY_SIZE,
        camera_width=_GEOMETRY_SIZE,
        enable_depth=True,
        suite_loader=lambda name, order: _Suite(),
        env_factory=lambda folder, bddl, **options: _GeometryEnv(succeeds_after=1),
        image_encoder=lambda image: b"png",
        depth_converter=failing_converter,
        clock=lambda: "2026-08-18T00:00:00Z",
    )
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is True
    assert transition.success is True
    assert transition.termination_reason == "task_success"
    # The camera frames and the proprio state survive a depth-only fault.
    assert len(transition.observation.artifact_refs) == 1
    assert "observation_warning" not in transition.observation.backend_metadata
    assert transition.observation.backend_metadata["depth_warnings"] == (
        "fixed_camera: RuntimeError: depth conversion failed",
    )
    # Grounding is reported as unavailable rather than answered from stale depth.
    with pytest.raises(RuntimeError, match="no depth for camera"):
        backend.back_project(camera="fixed_camera", pixel_x=0, pixel_y=0)


def test_libero_image_failure_still_returns_the_successful_transition(tmp_path: Path) -> None:
    env = _Env(succeeds_after=1)
    calls = 0

    def encoder(image: Any) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("artifact disk full")
        return b"png"

    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        suite_loader=lambda name, order: _Suite(),
        env_factory=lambda folder, bddl, *, camera_height, camera_width: env,
        image_encoder=encoder,
    )
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is True
    assert transition.success is True
    assert transition.observation.state["proprio"]["robot0_eef_pos"] == (0.0, 0.1, 0.2)
    assert transition.observation.backend_metadata["observation_warning"]


def test_libero_noncanonical_step_data_is_degraded_without_losing_success(
    tmp_path: Path,
) -> None:
    class _DivergedEnv(_Env):
        def _obs(self) -> dict[str, Any]:
            observation = super()._obs()
            if self.steps:
                observation["robot0_eef_pos"] = [float("nan"), 0.1, 0.2]
            return observation

        def step(self, action: list[float]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            observation, _reward, done, info = super().step(action)
            return observation, float("nan"), done, info

    env = _DivergedEnv(succeeds_after=1)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is True and transition.success is True
    assert transition.observation is backend.observe()
    assert "robot0_eef_pos" not in transition.observation.state["proprio"]
    assert transition.observation.backend_metadata["dropped_state_fields"] == ("robot0_eef_pos",)
    assert "reward" not in transition.info
    assert transition.info["transition_warnings"]


def test_libero_recorder_failure_does_not_discard_the_transition(tmp_path: Path) -> None:
    env = _Env(succeeds_after=1)

    class _FailingSink:
        calls = 0

        def __init__(self, path: Path, fps: int) -> None:
            self.path = path

        def append(self, frame: Any) -> None:
            type(self).calls += 1
            if type(self).calls > 1:
                raise OSError("artifact disk full")

        def close(self) -> None:
            pass

    backend = _backend(
        env,
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        video_sink_factory=_FailingSink,
    )
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is True
    assert transition.success is True
    assert backend._recorder is not None
    assert backend._recorder.active is False
    import json

    episode = json.loads((tmp_path / "rollout" / "episode-000" / "episode.json").read_text())
    assert episode["summary"]["reason"] == "recording_failed"
    assert "artifact disk full" in episode["summary"]["recorder_error"]
    assert episode["summary"]["steps_recorded"] == 1


def test_libero_backend_leaves_evaluator_horizon_outside_native_execution(
    tmp_path: Path,
) -> None:
    env = _Env(succeeds_after=None)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is False
    assert transition.truncated is False
    assert transition.success is None
    assert transition.termination_reason is None


def test_libero_backend_truncates_at_the_native_simulator_horizon(
    tmp_path: Path,
) -> None:
    env = _Env(succeeds_after=None, native_horizon=2)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    first = backend.execute(_action())
    second = backend.execute(_action())

    assert first.done is False
    assert first.info["native_done"] is False
    assert second.terminated is False
    assert second.truncated is True
    assert second.success is False
    assert second.termination_reason == "native_horizon"
    assert second.info == {
        "native_step": 2,
        "reward": 0.0,
        "official_done": False,
        "official_success": False,
        "native_done": True,
        "requested_action": _ACTION,
        "executed_action": _ACTION,
    }
    assert backend.steps_used == 2
    assert len(env.actions) == 2
    with pytest.raises(RuntimeError, match="after the episode is terminal"):
        backend.execute(_action())
    assert len(env.actions) == 2


def test_libero_rejects_done_and_success_oracle_disagreement(tmp_path: Path) -> None:
    class _DoneEnv(_Env):
        def step(self, action: list[float]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            observation, reward, _done, info = super().step(action)
            return observation, reward, True, info

    env = _DoneEnv(succeeds_after=None)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    with pytest.raises(LiberoConformanceError, match="done and check_success.*disagree") as raised:
        backend.execute(_action())

    assert raised.value.steps_used == 1
    assert raised.value.official_done is True
    assert raised.value.official_success is False
    assert raised.value.observation.backend_metadata["steps_used"] == 1
    assert backend.steps_used == 1
    assert env.closed is True
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_libero_malformed_step_return_preserves_completed_native_step(tmp_path: Path) -> None:
    class _MalformedSecondReturnEnv(_Env):
        def step(self, action: list[float]) -> Any:
            result = super().step(action)
            return result[:3] if self.steps == 2 else result

    env = _MalformedSecondReturnEnv(succeeds_after=None)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    first = backend.execute(_action())
    with pytest.raises(ValueError, match="env.step must return"):
        backend.execute(_action())

    assert first.steps_used == 1
    assert env.steps == 2
    assert len(env.actions) == 2
    assert backend.steps_used == 2
    assert env.closed is True
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_libero_backend_rejects_opaque_action_chunks(
    tmp_path: Path,
) -> None:
    env = _Env(succeeds_after=2)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    with pytest.raises(RobotProtocolError, match="exactly one flat 7-D native Action") as raised:
        backend.execute(_action([list(_ACTION), list(_ACTION), list(_ACTION)]))
    assert isinstance(raised.value, ValueError)

    assert env.actions == []
    assert backend.steps_used == 0


@pytest.mark.parametrize(
    ("case", "message", "legacy_type"),
    [
        ("wrong_kind", "require kind='continuous'", ValueError),
        ("missing_values", "numeric arguments.values array", ValueError),
        ("empty_values", "must not be empty", ValueError),
        ("nested_values", "exactly one flat 7-D", ValueError),
        ("nonnumeric_value", "must be numeric", TypeError),
        ("wrong_dimension", "require 7 values", ValueError),
        ("nonfinite_value", "must be finite", ValueError),
    ],
)
def test_libero_action_contract_errors_are_typed_protocol_errors(
    tmp_path: Path,
    case: str,
    message: str,
    legacy_type: type[Exception],
) -> None:
    env = _Env(succeeds_after=None)
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    with pytest.raises(RobotProtocolError, match=message) as raised:
        backend.execute(_malformed_action(case))

    assert isinstance(raised.value, legacy_type)
    assert env.actions == []
    assert backend.steps_used == 0


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("wrong_kind", "require kind='continuous'"),
        ("nonnumeric_value", "must be numeric"),
        ("wrong_dimension", "require 7 values"),
        ("nonfinite_value", "must be finite"),
    ],
)
def test_episode_classifies_malformed_libero_actions_as_protocol_invalid(
    tmp_path: Path,
    case: str,
    message: str,
) -> None:
    env = _Env(succeeds_after=None)
    backend = _backend(env, tmp_path / "artifacts")

    result = run_robot_episode(
        _episode_spec(),
        _ActionDriver(_malformed_action(case)),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.POLICY
    assert message in (result.error or "")
    assert result.policy_steps == 0
    assert len(env.actions) == 1  # Settling succeeded; malformed policy action did not execute.


def test_libero_backend_rejects_a_different_suite_task(tmp_path: Path) -> None:
    backend = _backend(_Env(), tmp_path / "artifacts")

    with pytest.raises(RobotProtocolError, match="task spec mismatch") as raised:
        backend.reset(_task(task_name="a_different_task"), _context())
    assert isinstance(raised.value, ValueError)

    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_libero_failed_rereset_invalidates_the_previous_episode(tmp_path: Path) -> None:
    env = _Env()
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    with pytest.raises(RobotProtocolError, match="out of range") as raised:
        backend.reset(_task(), _context(initial_state_index=99))
    assert isinstance(raised.value, ValueError)

    assert env.closed is True
    with pytest.raises(RobotEvidenceError, match="unknown"):
        _ = backend.success
    assert backend.steps_used == 0
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.execute(_action())


def test_libero_backend_rejects_different_task_language(tmp_path: Path) -> None:
    suite = _Suite()
    suite.task.language = "a different task"
    backend = _backend(_Env(), tmp_path / "artifacts", suite=suite)

    with pytest.raises(ValueError, match="prepared instruction"):
        backend.reset(_task(), _context())


def test_libero_backend_validates_the_prepared_payload(tmp_path: Path) -> None:
    backend = _backend(_Env(), tmp_path / "artifacts")

    with pytest.raises(ValueError, match="missing"):
        backend.reset(
            RobotTask(
                task_id="t",
                benchmark="libero",
                instruction=_INSTRUCTION,
                environment_version="libero-v1.0.1",
                backend_metadata={"suite": "libero_spatial"},
            ),
            _context(),
        )
    with pytest.raises(
        ValueError, match="benchmark 'libero' does not include LIBERO suite 'libero_11'"
    ):
        backend.reset(
            _task(suite="libero_11", problem_folder="libero_11"),
            _context(),
        )
    with pytest.raises(ValueError, match="out of range"):
        backend.reset(_task(), _context(initial_state_index=9))
    with pytest.raises(ValueError, match="evaluator-owned"):
        backend.reset(_task(max_episode_steps=9), _context())
    with pytest.raises(ValueError, match="evaluator-owned"):
        backend.reset(_task(initial_state_index=1), _context())
    # An empty environment_version no longer reaches the backend at all: the
    # RobotTask record refuses it as a required identity field.
    with pytest.raises(ValueError, match="environment_version"):
        RobotTask(
            task_id="t",
            benchmark="libero",
            instruction=_INSTRUCTION,
            environment_version="  ",
            backend_metadata=dict(_task().backend_metadata),
        )


def test_libero_backend_rejects_an_environment_version_mismatch(tmp_path: Path) -> None:
    backend = _backend(_Env(), tmp_path / "artifacts", environment_version="libero-v1.0.2")

    with pytest.raises(ValueError, match="environment_version mismatch"):
        backend.reset(_task(), _context())


def test_libero_backend_requires_artifact_store_for_camera_observations() -> None:
    backend = _backend(_Env(), None)

    with pytest.raises(RuntimeError, match="artifact_store"):
        backend.reset(_task(), _context())


def test_libero_backend_validates_actions_and_closes_the_environment(
    tmp_path: Path,
) -> None:
    env = _Env()
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    with pytest.raises(TypeError, match="must be numeric"):
        backend.execute(_action([True] * 7))
    with pytest.raises(ValueError, match="7 values"):
        backend.execute(_action([0.1, -0.2]))
    assert env.actions == []

    backend.close()
    backend.close()
    assert env.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        backend.observe()


def test_libero_post_step_contract_failure_invalidates_the_episode(tmp_path: Path) -> None:
    class _BrokenOracleEnv(_Env):
        def check_success(self) -> bool:
            if self.steps:
                raise RuntimeError("success oracle disconnected")
            return False

    env = _BrokenOracleEnv()
    backend = _backend(env, tmp_path / "artifacts")
    backend.reset(_task(), _context())

    with pytest.raises(RuntimeError, match="oracle disconnected"):
        backend.execute(_action())

    assert env.closed is True
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_libero_backend_preserves_raw_camera_orientation(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    captured: list[Any] = []

    def _encoder(image: Any) -> bytes:
        captured.append(np.asarray(image))
        return b"png"

    class _TinyImageEnv(_Env):
        def _obs(self) -> dict[str, Any]:
            return {
                "agentview_image": np.asarray([[[0, 0, 0]], [[255, 255, 255]]], dtype=np.uint8),
                "robot0_joint_pos": [0.1] * 7,
            }

    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        suite_loader=lambda name, order: _Suite(),
        env_factory=lambda folder, bddl, *, camera_height, camera_width: _TinyImageEnv(),
        image_encoder=_encoder,
        clock=lambda: "2026-08-16T00:00:00Z",
    )

    reset = backend.reset(_task(), _context())
    public = to_public_robot_observation(reset.observation)

    assert captured and captured[0][0][0][0] == 0
    assert reset.info["environment"]["image_orientation"] == "raw"
    assert public.rgb_views[0].orientation is RobotImageOrientation.RAW


def test_recorded_video_frames_are_upright_and_never_mirrored(tmp_path: Path) -> None:
    """The episode video must show the scene, not the raw render buffer.

    The Backend stores the raw MuJoCo buffer, which is upside down, and the
    video was written straight from it. The correction is a single-axis flip:
    a 180-degree turn would land the scene right way up and mirrored, so a
    reviewer watching the arm reach left would be watching an arm that reached
    right. The frame here is asymmetric on both axes so the two mistakes are
    distinguishable: the marked corner must move rows, and only rows.
    """

    import numpy as np

    captured: list[Any] = []

    class _Sink:
        def __init__(self, path: Path, fps: int) -> None:
            del path, fps

        def append(self, frame: Any) -> None:
            captured.append(np.asarray(frame))

        def close(self) -> None:
            return None

    # Top-left marked red, top-right green: raw storage puts them on the
    # bottom row of the true scene.
    stored = np.zeros((2, 2, 3), dtype=np.uint8)
    stored[0, 0] = (255, 0, 0)
    stored[0, 1] = (0, 255, 0)

    class _FramedEnv(_Env):
        def _obs(self) -> dict[str, Any]:
            observation = super()._obs()
            observation["agentview_image"] = stored.copy()
            return observation

    backend = _backend(
        _FramedEnv(),
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        video_sink_factory=_Sink,
    )
    backend.reset(_task(), _context())

    assert captured
    frame = captured[0]
    assert frame.flags["C_CONTIGUOUS"]
    # Flipped top to bottom: the marks move to the bottom row, columns intact.
    assert np.array_equal(frame, stored[::-1])
    # And provably not turned 180, which would also swap the columns.
    assert not np.array_equal(frame, stored[::-1, ::-1])


def test_libero_backend_records_a_dense_episode_trace_and_video(tmp_path: Path) -> None:
    import json

    videos: list[tuple[Path, list[Any], int]] = []

    class _Sink:
        def __init__(self, path: Path, fps: int) -> None:
            self.path = path
            self.fps = fps
            self.frames: list[Any] = []

        def append(self, frame: Any) -> None:
            self.frames.append(frame)

        def close(self) -> None:
            self.path.write_bytes(b"mp4")
            videos.append((self.path, self.frames, self.fps))

    env = _Env()
    backend = _backend(
        env,
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        record_fps=10,
        video_sink_factory=_Sink,
    )
    backend.reset(_task(), _context())
    backend.execute(_action())
    backend.execute(_action())

    episode_dir = tmp_path / "rollout" / "episode-000"
    trace = [
        json.loads(line)
        for line in (episode_dir / "trace.jsonl").read_text().splitlines()
        if line.strip()
    ]
    # Reset frame plus one line per simulator step, indexed by cumulative steps_used.
    assert [record["step"] for record in trace] == [0, 1, 2]
    assert trace[0]["action"] is None
    assert trace[1]["action"] == list(_ACTION)
    assert trace[1]["terminated"] is False and trace[1]["reward"] == 0.0
    assert trace[2]["terminated"] is True and trace[2]["success"] is True
    assert trace[2]["reward"] == 1.0
    assert trace[1]["proprio"]["robot0_eef_pos"] == [0.0, 0.1, 0.2]

    episode = json.loads((episode_dir / "episode.json").read_text())
    assert episode["instruction"] == _INSTRUCTION
    assert episode["environment"]["task_name"] == _TASK_NAME
    assert episode["summary"] == {
        "reason": "task_success",
        "steps_recorded": 2,
        "frames_recorded": 3,
        "finished_at": "2026-08-16T00:00:00Z",
    }
    assert videos and videos[0][0] == episode_dir / "episode.mp4"
    assert len(videos[0][1]) == 3 and videos[0][2] == 10


def test_libero_backend_recorder_closes_open_episodes(tmp_path: Path) -> None:
    videos: list[Path] = []

    class _Sink:
        def __init__(self, path: Path, fps: int) -> None:
            self.path = path

        def append(self, frame: Any) -> None:
            pass

        def close(self) -> None:
            self.path.write_bytes(b"mp4")
            videos.append(self.path)

    env = _Env(succeeds_after=None)
    backend = _backend(
        env,
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        video_sink_factory=_Sink,
    )
    backend.reset(_task(), _context(episode_id="episode-1"))
    backend.execute(_action())
    # A new reset supersedes the open episode; close() flushes the last one.
    backend.reset(_task(), _context(episode_id="episode-2"))
    backend.close()

    import json

    first = json.loads((tmp_path / "rollout" / "episode-000" / "episode.json").read_text())
    second = json.loads((tmp_path / "rollout" / "episode-001" / "episode.json").read_text())
    assert first["summary"]["reason"] == "superseded_by_reset"
    assert first["summary"]["steps_recorded"] == 1
    assert second["summary"]["reason"] == "backend_closed"
    assert len(videos) == 2


def test_libero_backend_video_failure_still_closes_the_simulator(tmp_path: Path) -> None:
    import json

    class _BrokenSink:
        def __init__(self, path: Path, fps: int) -> None:
            pass

        def append(self, frame: Any) -> None:
            pass

        def close(self) -> None:
            raise RuntimeError("no ffmpeg plugin")

    env = _Env(succeeds_after=None)
    backend = _backend(
        env,
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        video_sink_factory=_BrokenSink,
    )
    backend.reset(_task(), _context())
    backend.execute(_action())

    with pytest.raises(RuntimeError, match="no ffmpeg plugin"):
        backend.close()

    # The env must not leak behind an unrepeatable close(), and the episode
    # metadata must record the video failure honestly.
    assert env.closed is True
    episode = json.loads((tmp_path / "rollout" / "episode-000" / "episode.json").read_text())
    assert episode["summary"]["reason"] == "backend_closed"
    assert "no ffmpeg plugin" in episode["summary"]["video_error"]
    assert episode["summary"]["steps_recorded"] == 1


def test_libero_backend_failed_reset_leaves_the_backend_inactive(tmp_path: Path) -> None:
    env = _Env()
    calls = {"count": 0}

    def _factory(folder: str, bddl: str, *, camera_height: int, camera_width: int) -> Any:
        calls["count"] += 1
        if calls["count"] > 1:
            raise FileNotFoundError("bddl file gone")
        return env

    store = ArtifactStore(tmp_path / "artifacts")
    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=store,
        suite_loader=lambda name, order: _Suite(),
        env_factory=_factory,
        image_encoder=lambda image: b"png",
        clock=lambda: "2026-08-17T00:00:00Z",
    )
    backend.reset(_task(), _context())
    first = backend.observe()
    assert first is not None

    with pytest.raises(FileNotFoundError):
        backend.reset(_task(task_index=4), _context(episode_id="episode-2"))

    # The stale episode must not survive the failed re-reset.
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_episode_recorder_numbering_survives_directory_collisions(tmp_path: Path) -> None:
    from alphaapollo.common.execution.robotics.backends import EpisodeRecorder

    root = tmp_path / "rollout"
    (root / "episode-000").mkdir(parents=True)
    (root / "episode-002").mkdir()

    class _NullSink:
        def __init__(self, path: Path, fps: int) -> None:
            pass

        def append(self, frame: Any) -> None:
            pass

        def close(self) -> None:
            pass

    recorder = EpisodeRecorder(root, video_sink_factory=_NullSink)

    # Two existing dirs -> index 2 collides with the pre-created episode-002;
    # mkdir itself must be the collision test, retrying to 003.
    episode_dir = recorder.start({"task": "t"})

    assert episode_dir.name == "episode-003"
    recorder.finish(reason="test")


def test_libero_backend_refuses_an_env_without_a_success_oracle(tmp_path: Path) -> None:
    class _NoOracleEnv(_Env):
        check_success = None  # type: ignore[assignment]

    backend = _backend(_NoOracleEnv(), tmp_path / "artifacts")

    # robosuite's done is also True on horizon timeout, so success falling
    # back to done would fabricate positives; the backend must fail closed.
    with pytest.raises(RuntimeError, match="check_success oracle"):
        backend.reset(_task(), _context())
    with pytest.raises(RuntimeError, match="reset must be called|reset is required"):
        backend.observe()


def test_libero_backend_finds_the_oracle_one_wrapper_down(tmp_path: Path) -> None:
    inner = _Env()

    class _Wrapper:
        def __init__(self) -> None:
            self.env = inner

        def seed(self, seed: int) -> None:
            inner.seed(seed)

        def reset(self) -> dict[str, Any]:
            return inner.reset()

        def set_init_state(self, state: Any) -> dict[str, Any]:
            return inner.set_init_state(state)

        def step(self, action: list[float]) -> Any:
            return inner.step(action)

        def close(self) -> None:
            inner.close()

    backend = _backend(_Wrapper(), tmp_path / "artifacts")  # type: ignore[arg-type]
    backend.reset(_task(), _context())
    backend.execute(_action())
    transition = backend.execute(_action())

    assert transition.terminated is True and transition.success is True


def test_libero_rejects_an_initially_satisfied_task(tmp_path: Path) -> None:
    env = _Env(succeeds_after=0)
    backend = _backend(env, tmp_path / "artifacts")

    with pytest.raises(RobotProtocolError, match="initial state is already successful") as raised:
        backend.reset(_task(), _context())
    assert isinstance(raised.value, RuntimeError)

    assert env.closed is True


def test_episode_classifies_libero_initial_success_as_protocol_invalid(
    tmp_path: Path,
) -> None:
    backend = _backend(_Env(succeeds_after=0), tmp_path / "artifacts")

    result = run_robot_episode(_episode_spec(), _NeverCalledDriver(), backend)

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is None
    assert "initial state is already successful" in (result.error or "")


def test_episode_classifies_missing_libero_source_identity_as_evidence_invalid(
    tmp_path: Path,
) -> None:
    metadata = dict(_task().backend_metadata)
    del metadata["source_revision"]
    task = RobotTask(
        task_id=_task().task_id,
        benchmark="libero",
        instruction=_INSTRUCTION,
        environment_version=_task().environment_version,
        backend_metadata=metadata,
    )
    backend = _backend(_Env(succeeds_after=None), tmp_path / "artifacts")

    result = run_robot_episode(
        _episode_spec(task=task),
        _NeverCalledDriver(),
        backend,
    )

    assert result.validity is EpisodeValidity.EVIDENCE_INVALID
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is None
    assert "missing source_revision" in (result.error or "")


def test_episode_classifies_mismatched_libero_source_identity_as_protocol_invalid(
    tmp_path: Path,
) -> None:
    backend = _backend(_Env(succeeds_after=None), tmp_path / "artifacts")

    result = run_robot_episode(
        _episode_spec(task=_task(source_revision="0" * 40)),
        _NeverCalledDriver(),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is None
    assert "official LIBERO tasks require source_revision" in (result.error or "")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("task_index", "3"),
        ("task_order_index", True),
    ],
)
def test_episode_classifies_malformed_libero_task_indices_as_protocol_invalid(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    backend = _backend(_Env(succeeds_after=None), tmp_path / "artifacts")

    result = run_robot_episode(
        _episode_spec(task=_task(**{field: value})),
        _NeverCalledDriver(),
        backend,
    )

    assert result.validity is EpisodeValidity.PROTOCOL_INVALID
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is None
    assert f"LIBERO {field} must be an integer" in (result.error or "")


def test_libero_reset_recording_failure_aborts_recorder(tmp_path: Path) -> None:
    env = _Env()

    def failing_sink(path: Path, fps: int) -> Any:
        raise RuntimeError("video sink failed")

    backend = _backend(
        env,
        tmp_path / "artifacts",
        record_dir=tmp_path / "rollout",
        video_sink_factory=failing_sink,
    )

    with pytest.raises(RuntimeError, match="video sink failed"):
        backend.reset(_task(), _context())

    assert backend._recorder is not None
    assert backend._recorder.active is False


def test_libero_backend_refuses_a_suite_task_missing_spec_attributes(
    tmp_path: Path,
) -> None:
    class _BareTask:
        name = _TASK_NAME
        language = _INSTRUCTION
        problem_folder = "libero_spatial"
        bddl_file = f"{_TASK_NAME}.bddl"
        init_states_file = None  # absent attribute must fail closed

    suite = _Suite()
    suite.task = _BareTask()  # type: ignore[assignment]
    backend = _backend(_Env(), tmp_path / "artifacts", suite=suite)

    with pytest.raises(ValueError, match="cannot verify the prepared init_states_file"):
        backend.reset(_task(), _context())


def test_libero_failure_paths_report_the_cause_not_the_close_error(tmp_path: Path) -> None:
    class _UncloseableEnv(_Env):
        def close(self) -> None:
            super().close()
            raise RuntimeError("mujoco context teardown failed")

    solved = _UncloseableEnv(succeeds_after=0)
    backend = _backend(solved, tmp_path / "artifacts")

    with pytest.raises(RuntimeError, match="initial state is already successful"):
        backend.reset(_task(), _context())
    assert solved.closed is True

    class _ExplodingStep(_UncloseableEnv):
        def step(self, action: list[float]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            raise RuntimeError("mujoco step exploded")

    stepping = _ExplodingStep()
    stepping_backend = _backend(stepping, tmp_path / "artifacts")
    stepping_backend.reset(_task(), _context())

    with pytest.raises(RuntimeError, match="mujoco step exploded"):
        stepping_backend.execute(_action())
    assert stepping.closed is True


def test_libero_backend_records_no_distribution_for_a_libero_checkout(tmp_path: Path) -> None:
    reset = _backend(_Env(), tmp_path / "artifacts").reset(_task(), _context())

    assert reset.info["environment"]["package_distribution"] is None
    assert reset.info["environment"]["import_root"] == "libero.libero"


def test_libero_backend_refuses_an_unknown_benchmark(tmp_path: Path) -> None:
    backend = _backend(_Env(), tmp_path / "artifacts")
    task = RobotTask(
        task_id="t",
        benchmark="othersim",
        instruction=_INSTRUCTION,
        environment_version="othersim@921c9a5",
        backend_metadata=dict(_task().backend_metadata),
    )

    with pytest.raises(ValueError, match="cannot reset benchmark 'othersim'"):
        backend.reset(task, _context())


# --- Package selection in the default factories ----------------------------
#
# The defaults are the only code that reaches a real simulator package, so the
# choice of package is exercised here against stub modules rather than through
# the injected factories the episode tests use.


def _install_stub_packages(monkeypatch: pytest.MonkeyPatch, *, bddl_root: Path) -> dict[str, Any]:
    """Register importable stand-ins for both simulator packages.

    Each stub answers for exactly one distribution, so a lookup that reached
    the wrong package would return that package's marker instead of raising.
    """

    seen: dict[str, Any] = {}
    for import_root, suites in (
        ("libero.libero", ("libero_spatial", "libero_object", "libero_goal")),
    ):
        top = ModuleType(import_root.split(".", 1)[0])
        package = ModuleType(import_root)
        benchmark = ModuleType(f"{import_root}.benchmark")
        envs = ModuleType(f"{import_root}.envs")

        benchmark.get_benchmark_dict = (  # type: ignore[attr-defined]
            lambda root=import_root, names=suites: {
                name: (lambda order, root=root, name=name: f"{root}:{name}:{order}")
                for name in names
            }
        )
        package.get_libero_path = (  # type: ignore[attr-defined]
            lambda key, root=import_root: str(bddl_root / root.split(".", 1)[0] / key)
        )

        def _env(
            *,
            bddl_file_name: str,
            camera_heights: int,
            camera_widths: int,
            camera_depths: bool = False,
            root=import_root,
        ):
            seen[root] = bddl_file_name
            return f"{root}:{bddl_file_name}:{camera_heights}x{camera_widths}:{camera_depths}"

        envs.OffScreenRenderEnv = _env  # type: ignore[attr-defined]
        for name, module in (
            (import_root.split(".", 1)[0], top),
            (import_root, package),
            (f"{import_root}.benchmark", benchmark),
            (f"{import_root}.envs", envs),
        ):
            monkeypatch.setitem(sys.modules, name, module)
    return seen


def test_default_suite_loader_reads_each_suite_from_its_own_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_stub_packages(monkeypatch, bddl_root=tmp_path)

    assert libero_backend._default_suite_loader("libero_spatial", 2) == (
        "libero.libero:libero_spatial:2"
    )


def test_default_suite_loader_refuses_a_suite_no_benchmark_owns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_stub_packages(monkeypatch, bddl_root=tmp_path)

    with pytest.raises(ValueError, match="belongs to no supported benchmark"):
        libero_backend._default_suite_loader("libero_spatial_trigger", 0)


def test_default_env_factory_reads_bddl_assets_from_its_own_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _install_stub_packages(monkeypatch, bddl_root=tmp_path)
    expected_root = "libero.libero"
    problem_folder = "libero_spatial"
    top = "libero"
    folder = tmp_path / top / "bddl_files" / problem_folder
    folder.mkdir(parents=True)
    (folder / f"{_TASK_NAME}.bddl").write_text("(define)")

    env = libero_backend._default_env_factory(
        problem_folder,
        f"{_TASK_NAME}.bddl",
        camera_height=128,
        camera_width=128,
    )

    assert env.startswith(f"{expected_root}:")
    assert seen == {expected_root: str(folder / f"{_TASK_NAME}.bddl")}
    # Depth is opt-in, so the package's own factory must be asked for it
    # explicitly rather than inheriting whatever the simulator defaults to.
    assert env.endswith(":False")


def test_libero_distributions_claim_disjoint_suites() -> None:
    seen: set[str] = set()
    for record in libero_tasks.LIBERO_DISTRIBUTIONS:
        assert not seen & set(record.suites)
        seen |= set(record.suites)
    assert len(seen) == sum(len(record.suites) for record in libero_tasks.LIBERO_DISTRIBUTIONS)


def test_libero_distributions_cover_exactly_the_prepared_suites() -> None:
    """Every suite a preparer can publish must be one this backend accepts."""

    suites = {record.benchmark: record.suites for record in libero_tasks.LIBERO_DISTRIBUTIONS}
    assert suites["libero"] == prepare_libero.LIBERO_SUITES
    assert set(suites["liberopro"]) == set(prepare_liberopro.LIBEROPRO_SUITES)
    assert set(suites) == {"libero", "liberopro"}


def _stub_official_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    revision: str = libero_tasks._OFFICIAL_LIBERO_REVISION,
    dirty: bool = False,
    foreign_module: bool = False,
    wrong_resource: str | None = None,
) -> Path:
    checkout = tmp_path / "libero-checkout"
    (checkout / ".git").mkdir(parents=True)
    source_root = checkout / "libero" / "libero"
    for relative in ("benchmark", "envs", "bddl_files", "init_files", "assets"):
        (source_root / relative).mkdir(parents=True)
    config_dir = tmp_path / "libero-config"
    config_dir.mkdir()
    config_file = config_dir / "config.yaml"
    config_file.write_text("configured: true\n")

    package = ModuleType("libero.libero")
    package.__file__ = str(source_root / "__init__.py")
    package.config_file = str(config_file)  # type: ignore[attr-defined]
    resources = {
        "bddl_files": source_root / "bddl_files",
        "init_states": source_root / "init_files",
        "assets": source_root / "assets",
    }
    if wrong_resource is not None:
        resources[wrong_resource] = tmp_path / f"foreign-{wrong_resource}"
        resources[wrong_resource].mkdir()
    package.get_libero_path = lambda key: str(resources[key])  # type: ignore[attr-defined]
    benchmark = ModuleType("libero.libero.benchmark")
    benchmark.__file__ = str(
        (tmp_path / "foreign-benchmark.py")
        if foreign_module
        else (source_root / "benchmark" / "__init__.py")
    )
    envs = ModuleType("libero.libero.envs")
    envs.__file__ = str(source_root / "envs" / "__init__.py")

    def git_output(_checkout: Path, *args: str) -> str:
        if args == ("rev-parse", "HEAD"):
            return revision
        if args == ("status", "--porcelain", "--untracked-files=normal"):
            return " M libero/libero/__init__.py" if dirty else ""
        raise AssertionError(args)

    modules = {None: package, "benchmark": benchmark, "envs": envs}
    monkeypatch.setattr(libero_backend, "_OFFICIAL_LIBERO_CHECKOUT", checkout)
    monkeypatch.setattr(libero_backend, "_git_output", git_output)
    monkeypatch.setattr(
        libero_backend,
        "_import_distribution",
        lambda distribution, submodule=None: modules[submodule],
    )
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(config_dir))
    return checkout


def test_official_runtime_preflight_records_pinned_sources_and_resources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkout = _stub_official_runtime(monkeypatch, tmp_path)

    provenance = libero_backend._preflight_official_libero_runtime()

    assert provenance["revision"] == libero_tasks._OFFICIAL_LIBERO_REVISION
    assert provenance["checkout"] == str(checkout.resolve())
    assert Path(provenance["modules"]["libero.libero.benchmark"]).is_relative_to(checkout.resolve())
    assert provenance["resources"]["init_states"].endswith("libero/libero/init_files")


def test_official_runtime_preflight_rechecks_checkout_after_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_official_runtime(monkeypatch, tmp_path)
    libero_backend._preflight_official_libero_runtime()
    original_git_output = libero_backend._git_output

    def dirty_git_output(checkout: Path, *args: str) -> str:
        if args == ("status", "--porcelain", "--untracked-files=normal"):
            return " M libero/libero/__init__.py"
        return original_git_output(checkout, *args)

    monkeypatch.setattr(libero_backend, "_git_output", dirty_git_output)

    with pytest.raises(RuntimeError, match="checkout is dirty"):
        libero_backend._preflight_official_libero_runtime()


def test_official_runtime_preflight_rechecks_config_after_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _stub_official_runtime(monkeypatch, tmp_path)
    libero_backend._preflight_official_libero_runtime()
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "missing-config"))

    with pytest.raises(RuntimeError, match="config is missing"):
        libero_backend._preflight_official_libero_runtime()


def test_official_runtime_preflight_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_official_runtime(
        monkeypatch,
        tmp_path / "revision",
        revision="0" * 40,
    )
    with pytest.raises(RuntimeError, match="revision mismatch"):
        libero_backend._preflight_official_libero_runtime()

    _stub_official_runtime(monkeypatch, tmp_path / "dirty", dirty=True)
    with pytest.raises(RuntimeError, match="checkout is dirty"):
        libero_backend._preflight_official_libero_runtime()

    _stub_official_runtime(monkeypatch, tmp_path / "foreign", foreign_module=True)
    with pytest.raises(RuntimeError, match="outside pinned official LIBERO source"):
        libero_backend._preflight_official_libero_runtime()

    _stub_official_runtime(monkeypatch, tmp_path / "resource", wrong_resource="assets")
    with pytest.raises(RuntimeError, match="assets root.*does not match"):
        libero_backend._preflight_official_libero_runtime()


def test_official_runtime_preflight_requires_initialized_submodule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkout = tmp_path / "missing-submodule"
    checkout.mkdir()
    monkeypatch.setattr(libero_backend, "_OFFICIAL_LIBERO_CHECKOUT", checkout)

    with pytest.raises(RuntimeError, match="submodule is not initialized"):
        libero_backend._preflight_official_libero_runtime()


def test_libero_backend_rejects_mixed_real_and_fake_runtime_injection() -> None:
    with pytest.raises(ValueError, match="must both be explicitly injected"):
        LiberoBackend(suite_loader=lambda suite, order: _Suite())
    with pytest.raises(ValueError, match="must both be explicitly injected"):
        LiberoBackend(env_factory=lambda folder, bddl, **options: _Env())


def test_default_official_runtime_requires_pinned_source_revision_before_loading() -> None:
    backend = LiberoBackend()
    task = _task(source_revision="0" * 40)

    with pytest.raises(ValueError, match="official LIBERO tasks require source_revision"):
        backend.reset(task, _context())


def test_libero_task_requires_source_revision_with_rebuild_guidance(tmp_path: Path) -> None:
    backend = _backend(_Env(), tmp_path / "artifacts")
    metadata = dict(_task().backend_metadata)
    del metadata["source_revision"]
    task = RobotTask(
        task_id=_task().task_id,
        benchmark="libero",
        instruction=_INSTRUCTION,
        environment_version=_task().environment_version,
        backend_metadata=metadata,
    )

    with pytest.raises(RobotEvidenceError, match="missing source_revision.*rebuild") as raised:
        backend.reset(task, _context())
    assert isinstance(raised.value, ValueError)


def test_default_official_runtime_provenance_is_returned_by_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = _Env(succeeds_after=None)
    suite = _Suite()
    provenance = {
        "benchmark": "libero",
        "revision": libero_tasks._OFFICIAL_LIBERO_REVISION,
    }
    monkeypatch.setattr(
        libero_backend,
        "_preflight_official_libero_runtime",
        lambda: dict(provenance),
    )
    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend._suite_loader = lambda name, order: suite
    backend._env_factory = lambda folder, bddl, **options: env
    task = RobotTask(
        task_id=_task().task_id,
        benchmark="libero",
        instruction=_INSTRUCTION,
        environment_version=_task().environment_version,
        backend_metadata=dict(_task().backend_metadata),
    )

    reset = backend.reset(task, _context())

    assert reset.info["runtime_provenance"] == provenance
    assert suite.requested == [3]


@pytest.mark.parametrize(
    ("provenance", "expected_validity", "message"),
    [
        (
            {"benchmark": "libero"},
            EpisodeValidity.EVIDENCE_INVALID,
            "runtime provenance is missing benchmark or revision",
        ),
    ],
)
def test_episode_classifies_invalid_official_runtime_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    provenance: dict[str, str],
    expected_validity: EpisodeValidity,
    message: str,
) -> None:
    monkeypatch.setattr(
        libero_backend,
        "_preflight_official_libero_runtime",
        lambda: dict(provenance),
    )
    backend = LiberoBackend(
        seed_scope="task_environment",
        gripper_rule="continuous",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend._suite_loader = lambda name, order: _Suite()
    backend._env_factory = lambda folder, bddl, **options: _Env(succeeds_after=None)

    result = run_robot_episode(_episode_spec(), _NeverCalledDriver(), backend)

    assert result.validity is expected_validity
    assert result.failure_stage is EpisodeFailureStage.RESET
    assert result.reset is None
    assert message in (result.error or "")


def test_default_official_runtime_rejects_prepared_runtime_revision_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        libero_backend,
        "_preflight_official_libero_runtime",
        lambda: {"benchmark": "libero", "revision": "0" * 40},
    )
    backend = LiberoBackend()

    with pytest.raises(RobotProtocolError, match="does not match runtime provenance"):
        backend.reset(_task(), _context())


def test_libero_backend_touches_its_environment_from_one_thread(tmp_path: Path) -> None:
    """Pin the GL thread affinity the native environment needs.

    MuJoCo binds an offscreen context to the thread that created it and, under
    OSMesa, rendering from another thread returns a partially written buffer
    rather than raising. One episode is driven from more than one thread: the
    evaluation controller resets and settles it, and the Agent runtime steps it
    from a slot worker. The Backend therefore owns the affinity so that neither
    caller has to, and the environment sees exactly one thread.
    """

    import threading
    from concurrent.futures import ThreadPoolExecutor

    seen: list[str] = []

    class _ThreadRecordingEnv(_Env):
        def reset(self) -> dict[str, Any]:
            seen.append(threading.current_thread().name)
            return super().reset()

        def step(self, action: Any) -> tuple[Any, float, bool, dict[str, Any]]:
            seen.append(threading.current_thread().name)
            return super().step(action)

        def close(self) -> None:
            seen.append(threading.current_thread().name)
            super().close()

    env = _ThreadRecordingEnv()
    backend = _backend(env, tmp_path / "artifacts")

    # Reset on the caller's thread, then step from two unrelated workers, the
    # way the controller hands one episode to the runtime.
    backend.reset(_task(), _context())
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="caller") as pool:
        for future in [pool.submit(backend.execute, _action()) for _ in range(2)]:
            future.result()
    backend.close()

    assert len(seen) >= 4, seen
    assert len(set(seen)) == 1, seen
    assert seen[0].startswith("harness"), seen


def test_init_state_loading_keeps_torch_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    from alphaapollo.common.execution.robotics.backends.libero.runtime import (
        _load_task_init_states,
    )

    suite = _Suite()
    monkeypatch.setitem(sys.modules, "torch", None)

    assert _load_task_init_states(suite, 0) == [[0.0, 0.0], [1.0, 2.0]]


def test_init_state_loading_reports_a_broken_torch_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from alphaapollo.common.execution.robotics.backends.libero.runtime import (
        _load_task_init_states,
    )

    def broken_torch_import(name: str):
        assert name == "torch"
        raise ModuleNotFoundError("missing torch runtime component", name="torch._C")

    monkeypatch.setattr(libero_backend.importlib, "import_module", broken_torch_import)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        _load_task_init_states(_Suite(), 0)

    assert exc_info.value.name == "torch._C"


def test_numpy_init_states_load_under_torch_defaults(tmp_path: Path) -> None:
    import numpy

    torch = pytest.importorskip("torch")
    from alphaapollo.common.execution.robotics.backends.libero.runtime import (
        _load_task_init_states,
    )

    states = numpy.zeros((50, 92), dtype=numpy.float64)
    path = tmp_path / "task.pruned_init"
    torch.save(states, path)

    class _TorchSuite:
        def get_task_init_states(self, task_index: int):
            # Exactly what LIBERO does, including the default weights_only.
            return torch.load(path)

    loaded = _load_task_init_states(_TorchSuite(), 0)

    assert loaded.shape == (50, 92)


@pytest.mark.parametrize(
    "swapped_assets", [(), ("bddl",), ("init_states",), ("bddl", "init_states")]
)
def test_liberopro_reset_binds_hashed_assets_to_registry_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, swapped_assets: tuple[str, ...]
) -> None:
    """Synthetic assets exercise the reset boundary without a simulator dependency."""
    monkeypatch.delenv("LIBEROPRO_ASSET_ROOT", raising=False)
    asset_root = tmp_path / "assets"
    suite_name = "libero_goal_object"
    assets = {}
    for index in (0, 9):
        task_assets = {}
        for kind, folder, extension, content in (
            ("bddl", "bddl_files", ".bddl", f'(define (:language "move task_{index}"))'),
            ("init_states", "init_files", ".pruned_init", f"synthetic states {index}"),
        ):
            relative = f"{folder}/{suite_name}/task_{index}{extension}"
            path = asset_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            task_assets[f"asset_{kind}_path"] = relative
            task_assets[f"asset_{kind}_sha256"] = libero_tasks._sha256_file(path)
        assets[index] = task_assets
    metadata = {
        "suite": suite_name,
        "task_order_index": 0,
        "task_index": 0,
        "task_name": "task_0",
        "problem_folder": suite_name,
        "bddl_file": "task_0.bddl",
        "init_states_file": "task_0.pruned_init",
        "source_revision": libero_tasks._OFFICIAL_LIBEROPRO_REVISION,
        "asset_manifest_id": "synthetic-snapshot",
        **assets[0],
    }
    for kind in swapped_assets:
        for suffix in ("path", "sha256"):
            field = f"asset_{kind}_{suffix}"
            metadata[field] = assets[9][field]
    task = RobotTask(
        task_id="liberopro-task-0",
        benchmark="liberopro",
        instruction="move task_9" if "bddl" in swapped_assets else "move task_0",
        environment_version="liberopro_native_v1",
        backend_metadata=metadata,
    )
    suite = _Suite()
    suite.task = SimpleNamespace(
        name="task_0",
        problem_folder=suite_name,
        bddl_file="task_0.bddl",
        init_states_file="task_0.pruned_init",
        language="filename language is not authoritative",
    )
    loaded = []

    def load_states(selected_suite, task_index, *, asset_path):
        assert not swapped_assets, "mismatched assets must be rejected before loading states"
        assert selected_suite is suite and task_index == 0
        assert asset_path == asset_root / assets[0]["asset_init_states_path"]
        loaded.append(asset_path)
        return [[0.0], [1.0]]

    monkeypatch.setattr(libero_backend, "_load_task_init_states", load_states)
    env = _Env()
    backend = _backend(
        env,
        tmp_path / "artifacts",
        suite=suite,
        asset_root=asset_root,
        backend_class=LiberoProBackend,
    )
    try:
        if swapped_assets:
            with pytest.raises(RobotProtocolError, match="does not match the declared task"):
                backend.reset(task, _context())
            assert not loaded
            assert env.reset_calls == 0
        else:
            result = backend.reset(task, _context())
            assert result.info["environment"]["task_index"] == 0
            assert len(loaded) == 1
            assert env.init_state == [1.0]
    finally:
        backend.close()


def test_reused_episode_counts_a_completed_step_before_evidence_failure(tmp_path):
    class Invalid(_Env):
        malformed = False

        def step(self, action):
            result = super().step(action)
            return result[:3] if self.malformed else result

    environment = Invalid(succeeds_after=None)
    backend = _backend(environment, tmp_path / "artifacts")
    try:
        backend.reset(_task(), _context())
        backend.execute(_action())
        backend.execute(_action())
        reset = backend.reset(_task(), _context(episode_id="second"))
        assert reset.info["seed_lifecycle"]["environment_reused"]
        assert environment.seeds == [7]
        environment.malformed = True
        with pytest.raises(ValueError, match="env.step must return"):
            backend.execute(_action())
        assert backend.steps_used == 1
        assert environment.steps == 1
        assert environment.closed
        with pytest.raises(RobotEvidenceError, match="unknown"):
            backend.observe()
    finally:
        backend.close()


@pytest.mark.parametrize("rule,expected", [("sign", 1.0), ("continuous", 0.25)])
def test_upstream_gripper_rule_is_explicit_in_actions_and_identity(tmp_path, rule, expected):
    environment = _Env(succeeds_after=None)
    backend = _backend(environment, tmp_path / "artifacts", gripper_rule=rule)
    try:
        reset = backend.reset(_task(), _context())
        assert backend.gripper_rule == rule
        assert backend.seed_scope == "task_environment"
        assert reset.info["environment"]["gripper_rule"] == rule
        action = _action([0.0] * 6 + [0.25])
        result = backend.execute(action)
        assert environment.actions[-1][-1] == expected
        assert result.info["executed_action"][-1] == expected
        assert result.info["requested_action"][-1] == 0.25
    finally:
        backend.close()


@pytest.mark.parametrize("field", ["package_distribution", "package_version"])
@pytest.mark.parametrize(
    ("value", "error"),
    [(None, None), ("wheel-identity", RobotProtocolError), (" ", RobotEvidenceError)],
)
def test_official_checkout_rejects_wheel_identity(field, value, error):
    task = _task(**{field: value})
    if error is None:
        libero_tasks.validate_libero_task(task)
    else:
        with pytest.raises(error, match=field):
            libero_tasks.validate_libero_task(task)
