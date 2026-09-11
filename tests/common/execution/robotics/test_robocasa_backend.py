"""RoboCasa backend contract tests without importing MuJoCo or RoboCasa."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

import alphaapollo.common.execution.robotics.backends.robocasa as robocasa_backend
from alphaapollo.common.execution.robotics import (
    EpisodeResetContext,
    RobotAction,
    RobotBackend,
    RobotGeometryBackend,
    RobotTask,
)
from alphaapollo.common.execution.robotics.backends import (
    RoboCasaBackend,
    create_robocasa_environment,
    validate_robocasa_task,
)
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    RobotImageOrientation,
    to_public_robot_observation,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def _task(**metadata: Any) -> RobotTask:
    scene = {
        "task_name": "CoffeeSetup",
        "layout_id": 2,
        "style_id": 5,
        "obj_instance_split": "pretrain",
    }
    scene.update(metadata)
    return RobotTask(
        task_id="coffee-setup-000",
        benchmark="robocasa",
        instruction="set up the coffee machine on the counter",
        environment_version="robocasa365-1.0.1",
        backend_metadata=scene,
    )


def _observation(step: int) -> dict[str, Any]:
    return {
        "robot0_proprio-state": [float(step), 0.0],
        "robot0_agentview_left_image": [
            [[step, 0, 0], [step, 0, 0]],
            [[step, 0, 0], [step, 0, 0]],
        ],
        # Rows differ: the bottom-up depth row for pixel_y=0 is the LAST row,
        # so a missing calibration flip reads the other value.
        "robot0_agentview_left_depth": [[[1.5], [1.25]], [[0.5], [0.75]]],
    }


class _Environment:
    layout_id = 2
    style_id = 5
    horizon = 10
    action_dim = 2

    def __init__(self, *, succeeds_after: int | None = 2) -> None:
        self.succeeds_after = succeeds_after
        self.steps = 0
        self.closed = False

    def reset(self) -> dict[str, Any]:
        self.steps = 0
        return _observation(0)

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        assert tuple(action) == (0.1, -0.2)
        self.steps += 1
        return _observation(self.steps), 0.25, False, {"step": self.steps}

    def get_ep_meta(self) -> dict[str, Any]:
        return {"lang": "set up the coffee machine on the counter"}

    def _check_success(self) -> bool:
        return self.succeeds_after is not None and self.steps >= self.succeeds_after

    def close(self) -> None:
        self.closed = True


def _action(values: list[float] | None = None) -> RobotAction:
    return RobotAction(
        kind="continuous",
        arguments={"values": values if values is not None else [0.1, -0.2]},
        provenance={"provider": "fake-vla"},
    )


def _context(
    *,
    initial_state_index: int = 0,
    simulator_seed: int = 42,
) -> EpisodeResetContext:
    return EpisodeResetContext(
        episode_id="robocasa-episode-1",
        initial_state_index=initial_state_index,
        simulator_seed=simulator_seed,
    )


@pytest.mark.parametrize("fault", [None, "dirty", "revision", "declared", "archive"])
def test_runtime_provenance_checks_measured_sources(monkeypatch, tmp_path, fault) -> None:
    robocasa_revision, robosuite_revision = "a" * 40, "b" * 40
    task = replace(
        _task(source_revision="c" * 40 if fault == "declared" else robocasa_revision),
        environment_version=f"robocasa-{robocasa_revision}+robosuite-{robosuite_revision}",
    )
    modules = {
        name: SimpleNamespace(__file__=str(tmp_path / name / "__init__.py"))
        for name in ("robocasa", "robosuite")
    }
    monkeypatch.setattr(robocasa_backend.importlib, "import_module", modules.__getitem__)

    def git_result(args, **kwargs):
        if fault == "archive":
            raise subprocess.CalledProcessError(128, args)
        if "status" in args:
            output = " M code.py" if fault == "dirty" else ""
        else:
            output = robocasa_revision if Path(args[2]).name == "robocasa" else robosuite_revision
            if fault == "revision":
                output = "d" * 40
        return subprocess.CompletedProcess(args, 0, stdout=output)

    monkeypatch.setattr(robocasa_backend.subprocess, "run", git_result)
    if fault == "archive":
        assert robocasa_backend._runtime_provenance(task) is None
    elif fault:
        with pytest.raises(RobotProtocolError):
            robocasa_backend._runtime_provenance(task)
    else:
        assert robocasa_backend._runtime_provenance(task) == {
            "benchmark": "robocasa",
            "revision": robocasa_revision,
            "robosuite_revision": robosuite_revision,
        }


@pytest.mark.parametrize("tracked", [False, True], ids=["archive-in-venv", "tracked-source"])
def test_runtime_provenance_requires_git_to_track_the_imported_package(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tracked: bool
) -> None:
    """Use real Git discovery: an ignored venv inherits its parent project's HEAD."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    git("init")
    (tmp_path / ".gitignore").write_text(".venv/\n")
    modules = {}
    for name in ("robocasa", "robosuite"):
        package = tmp_path / ("src" if tracked else ".venv/lib/python/site-packages") / name
        package.mkdir(parents=True)
        source = package / "__init__.py"
        source.write_text("# Installed package fixture.\n")
        modules[name] = SimpleNamespace(__file__=str(source))
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "fixture")
    revision = git("rev-parse", "HEAD")
    monkeypatch.setattr(robocasa_backend.importlib, "import_module", modules.__getitem__)
    task = replace(
        _task(source_revision=revision),
        environment_version=f"robocasa-{revision}+robosuite-{revision}",
    )
    if tracked:
        assert robocasa_backend._runtime_provenance(task) == {
            "benchmark": "robocasa",
            "revision": revision,
            "robosuite_revision": revision,
        }
    else:
        # Neither a matching declaration nor a mismatched declaration makes
        # the enclosing project's commit evidence for the installed packages.
        assert robocasa_backend._runtime_provenance(task) is None
        task = replace(task, environment_version=f"robocasa-{'a' * 40}+robosuite-{'b' * 40}")
        assert robocasa_backend._runtime_provenance(task) is None


def test_robocasa_backend_rebuilds_exact_scene_and_uses_native_success(
    tmp_path: Path,
) -> None:
    environment = _Environment()
    tasks: list[RobotTask] = []

    def factory(task: RobotTask, simulator_seed: int) -> _Environment:
        tasks.append(task)
        return environment

    backend = RoboCasaBackend(
        environment_factory=factory,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: f"png:{image}".encode(),
        clock=lambda: "2026-08-16T00:00:00Z",
    )

    reset = backend.reset(_task(), _context())
    first = backend.execute(_action())
    second = backend.execute(_action())

    assert isinstance(backend, RobotBackend)
    assert tasks[0].backend_metadata["obj_instance_split"] == "pretrain"
    assert reset.info["scene"] == {
        "task_name": "CoffeeSetup",
        "layout_id": 2,
        "style_id": 5,
        "obj_instance_split": "pretrain",
    }
    # Robot state nests under state.proprio, matching the LIBERO backend.
    assert reset.observation.state["proprio"]["robot0_proprio-state"] == (0.0, 0.0)
    assert "robot0_agentview_left_depth" not in reset.observation.state["proprio"]
    assert reset.observation.artifact_refs[0].type == "image/png"
    assert first.done is False
    assert first.success is None
    assert second.terminated is True
    assert second.success is True
    assert second.termination_reason == "task_success"
    assert backend.steps_used == 2
    assert backend.success is True


@pytest.mark.parametrize(
    ("context_kwargs", "message"),
    [
        ({"initial_state_index": 1}, "only initial_state_index=0"),
    ],
)
def test_robocasa_rejects_reset_context_it_cannot_realize(
    context_kwargs: dict[str, Any],
    message: str,
    tmp_path: Path,
) -> None:
    created: list[_Environment] = []

    def factory(task: RobotTask, simulator_seed: int) -> _Environment:
        del task
        environment = _Environment()
        created.append(environment)
        return environment

    backend = RoboCasaBackend(
        environment_factory=factory,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )

    with pytest.raises(ValueError, match=message):
        backend.reset(_task(), _context(**context_kwargs))

    assert created == []


def test_observations_declare_orientation_and_environment_identity(
    tmp_path: Path,
) -> None:
    """The public projection reads orientation from backend_metadata
    (#388): an undeclared orientation is what corrupted planner frames, so
    every RoboCasa observation — reset, stepped, and degraded — carries the
    environment block explicitly.
    """

    environment = _Environment(succeeds_after=None)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    reset = backend.reset(_task(), _context())

    block = reset.observation.backend_metadata["environment"]
    # "raw": the pinned robosuite stores OpenGL buffers bottom-up; the public
    # projection owns the flip, exactly as for LIBERO.
    assert block["image_orientation"] == "raw"
    assert block["benchmark"] == "robocasa"
    assert block["obj_instance_split"] == "pretrain"

    transition = backend.execute(_action())
    assert transition.observation.backend_metadata["environment"] == block

    # The contract consumer: the public projection resolves the declared
    # orientation on every RGB view instead of guessing.
    public = to_public_robot_observation(reset.observation)
    assert public.rgb_views
    assert all(view.orientation == RobotImageOrientation.RAW for view in public.rgb_views)


def test_robocasa_back_project_uses_current_metric_depth_and_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environment = _Environment(succeeds_after=None)
    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.robocasa._camera_metadata",
        lambda *args, **kwargs: {
            "robot0_agentview_left_image": {
                "name": "robot0_agentview_left",
                "height": 2,
                "width": 2,
                "intrinsics": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "extrinsics": [
                    [1.0, 0.0, 0.0, -0.1],
                    [0.0, 1.0, 0.0, 0.2],
                    [0.0, 0.0, 1.0, 0.3],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        },
    )
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        enable_depth=True,
        image_encoder=lambda image: b"png",
        depth_converter=lambda env, depth: depth,
        clock=lambda: "2026-08-18T00:00:00Z",
    )

    backend.reset(_task(), _context())
    point = backend.back_project(
        camera="robot0_agentview_left_image",
        pixel_x=0,
        pixel_y=0,
    )

    assert isinstance(backend, RobotGeometryBackend)
    # pixel coordinates address the raw bottom-up buffer (depth row 0), while
    # the intrinsics pair with upright rows: the calibration row is mirrored
    # to height-1-pixel_y = 1. Without that mirror the ray direction is
    # (0, 0, 1) and the point lands at y=0.2 — the a2472cd2 defect shape.
    assert point.depth_m == 1.5
    assert point.world_xyz == pytest.approx((-0.1, 1.7, 1.8))


@pytest.mark.parametrize("enable_depth", [True, False])
@pytest.mark.parametrize("controller_attachment", [False, True], ids=["public", "evaluation"])
def test_segment_routes_visible_pixels_through_robocasa_depth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    enable_depth: bool,
    controller_attachment: bool,
) -> None:
    from alphaapollo.common.execution.robotics import BackendRobotEpisode
    from alphaapollo.common.execution.tools import ExecutionContext, ToolRequest
    from alphaapollo.common.execution.tools.robotics import PerceptionResult, PerceptionTools
    from alphaapollo.reasoning.robotics import EpisodeInteraction

    monkeypatch.setattr(
        robocasa_backend,
        "_camera_metadata",
        lambda env, raw: {
            "robot0_agentview_left_image": {
                "name": "robot0_agentview_left",
                "height": 2,
                "width": 2,
                "intrinsics": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "extrinsics": [
                    [1, 0, 0, -0.1 + env.steps],
                    [0, 1, 0, 0.2],
                    [0, 0, 1, 0.3],
                    [0, 0, 0, 1],
                ],
            }
        },
    )
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: _Environment(succeeds_after=None),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        enable_depth=enable_depth,
        image_encoder=lambda image: b"png",
        depth_converter=lambda env, depth: depth,
    )
    interaction = None
    settling_steps = 2 if controller_attachment else 0
    if controller_attachment:
        reset = backend.reset(_task(), _context())
        for _ in range(settling_steps):
            backend.execute(_action())
        interaction = EpisodeInteraction(
            backend=backend,
            task=_task(),
            reset_context=_context(),
            reset=reset,
            observation=backend.observe(),
            policy_horizon=5,
        )
    episode = BackendRobotEpisode(
        backend=interaction.attach_backend() if interaction else backend,
        task=_task(),
        reset_context=_context(),
    )
    episode.reset()
    provider = SimpleNamespace(
        inspect=lambda request: PerceptionResult(
            items=({"label": "cup", "centroid": [0, 0], "score": 0.9},),
            provider="constructed-segment",
        )
    )
    try:
        for policy_steps in (0, 1):
            response = PerceptionTools(provider=provider, episode=episode).execute(
                ToolRequest(call_id="segment", tool_id="segment", arguments={"query": "cup"}),
                ExecutionContext(session_id="robocasa-segment"),
            )
            item = json.loads(response.stdout)["items"][0]
            assert item["camera"] == "fixed_camera"
            assert item["grounding_valid"] is enable_depth
            if enable_depth:
                # SAM3's visible top-left maps to raw bottom-left depth once.
                # The camera pose changes after every raw simulator step.
                assert item["depth_m"] == 0.5
                assert item["world_xyz"] == pytest.approx(
                    [-0.1 + settling_steps + policy_steps, 0.2, 0.8]
                )
                assert item["grounding_episode_steps_used"] == policy_steps
                assert item["grounding_observation_timestamp"] == backend.observe().timestamp
            else:
                assert item["world_xyz"] is None and item["depth_m"] is None
                assert item["grounding_error"]
            assert episode.status().episode_steps_used == policy_steps
            assert backend.steps_used == settling_steps + policy_steps
            if interaction:
                assert len(interaction.actions) == policy_steps
            if policy_steps == 0:
                episode.execute(_action())
    finally:
        episode.close()
        backend.close()


@pytest.mark.parametrize(
    ("camera_available", "image_encoding_fails"),
    [(True, False), (True, True), (False, False)],
    ids=["moving-camera", "degraded-image", "missing-calibration"],
)
def test_robocasa_step_refreshes_camera_pose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    camera_available: bool,
    image_encoding_fails: bool,
) -> None:
    """Constructed moving-camera fixture; real MuJoCo rendering is not exercised."""

    environment = _Environment(succeeds_after=None)
    camera = "robot0_agentview_left_image"
    calibration_reads: list[tuple[int, threading.Thread]] = []

    def camera_metadata(env: _Environment, raw: object) -> dict[str, Any]:
        calibration_reads.append((env.steps, threading.current_thread()))
        if env.steps and not camera_available:
            return {}
        return {
            camera: {
                "name": "robot0_agentview_left",
                "height": 2,
                "width": 2,
                "intrinsics": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "extrinsics": [
                    [1.0, 0.0, 0.0, float(env.steps)],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        }

    def encode(image: object) -> bytes:
        if environment.steps and image_encoding_fails:
            raise OSError("image encoding failed")
        return b"png"

    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.robocasa._camera_metadata",
        camera_metadata,
    )
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        enable_depth=True,
        image_encoder=encode,
        depth_converter=lambda env, depth: depth,
    )
    try:
        initial = backend.reset(_task(), _context()).observation
        transition = backend.execute(_action())
        assert [step for step, _ in calibration_reads] == [0, 1]
        assert all(worker is backend._gl_thread for _, worker in calibration_reads)
        # Published observations remain snapshots even as the live camera moves.
        assert initial.backend_metadata["cameras"][camera]["extrinsics"][0][3] == 0.0
        if camera_available:
            metadata = transition.observation.backend_metadata["cameras"][camera]
            assert metadata["extrinsics"][0][3] == 1.0
            point = backend.back_project(camera=camera, pixel_x=0, pixel_y=0)
            assert point.world_xyz == pytest.approx((1.0, 1.5, 1.5))
            assert point.steps_used == 1
        else:
            assert "cameras" not in transition.observation.backend_metadata
            with pytest.raises(RuntimeError, match="no depth for camera"):
                backend.back_project(camera=camera, pixel_x=0, pixel_y=0)
        if image_encoding_fails:
            assert "observation_warning" in transition.observation.backend_metadata
    finally:
        backend.close()


def test_robocasa_depth_failure_keeps_images_and_the_transition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Depth is opt-in grounding, so its faults must not cost the observation."""

    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.robocasa._camera_metadata",
        lambda *args, **kwargs: {
            "robot0_agentview_left_image": {
                "name": "robot0_agentview_left",
                "height": 1,
                "width": 1,
                "intrinsics": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "extrinsics": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            }
        },
    )
    converted = 0

    def failing_converter(environment: Any, depth: Any) -> Any:
        nonlocal converted
        converted += 1
        if converted > 1:
            raise RuntimeError("depth conversion failed")
        return depth

    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: _Environment(succeeds_after=None),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        enable_depth=True,
        image_encoder=lambda image: b"png",
        depth_converter=failing_converter,
        clock=lambda: "2026-08-18T00:00:00Z",
    )
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    # The camera frames and the proprio state survive a depth-only fault.
    assert len(transition.observation.artifact_refs) == 1
    assert "observation_warning" not in transition.observation.backend_metadata
    assert transition.observation.backend_metadata["depth_warnings"] == (
        "robot0_agentview_left_image: RuntimeError: depth conversion failed",
    )
    assert transition.observation.state["proprio"]["robot0_proprio-state"] == (1.0, 0.0)
    # Grounding is reported as unavailable rather than answered from stale depth.
    with pytest.raises(RuntimeError, match="no depth for camera"):
        backend.back_project(
            camera="robot0_agentview_left_image",
            pixel_x=0,
            pixel_y=0,
        )


def test_robocasa_backend_does_not_own_policy_horizon(tmp_path: Path) -> None:
    environment = _Environment(succeeds_after=None)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(max_episode_steps=1), _context())

    transition = backend.execute(_action())

    assert transition.steps_used == 1
    assert transition.terminated is False
    assert transition.truncated is False
    assert transition.success is None
    assert transition.termination_reason is None


def test_robocasa_reports_native_environment_done(tmp_path: Path) -> None:
    class _DoneEnvironment(_Environment):
        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            observation, reward, _done, info = super().step(action)
            return observation, reward, True, info

    environment = _DoneEnvironment(succeeds_after=None)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(max_episode_steps=1), _context())

    transition = backend.execute(_action())

    assert transition.steps_used == 1
    assert transition.truncated is True
    assert transition.success is False
    assert transition.termination_reason == "environment_done"


def test_robocasa_close_from_the_gl_thread_degrades_gracefully(tmp_path: Path) -> None:
    """A marshalled teardown fault must not try to join the worker itself."""

    environment = _Environment(succeeds_after=None)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())

    backend._on_gl_thread(backend.close)

    assert backend._closed is True


def test_robocasa_factory_failure_releases_gl_worker_and_allows_retry(
    tmp_path: Path,
) -> None:
    environment = _Environment(succeeds_after=None)
    calls = 0

    def factory(task: RobotTask, simulator_seed: int) -> _Environment:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("environment construction failed")
        return environment

    backend = RoboCasaBackend(
        environment_factory=factory,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )

    with pytest.raises(RuntimeError, match="environment construction failed"):
        backend.reset(_task(), _context())

    assert backend._gl_executor is None
    assert backend._gl_thread is None

    reset = backend.reset(_task(), _context())
    assert reset.observation.state["proprio"]["robot0_proprio-state"] == (0.0, 0.0)
    backend.close()


def test_robocasa_degraded_step_observation_keeps_the_environment_block(
    tmp_path: Path,
) -> None:
    """An image-encoding failure must not drop orientation metadata from the
    degraded observation the episode continues on.
    """

    environment = _Environment(succeeds_after=None)
    calls = 0

    def flaky_encoder(image: object) -> bytes:
        nonlocal calls
        calls += 1
        if calls > 1:
            raise RuntimeError("encoder down")
        return b"png"

    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=flaky_encoder,
    )
    backend.reset(_task(), _context())
    transition = backend.execute(_action())

    block = transition.observation.backend_metadata["environment"]
    assert block["image_orientation"] == "raw"
    assert "observation_warning" in transition.observation.backend_metadata


def test_robocasa_validate_task_boundary_matches_the_backend_contract() -> None:
    validate_robocasa_task(_task())
    with pytest.raises(ValueError, match="missing"):
        validate_robocasa_task(
            RobotTask(
                task_id="bad",
                benchmark="robocasa",
                instruction="do it",
                environment_version="v",
                backend_metadata={"task_name": "CoffeeSetup"},
            )
        )


def test_robocasa_image_failure_still_publishes_post_step_state(tmp_path: Path) -> None:
    environment = _Environment(succeeds_after=1)
    calls = 0

    def encoder(image: Any) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("artifact disk full")
        return b"png"

    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=encoder,
    )
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is True
    assert transition.success is True
    assert backend.observe().state["proprio"]["robot0_proprio-state"] == (1.0, 0.0)
    assert transition.observation.backend_metadata["observation_warning"]


def test_robocasa_noncanonical_step_data_is_degraded_without_losing_success(
    tmp_path: Path,
) -> None:
    class _DivergedEnvironment(_Environment):
        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            observation, _reward, done, _info = super().step(action)
            observation["robot0_proprio-state"] = [float("nan"), 0.0]
            return observation, float("nan"), done, {"bad": object()}

    environment = _DivergedEnvironment(succeeds_after=1)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())

    transition = backend.execute(_action())

    assert transition.terminated is True and transition.success is True
    assert transition.observation is backend.observe()
    assert "robot0_proprio-state" not in transition.observation.state["proprio"]
    assert transition.observation.backend_metadata["dropped_state_fields"] == (
        "robot0_proprio-state",
    )
    assert "reward" not in transition.info
    assert "bad" not in transition.info
    assert len(transition.info["transition_warnings"]) == 2


def test_robocasa_post_step_contract_failure_invalidates_the_episode(tmp_path: Path) -> None:
    class _BrokenOracleEnvironment(_Environment):
        def _check_success(self) -> bool:
            # Answers at reset (where the backend refuses an already-solved
            # scene) and only breaks once the simulator has stepped.
            if self.steps == 0:
                return False
            raise RuntimeError("success oracle disconnected")

    environment = _BrokenOracleEnvironment()
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())

    with pytest.raises(RuntimeError, match="oracle disconnected"):
        backend.execute(_action())

    assert environment.closed is True
    assert backend.steps_used == 1
    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.observe()


def test_robocasa_reset_observation_includes_resolved_camera_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cameras = {
        "robot0_agentview_left_image": {
            "name": "robot0_agentview_left",
            "height": 1,
            "width": 1,
            "intrinsics": [[1.0]],
            "extrinsics": [[1.0]],
        }
    }
    monkeypatch.setattr(
        "alphaapollo.common.execution.robotics.backends.robocasa._camera_metadata",
        lambda environment, raw: cameras,
    )
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: _Environment(),
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )

    reset = backend.reset(_task(), _context())

    published = reset.observation.backend_metadata["cameras"]
    assert published["robot0_agentview_left_image"]["name"] == "robot0_agentview_left"
    assert published["robot0_agentview_left_image"]["intrinsics"] == ((1.0,),)


def test_robocasa_close_preserves_the_episode_outcome(tmp_path: Path) -> None:
    environment = _Environment(succeeds_after=1)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())
    backend.execute(_action())

    backend.close()

    assert environment.closed is True
    assert backend.terminated is True
    assert backend.success is True
    assert backend.termination_reason == "task_success"
    assert backend.steps_used == 1


@pytest.mark.parametrize("values", ([0.1], [0.1, -0.2, 0.3]))
def test_robocasa_backend_rejects_wrong_action_dimensions(
    tmp_path: Path, values: list[float]
) -> None:
    environment = _Environment()
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())

    with pytest.raises(ValueError, match="wrong dimension: expected 2"):
        backend.execute(_action(values))
    assert environment.steps == 0


def test_robocasa_backend_requires_a_native_action_dimension(tmp_path: Path) -> None:
    class _NoActionDim(_Environment):
        action_dim = None

    environment = _NoActionDim()
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )

    with pytest.raises(RuntimeError, match="no usable action_dim"):
        backend.reset(_task(), _context())
    assert environment.closed is True


def test_robocasa_backend_rejects_wrong_or_incomplete_prepared_scene() -> None:
    calls = 0

    def factory(task: RobotTask, simulator_seed: int) -> _Environment:
        nonlocal calls
        calls += 1
        return _Environment()

    backend = RoboCasaBackend(environment_factory=factory)
    with pytest.raises(ValueError, match="missing"):
        backend.reset(
            RobotTask(
                task_id="bad",
                benchmark="robocasa",
                instruction="do it",
                environment_version="robocasa-921c9a5",
                backend_metadata={"task_name": "CoffeeSetup"},
            ),
            _context(),
        )
    with pytest.raises(ValueError, match="benchmark"):
        backend.reset(
            RobotTask(
                task_id="bad",
                benchmark="libero",
                instruction="do it",
                environment_version="robocasa-921c9a5",
                backend_metadata={
                    "task_name": "CoffeeSetup",
                    "layout_id": 2,
                    "style_id": 5,
                    "obj_instance_split": "pretrain",
                },
            ),
            _context(),
        )
    assert calls == 0


def test_robocasa_failed_rereset_invalidates_the_previous_episode(tmp_path: Path) -> None:
    environment = _Environment()
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        environment_version="robocasa365-1.0.1",
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())

    with pytest.raises(ValueError, match="environment_version mismatch"):
        backend.reset(
            replace(_task(), environment_version="different-version"),
            _context(),
        )

    assert environment.closed is True
    assert backend.success is None
    assert backend.steps_used == 0
    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.observe()
    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.execute(_action())


def test_robocasa_backend_rejects_reset_scene_mismatch_and_closes_it() -> None:
    environment = _Environment()
    environment.layout_id = 3
    backend = RoboCasaBackend(environment_factory=lambda task, simulator_seed: environment)

    with pytest.raises(ValueError, match="layout_id"):
        backend.reset(_task(), _context())

    assert environment.closed is True


def test_robocasa_backend_requires_artifact_store_for_camera_observations() -> None:
    environment = _Environment()
    backend = RoboCasaBackend(environment_factory=lambda task, simulator_seed: environment)

    with pytest.raises(RuntimeError, match="artifact_store"):
        backend.reset(_task(), _context())

    assert environment.closed is True


def test_robocasa_action_contract_errors_are_typed_protocol_errors(
    tmp_path: Path,
) -> None:
    """The controller classifies RobotProtocolError as PROTOCOL_INVALID; a
    plain ValueError would misreport every malformed action as a system
    fault.
    """

    environment = _Environment(succeeds_after=None)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())

    for bad_action in (
        RobotAction(kind="opaque", arguments={"values": [0.1, -0.2]}, provenance={}),
        RobotAction(kind="continuous", arguments={"values": [0.1]}, provenance={}),
    ):
        with pytest.raises(RobotProtocolError):
            backend.execute(bad_action)


def test_robocasa_backend_touches_its_environment_from_one_thread(
    tmp_path: Path,
) -> None:
    """MuJoCo binds the offscreen GL context to its creation thread; every
    context-touching call must marshal onto that one worker.
    """

    idents: set[int] = set()
    worker_names: set[str] = set()

    class _RecordingEnvironment(_Environment):
        def _record(self) -> None:
            idents.add(threading.get_ident())
            worker_names.add(threading.current_thread().name)

        def reset(self) -> dict[str, Any]:
            self._record()
            return super().reset()

        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            self._record()
            return super().step(action)

        def get_ep_meta(self) -> dict[str, Any]:
            self._record()
            return super().get_ep_meta()

        def _check_success(self) -> bool:
            self._record()
            return super()._check_success()

        def close(self) -> None:
            self._record()
            super().close()

    environment = _RecordingEnvironment(succeeds_after=None)

    def factory(task: RobotTask, simulator_seed: int) -> _RecordingEnvironment:
        environment._record()
        return environment

    backend = RoboCasaBackend(
        environment_factory=factory,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    backend.reset(_task(), _context())
    backend.execute(_action())
    backend.close()

    assert len(idents) == 1
    assert idents != {threading.get_ident()}
    # Pin the worker itself, not just any single foreign thread.
    assert worker_names == {name for name in worker_names if name.startswith("robocasa-gl")}


def test_official_factory_pins_scene_and_object_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    environment = _Environment()
    robocasa = ModuleType("robocasa")
    utils = ModuleType("robocasa.utils")
    env_utils = ModuleType("robocasa.utils.env_utils")

    def create_env(**kwargs: Any) -> _Environment:
        calls.append(kwargs)
        return environment

    env_utils.create_env = create_env  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "robocasa", robocasa)
    monkeypatch.setitem(sys.modules, "robocasa.utils", utils)
    monkeypatch.setitem(sys.modules, "robocasa.utils.env_utils", env_utils)

    actual = create_robocasa_environment(_task(), 42)

    assert actual is environment
    # split is None on purpose: the upstream split branches discard a pinned
    # pair, so the leaderboard-matched object pool travels via
    # obj_instance_split instead (#418).
    assert calls == [
        {
            "env_name": "CoffeeSetup",
            "split": None,
            "layout_and_style_ids": [(2, 5)],
            "obj_instance_split": "pretrain",
            "seed": 42,
            "render_onscreen": False,
        }
    ]


def test_official_factory_enacts_requested_camera_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profile camera dimensions must reach create_env — an accepted
    resolution the backend silently ignores is the LIBERO-camera trap in
    reverse.
    """

    calls: list[dict[str, Any]] = []
    robocasa = ModuleType("robocasa")
    utils = ModuleType("robocasa.utils")
    env_utils = ModuleType("robocasa.utils.env_utils")
    env_utils.create_env = lambda **kwargs: calls.append(kwargs) or _Environment()
    monkeypatch.setitem(sys.modules, "robocasa", robocasa)
    monkeypatch.setitem(sys.modules, "robocasa.utils", utils)
    monkeypatch.setitem(sys.modules, "robocasa.utils.env_utils", env_utils)

    create_robocasa_environment(_task(), 42, camera_height=256, camera_width=256)

    assert calls[0]["camera_heights"] == 256
    assert calls[0]["camera_widths"] == 256


@pytest.mark.parametrize(
    "simulator_seed",
    [-1, True, 1.5, 2**32],
)
def test_official_factory_rejects_an_unusable_simulator_seed(
    simulator_seed: Any,
) -> None:
    # 2**32 is numpy's global-seed ceiling: rejecting it here keeps the
    # failure in this module's error contract instead of a bare ValueError
    # from np.random.seed deep inside a reset.
    with pytest.raises((ValueError, TypeError), match="simulator_seed"):
        create_robocasa_environment(_task(), simulator_seed)


def test_robocasa_backend_rejects_an_environment_version_mismatch() -> None:
    calls = 0

    def factory(task: RobotTask, simulator_seed: int) -> Any:
        nonlocal calls
        calls += 1
        return _Environment()

    backend = RoboCasaBackend(
        environment_factory=factory,
        environment_version="robocasa-921c9a5",
    )
    with pytest.raises(ValueError, match="environment_version mismatch"):
        backend.reset(
            RobotTask(
                task_id="t",
                benchmark="robocasa",
                instruction="set up the coffee machine on the counter",
                environment_version="robocasa-deadbeef",
                backend_metadata={
                    "task_name": "CoffeeSetup",
                    "layout_id": 2,
                    "style_id": 5,
                    "obj_instance_split": "pretrain",
                },
            ),
            _context(),
        )
    assert calls == 0


def test_robocasa_rejects_a_scene_already_successful_at_reset(tmp_path: Path) -> None:
    # The native oracle decides the episode, so a scene that already satisfies
    # it would score a success no policy earned. LIBERO refuses the same state.
    environment = _Environment(succeeds_after=0)
    backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: environment,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )

    with pytest.raises(RobotProtocolError, match="already successful at reset"):
        backend.reset(_task(), _context())

    assert environment.closed is True
    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.observe()


def test_robocasa_failure_paths_report_the_cause_not_the_close_error(
    tmp_path: Path,
) -> None:
    class _UncloseableEnvironment(_Environment):
        def close(self) -> None:
            super().close()
            raise RuntimeError("mujoco context teardown failed")

    mismatched = _UncloseableEnvironment()
    mismatched.layout_id = 3
    backend = RoboCasaBackend(environment_factory=lambda task, simulator_seed: mismatched)

    with pytest.raises(ValueError, match="layout_id"):
        backend.reset(_task(), _context())
    assert mismatched.closed is True

    class _ExplodingStep(_UncloseableEnvironment):
        def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
            raise RuntimeError("mujoco step exploded")

    stepping = _ExplodingStep()
    stepping_backend = RoboCasaBackend(
        environment_factory=lambda task, simulator_seed: stepping,
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        image_encoder=lambda image: b"png",
    )
    stepping_backend.reset(_task(), _context())

    with pytest.raises(RuntimeError, match="mujoco step exploded"):
        stepping_backend.execute(_action())
    assert stepping.closed is True


def test_official_factory_pins_the_global_numpy_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """robocasa's fixture geometry reads the global numpy stream, which
    create_env's seed does not cover: the factory must pin it to the
    scenario seed or the same pinned scene assembles differently across
    process history.
    """

    seeded: list[int] = []
    calls: list[dict[str, Any]] = []
    robocasa = ModuleType("robocasa")
    utils = ModuleType("robocasa.utils")
    env_utils = ModuleType("robocasa.utils.env_utils")
    env_utils.create_env = lambda **kwargs: calls.append(kwargs) or _Environment()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "robocasa", robocasa)
    monkeypatch.setitem(sys.modules, "robocasa.utils", utils)
    monkeypatch.setitem(sys.modules, "robocasa.utils.env_utils", env_utils)
    import numpy as np

    monkeypatch.setattr(np.random, "seed", lambda value: seeded.append(value))

    create_robocasa_environment(_task(), 4242)

    assert seeded == [4242]
    assert calls[0]["seed"] == 4242
