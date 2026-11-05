"""Official Gym observation geometry and source verification (constructed fixtures)."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime.backends.robocasa import observation as observations
from alphaapollo.domains.robotics.runtime.backends.robocasa import runtime
from alphaapollo.domains.robotics.runtime.protocol import RobotProtocolError
from tests.unit.common.execution.robotics import test_robocasa_harness as harness_tests
from tests.unit.common.execution.robotics.test_robocasa_harness import (
    Wrapper,
    action,
    context,
    task,
)

backend = harness_tests.backend


def _stub_official_robocasa_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    robocasa_revision: str | None = None,
    dirty: str = "",
    uninitialized: str | None = None,
    foreign_module: str | None = None,
    broken_git: bool = False,
) -> None:
    """Fake the official submodule pair the way ``_stub_official_runtime``
    fakes LIBERO: pinned checkouts with stub git evidence and in-tree modules."""

    modules = {}
    for name in ("robocasa", "robosuite"):
        checkout = tmp_path / name
        checkout.mkdir(parents=True, exist_ok=True)
        if uninitialized != name:
            (checkout / ".git").mkdir()
        source = (
            tmp_path / "foreign-runtime" / f"{name}.py"
            if foreign_module == name
            else checkout / name / "__init__.py"
        )
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text("# stub package source\n")
        modules[name] = SimpleNamespace(__file__=str(source))

    def git_output(checkout: Path, *args: str) -> str:
        if args == ("rev-parse", "HEAD"):
            return robocasa_revision or (
                runtime.ROBOCASA_REVISION
                if checkout.name == "robocasa"
                else runtime.ROBOSUITE_REVISION
            )
        if args == ("status", "--porcelain", "--untracked-files=no"):
            # The tolerant half of the contract: only tracked modifications
            # are dirt; untracked downloaded assets never reach this call.
            return dirty
        raise AssertionError(args)

    monkeypatch.setenv("ALPHAAPOLLO_ROBOTICS_SOURCES", str(tmp_path))
    if not broken_git:
        # With broken_git the real _git_output runs against the fake .git
        # directory and its conversion to RuntimeError is under test.
        monkeypatch.setattr(runtime, "_git_output", git_output)
    monkeypatch.setattr(runtime.importlib, "import_module", modules.__getitem__)


@pytest.mark.parametrize("enable_depth", [True, False])
@pytest.mark.parametrize("controller_attachment", [False, True], ids=["public", "evaluation"])
def test_segment_routes_visible_pixels_through_robocasa_depth(
    backend, monkeypatch, enable_depth, controller_attachment
):
    from alphaapollo.domains.robotics.planning import EpisodeInteraction
    from alphaapollo.domains.robotics.runtime import BackendRobotEpisode
    from alphaapollo.domains.robotics.tools import PerceptionResult, PerceptionTools
    from alphaapollo.tool_execution.tools import ExecutionContext, ToolRequest

    value, wrappers, _ = backend
    value._enable_depth = enable_depth
    value._depth_converter = lambda env, depth: depth
    original = Wrapper.observation

    def observation(wrapper):
        raw = original(wrapper)
        raw["video.robot0_agentview_left_depth"] = np.array([[0.5], [1.5]])
        return raw

    monkeypatch.setattr(Wrapper, "observation", observation)
    monkeypatch.setattr(
        observations,
        "_camera_metadata",
        lambda env, raw: {
            "robot0_agentview_left_image": {
                "name": "robot0_agentview_left",
                "height": 2,
                "width": 1,
                "intrinsics": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "extrinsics": [
                    [1, 0, 0, -0.1 + wrappers[0].steps],
                    [0, 1, 0, 0.2],
                    [0, 0, 1, 0.3],
                    [0, 0, 0, 1],
                ],
            }
        },
    )
    interaction = None
    settling_steps = 2 if controller_attachment else 0
    if controller_attachment:
        reset = value.reset(task(), context())
        wrappers[0].successes = set()
        for _ in range(settling_steps):
            value.execute(action())
        interaction = EpisodeInteraction(
            backend=value,
            task=task(),
            reset_context=context(),
            reset=reset,
            observation=value.observe(),
            policy_horizon=2,
        )
    episode = BackendRobotEpisode(
        backend=interaction.attach_backend() if interaction else value,
        task=task(),
        reset_context=context(),
    )
    episode.reset()
    wrappers[0].successes = set()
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
                # Official Gym observations and metric depth are already upright.
                assert item["depth_m"] == 0.5
                assert item["world_xyz"] == pytest.approx(
                    [-0.1 + settling_steps + policy_steps, 0.2, 0.8]
                )
                assert item["grounding_episode_steps_used"] == policy_steps
                assert item["grounding_observation_timestamp"] == value.observe().timestamp
            else:
                assert item["world_xyz"] is None and item["depth_m"] is None
                assert item["grounding_error"]
            assert episode.status().episode_steps_used == policy_steps
            assert value.steps_used == settling_steps + policy_steps
            if interaction:
                assert len(interaction.actions) == policy_steps
            if policy_steps == 0:
                episode.execute(action())
    finally:
        episode.close()


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"dirty": " M source.py"}, "tracked modifications"),
        ({"robocasa_revision": "a" * 40}, "revision mismatch"),
        ({"foreign_module": "robocasa"}, "outside"),
        ({"uninitialized": "robocasa"}, "source is missing"),
    ],
)
def test_source_verification_rejects_foreign_or_modified_runtime(
    tmp_path, monkeypatch, kwargs, match
):
    _stub_official_robocasa_runtime(monkeypatch, tmp_path, **kwargs)
    with pytest.raises((RobotProtocolError, RuntimeError), match=match):
        runtime.verify(task())


def test_official_upright_depth_uses_same_image_row(backend, monkeypatch):
    value, wrappers, _ = backend
    value._enable_depth = True
    value._depth_converter = lambda env, depth: depth
    original = Wrapper.observation

    def observation(wrapper):
        raw = original(wrapper)
        raw["video.robot0_agentview_left_depth"] = np.array([[1.5], [0.5]])
        return raw

    monkeypatch.setattr(Wrapper, "observation", observation)
    monkeypatch.setattr(
        observations,
        "_camera_metadata",
        lambda env, raw: {
            "robot0_agentview_left_image": {
                "name": "robot0_agentview_left",
                "width": 1,
                "height": 2,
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
    reset = value.reset(task(), context())
    point = value.back_project(camera="robot0_agentview_left_image", pixel_x=0, pixel_y=0)
    assert point.depth_m == 1.5
    assert point.world_xyz == (0.0, 0.0, 1.5)
    assert reset.info["environment"]["image_orientation"] == "upright"
    assert reset.info["environment"]["geometry"] is True
    value.execute(action())
    point = value.back_project(camera="robot0_agentview_left_image", pixel_x=0, pixel_y=1)
    assert point.depth_m == 0.5
    assert point.world_xyz == (0.0, 0.5, 0.5)


def test_depth_conversion_failure_preserves_successful_transition(backend, monkeypatch):
    value, wrappers, _ = backend
    value._enable_depth = True
    original = Wrapper.observation

    def observation(wrapper):
        raw = original(wrapper)
        raw["video.robot0_agentview_left_depth"] = np.ones((2, 1))
        return raw

    monkeypatch.setattr(Wrapper, "observation", observation)
    monkeypatch.setattr(
        observations,
        "_camera_metadata",
        lambda env, raw: {
            "robot0_agentview_left_image": {"width": 1, "height": 2},
        },
    )

    def fail(env, depth):
        raise RuntimeError("constructed depth failure")

    value._depth_converter = fail
    value.reset(task(), context())
    wrappers[0].successes = {1}
    transition = value.execute(action())
    assert transition.success and transition.observation.artifact_refs
    assert "depth failure" in transition.observation.backend_metadata["depth_warnings"][0]
    with pytest.raises(RuntimeError, match="no depth"):
        value.back_project(camera="robot0_agentview_left_image", pixel_x=0, pixel_y=0)


def test_runtime_resolves_sources_again_for_each_verification(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    _stub_official_robocasa_runtime(monkeypatch, first)
    assert runtime.verify(task())["revision"] == runtime.ROBOCASA_REVISION
    _stub_official_robocasa_runtime(monkeypatch, second)
    assert runtime.verify(task())["revision"] == runtime.ROBOCASA_REVISION
    # An old successful root must not hide a missing source in the new root.
    (second / "robocasa/.git").rmdir()
    with pytest.raises(RuntimeError, match="official robocasa source is missing"):
        runtime.verify(task())


@pytest.mark.parametrize("base_angles", [[0, 0, 0], [0.2, -0.4, 1.2]])
def test_gym_float32_relative_pose_restores_measured_world_pose(base_angles):
    from scipy.spatial.transform import Rotation

    base = Rotation.from_euler("xyz", base_angles)
    relative = Rotation.from_euler("xyz", [-0.3, 0.1, 0.8])
    fields = {
        "robot0_base_pos": np.array([1, 2, 3], dtype=np.float32),
        "robot0_base_quat": base.as_quat().astype(np.float32),
        "robot0_base_to_eef_pos": np.array([0.2, -0.1, 0.4], dtype=np.float32),
        "robot0_base_to_eef_quat": relative.as_quat().astype(np.float32),
    }
    original = {key: value.copy() for key, value in fields.items()}
    observations.add_world_eef_pose(fields)
    np.testing.assert_allclose(
        fields["robot0_eef_pos"], base.apply([0.2, -0.1, 0.4]) + [1, 2, 3], atol=1e-7
    )
    actual = Rotation.from_quat(fields["robot0_eef_quat"])
    assert (actual * (base * relative).inv()).magnitude() < 1e-7
    for key, value in original.items():
        np.testing.assert_array_equal(fields[key], value)


def test_issue613_pin_is_explicit_and_still_verified(tmp_path, monkeypatch):
    from dataclasses import replace

    from alphaapollo.domains.robotics.runtime.backends.robocasa.adapter import validate

    _stub_official_robocasa_runtime(monkeypatch, tmp_path)
    revision = runtime.ISSUE613_ROBOCASA_REVISION
    selected = task()
    selected = replace(
        selected,
        environment_version=f"robocasa-{revision}+robosuite-{runtime.ROBOSUITE_REVISION}",
        backend_metadata={**selected.backend_metadata, "source_revision": revision},
    )
    validate(selected)
    with pytest.raises(RobotProtocolError, match="revision mismatch"):
        runtime.verify(selected)
    original_git = runtime._git_output
    monkeypatch.setattr(
        runtime,
        "_git_output",
        lambda path, *args: (
            revision
            if path.name == "robocasa" and args == ("rev-parse", "HEAD")
            else original_git(path, *args)
        ),
    )
    assert runtime.verify(selected)["revision"] == revision
    with pytest.raises(RobotProtocolError, match="revision mismatch"):
        runtime.verify(task())
