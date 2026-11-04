"""Exercise the real pinned harness subclass with constructed physics on the server."""

import asyncio
import json
import os
import random
import sys
import threading
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
from alphaapollo.common.execution.robotics.backends.vlabench import VLABenchBackend
from alphaapollo.common.execution.robotics.backends.vlabench.contracts import (
    ACTION_FORMAT,
    ENVIRONMENT_VERSION,
    REVISION,
    TRACK,
)
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotTask,
    to_public_robot_observation,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def task():
    return RobotTask(
        "fruit:0",
        "vlabench",
        "select_fruit",
        ENVIRONMENT_VERSION,
        {
            "suite": TRACK,
            "protocol": "openpi",
            "action_format": ACTION_FORMAT,
            "source_revision": REVISION,
            "task_order_index": 0,
            "task_index": 0,
            "task_name": "select_fruit",
            "track_sha256": "a" * 64,
            "max_episode_steps": 3,
        },
    )


class Environment:
    def __init__(self):
        self.owner = threading.get_ident()
        self.physics = object()
        self.steps = 0
        self.closed = False
        self.succeed = False
        self.last = False
        self.bad_observation = False
        self.task = SimpleNamespace(
            should_terminate_episode=lambda _: self.succeed,
            get_instruction=lambda: "pick up the apple",
        )
        self.robot = SimpleNamespace(get_qpos_from_ee_pos=self.ik)

    def ik(self, **kwargs):
        self.target = kwargs
        return True, np.arange(7, dtype=float)

    def get_robot_frame_position(self):
        return [0.1, -0.4, 0.78]

    def get_observation(self, require_pcd):
        assert require_pcd is False
        assert self.owner == threading.get_ident()
        if self.bad_observation:
            raise RobotEvidenceError("camera failed after step")
        return {
            "rgb": np.stack([np.full((480, 480, 3), index, np.uint8) for index in range(4)]),
            "ee_state": np.array([0.1, -0.4, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        }

    def step(self, values):
        assert self.owner == threading.get_ident()
        self.values = values
        self.steps += 1
        return SimpleNamespace(last=lambda: self.last or self.succeed)

    def get_intention_score(self, *, threshold):
        assert threshold == 0.1
        return 0.25

    def get_task_progress(self):
        return 0.5

    def close(self):
        assert self.owner == threading.get_ident()
        self.closed = True


@pytest.fixture
def backend(tmp_path, monkeypatch):
    # The pinned Linux benchmark sets this default at import. This fixture uses
    # constructed physics: preserve its effective setting but restore the caller's
    # environment before unrelated native MuJoCo profiles run in this interpreter.
    monkeypatch.setenv("MUJOCO_GL", os.environ.get("MUJOCO_GL", "egl"))
    pytest.importorskip("vla_eval")
    from alphaapollo.common.execution.robotics.backends.vlabench.protocol import Benchmark

    envs, benchmarks = [], []

    def environment_factory(name, **kwargs):
        assert name == "select_fruit"
        assert kwargs["episode_config"] == {"task": {"case": 4}}
        assert kwargs["random_init"] is False and kwargs["time_limit"] == float("inf")
        value = Environment()
        envs.append(value)
        return value

    def factory():
        value = Benchmark(environment_factory=environment_factory)
        benchmarks.append(value)
        return value

    value = VLABenchBackend(
        artifact_store=ArtifactStore(tmp_path),
        factory=factory,
        episode_loader=lambda task, index: {
            "name": "select_fruit",
            "horizon": 3,
            "episode_config": {"task": {"case": 4}},
        },
    )
    yield value, envs, benchmarks
    value.close()


def reset(backend):
    return backend.reset(task(), EpisodeResetContext("test", 0, 7))


def action(gripper=0.1):
    return RobotAction("continuous", {"values": [0.3, 0.2, 0.1, 0.0, 0.0, 0.0, gripper]})


def test_absolute_action_camera_mapping_and_harness_query_consistency(backend):
    value, envs, benchmarks = backend
    initial = reset(value)
    public = to_public_robot_observation(initial.observation)
    assert len(public.rgb_views) == 3
    assert public.proprioception.end_effector_position_m == (0.1, -0.4, 1.0)
    assert initial.observation.state["instruction"] == "pick up the apple"
    assert initial.info["diagnostic_only"] and initial.info["injected_runtime"]
    transition = value.execute(action())
    # main uses the fixed training origin, not this environment's shifted frame.
    np.testing.assert_allclose(envs[0].target["pos"], [0.3, -0.2, 0.88])
    np.testing.assert_allclose(envs[0].target["quat"], [1, 0, 0, 0])
    np.testing.assert_allclose(envs[0].values[-2:], [0.04, 0.04])
    assert not transition.terminated and not transition.truncated
    assert not asyncio.run(benchmarks[0].is_done())
    assert asyncio.run(benchmarks[0].get_observation())["task_description"] == "pick up the apple"
    assert benchmarks[0].get_action_spec()["position"].format == "absolute_xyz"


def test_success_uses_native_last_and_collects_reference_metrics(backend):
    value, envs, benchmarks = backend
    reset(value)
    envs[0].last = True
    outcome = value.execute(action(0.099))
    assert outcome.terminated and outcome.success is True and not outcome.truncated
    assert outcome.termination_reason == "task_success"
    assert outcome.info["official_metrics"] == {"intention_score": 0.25, "progress_score": 0.5}
    np.testing.assert_allclose(envs[0].values[-2:], [0, 0])
    assert asyncio.run(benchmarks[0].get_result()) == {"success": True}
    with pytest.raises(RobotProtocolError, match="terminal"):
        value.execute(action())
    reset(value)
    assert envs[0].closed
    envs[1].succeed = True
    outcome = value.execute(action())
    assert outcome.terminated and outcome.success is True


def test_reference_auxiliary_metric_failure_invalidates_and_closes(backend):
    value, envs, _ = backend
    reset(value)
    envs[0].last = True

    def fail():
        raise RuntimeError("native progress failed")

    envs[0].get_task_progress = fail
    with pytest.raises(RuntimeError, match="native progress failed"):
        value.execute(action())
    assert envs[0].closed and value.status().episode_steps_used == 1
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()


@pytest.mark.parametrize("ending", ["success", "environment_last", "horizon"])
def test_terminal_observation_preserves_instruction_rng(backend, ending):
    value, envs, _ = backend
    reset(value)
    generator = random.Random(7)
    envs[0].task.get_instruction = lambda: generator.choice(["pick the apple", "lift the apple"])
    previous = value.execute(action()).observation
    if ending == "horizon":
        previous = value.execute(action()).observation
    else:
        setattr(envs[0], "succeed" if ending == "success" else "last", True)
    state_before_terminal = generator.getstate()

    terminal = value.execute(action())

    assert terminal.done
    assert terminal.observation.state["instruction"] == previous.state["instruction"]
    # The reference never reads another instruction after its last physics step.
    assert generator.getstate() == state_before_terminal


def test_horizon_and_failed_observation_invalidate_episode(backend):
    value, envs, _ = backend
    reset(value)
    for _ in range(3):
        outcome = value.execute(action())
    assert outcome.truncated and outcome.termination_reason == "native_horizon"
    reset(value)
    envs[1].bad_observation = True
    with pytest.raises(RobotEvidenceError, match="camera failed"):
        value.execute(action())
    assert envs[1].closed
    assert value.status().episode_steps_used == 1
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()
    reset(value)
    assert value.steps_used == 0


@pytest.mark.parametrize("values", [[True] * 7, [float("nan")] * 7, [0.0] * 6])
def test_bad_actions_never_advance_physics(backend, values):
    value, envs, _ = backend
    reset(value)
    if any(isinstance(item, float) and np.isnan(item) for item in values):
        with pytest.raises(ValueError):
            RobotAction("continuous", {"values": values})
    else:
        with pytest.raises(RobotProtocolError):
            value.execute(RobotAction("continuous", {"values": values}))
    assert envs[0].steps == 0


def test_close_cleans_up_even_if_recorder_finish_raises(backend):
    value, envs, _ = backend
    reset(value)

    def fail(**kwargs):
        raise OSError("recorder failed")

    value._recorder = SimpleNamespace(finish=fail)
    with pytest.raises(OSError, match="recorder failed"):
        value.close()
    assert envs[0].closed
    value.close()


@pytest.mark.parametrize("recorder_fails", [False, True])
def test_owner_callback_close_releases_environment_even_if_recording_fails(backend, recorder_fails):
    value, envs, _ = backend
    reset(value)

    def finish(**kwargs):
        if recorder_fails:
            raise OSError("recorder failed")

    value._recorder = SimpleNamespace(finish=finish)
    # The calling thread holds the same lock as reset/execute. A callback on
    # the simulator thread must neither acquire it nor wait on its own worker.
    with value._lock:
        future = value._executor.submit(value.close)
        if recorder_fails:
            with pytest.raises(OSError, match="recorder failed"):
                future.result(timeout=10)
        else:
            future.result(timeout=10)
    assert envs[0].closed
    assert value._benchmark is None
    value.close()


@pytest.mark.parametrize("fail_at_reset", [True, False])
def test_video_setup_failure_is_visible_and_policy_recording_failure_is_isolated(
    backend, tmp_path, fail_at_reset
):
    value, envs, _ = backend

    class Sink:
        closed = False
        frames = 0

        def append(self, frame):
            self.frames += 1
            if fail_at_reset or self.frames == 2:
                raise OSError("video encoder unavailable")

        def close(self):
            self.closed = True

    sink = Sink()
    value._recorder = EpisodeRecorder(tmp_path / "video", video_sink_factory=lambda path, fps: sink)
    if fail_at_reset:
        with pytest.raises(OSError, match="video encoder unavailable"):
            reset(value)
        assert envs[0].closed
        with pytest.raises(RobotEvidenceError, match="unknown"):
            value.observe()
    else:
        reset(value)
        assert value.execute(action()).steps_used == 1
        assert not envs[0].closed
    assert sink.closed and not value._recorder.active
    metadata = json.loads((tmp_path / "video/episode-000/episode.json").read_text())
    assert metadata["summary"]["aborted"] is True
    assert metadata["summary"]["reason"] == (
        "reset_failed" if fail_at_reset else "recording_failed"
    )


@pytest.mark.parametrize("fail_second_reset", [False, True])
def test_reference_double_reset_scopes_headless_patch_and_closes_on_failure(
    monkeypatch, fail_second_reset
):
    pytest.importorskip("vla_eval")
    from alphaapollo.common.execution.robotics.backends.vlabench.protocol import load_environment

    class Native:
        resets = 0
        closed = False

        def register_pcd_generator(self):
            raise AssertionError("headless RGB evaluation initialized Open3D")

        def reset(self):
            self.resets += 1
            self.register_pcd_generator()
            if fail_second_reset and self.resets == 2:
                raise RuntimeError("second reset failed")

        def close(self):
            self.closed = True

    original = Native.register_pcd_generator
    env = Native()

    def load(name, **kwargs):
        env.reset()
        return env

    for name in (
        "VLABench",
        "VLABench.robots",
        "VLABench.tasks",
        "VLABench.envs",
        "VLABench.envs.dm_env",
    ):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["VLABench.envs"].load_env = load
    sys.modules["VLABench.envs.dm_env"].LM4ManipDMEnv = Native
    if fail_second_reset:
        with pytest.raises(RuntimeError, match="second reset"):
            load_environment("task")
        assert env.closed
    else:
        assert load_environment("task") is env
    assert env.resets == 2
    assert Native.register_pcd_generator is original
