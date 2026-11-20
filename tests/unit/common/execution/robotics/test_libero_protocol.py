"""Opt-in contract checks against the pinned harness and real LIBERO simulator."""

from __future__ import annotations

import asyncio
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE") != "1",
    reason="requires an explicitly enabled real LIBERO simulator environment",
)


@pytest.mark.parametrize("render_mode", ["native", "single_sample"])
def test_native_reset_prefix_matches_serial_reset_after_prior_actions(render_mode):
    """Run separately in the LIBERO and Pro images before promoting episode mode.

    This check exercises native reset and settling, including prior action
    effects; it cannot certify a checkpoint or all task/layout combinations.
    """
    import copy

    import mujoco
    import numpy as np

    from alphaapollo.domains.robotics.runtime.backends.libero.adapter import load
    from alphaapollo.domains.robotics.runtime.backends.libero.observation import (
        single_sample_reset_observation,
    )

    benchmark_name = os.environ.get("ALPHAAPOLLO_LIBERO_PARITY_BENCHMARK", "libero")
    suite = "libero_spatial" if benchmark_name == "libero" else "libero_spatial_object"
    options = {"benchmark": benchmark_name, "suite": suite, "seed": 7}
    observations = []
    integration_states = []
    for execute_prior_actions in (True, False):
        benchmark = load(**options)
        try:
            task = benchmark.get_tasks()[0]
            for index in range(4):
                asyncio.run(benchmark.start_episode({**task, "episode_idx": index}))
                if render_mode == "single_sample":
                    single_sample_reset_observation(benchmark.native_env(), benchmark.result().obs)
                if index == 3 or execute_prior_actions:
                    for _ in range(10):
                        if benchmark.result().done:
                            break
                        benchmark.execute_action({"actions": [0.0] * 6 + [-1.0]})
                if index == 3:
                    observations.append(copy.deepcopy(benchmark.result().obs))
                    # Include velocities, controls and warm-start state, which
                    # matching camera/proprio observations alone cannot verify.
                    sim = benchmark.native_env().env.sim
                    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
                    state = np.empty(mujoco.mj_stateSize(sim.model._model, state_spec))
                    mujoco.mj_getState(sim.model._model, sim.data._data, state, state_spec)
                    assert np.isfinite(state).all(), "non-finite native integration state"
                    integration_states.append(state)
                elif execute_prior_actions:
                    for _ in range(3):
                        if benchmark.result().done:
                            break
                        benchmark.execute_action({"actions": [0.01] * 6 + [-1.0]})
        finally:
            benchmark.cleanup()
    np.testing.assert_array_equal(
        integration_states[0], integration_states[1], err_msg="native integration state"
    )
    for key in (
        "agentview_image",
        "robot0_eye_in_hand_image",
        "robot0_joint_pos",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    ):
        np.testing.assert_array_equal(observations[0][key], observations[1][key], err_msg=key)


def test_real_harness_task_stream_preserves_reset_step_and_cleanup():
    import torch

    from alphaapollo.domains.robotics.runtime.backends.libero.adapter import load

    original_load = torch.load
    benchmark = load(benchmark="libero", suite="libero_spatial", seed=7, max_steps=231)
    try:
        with pytest.raises(RuntimeError, match="no LIBERO episode result"):
            benchmark.result()
        tasks = benchmark.get_tasks()
        assert len(tasks) == 10
        assert benchmark.initial_states_available(0) == 50
        assert torch.load is original_load

        asyncio.run(benchmark.start_episode({**tasks[0], "episode_idx": 0}))
        environment = benchmark.native_env()
        assert environment.env.horizon == benchmark.horizon() == 231
        assert benchmark.current_task_id() == 0
        assert benchmark.steps() == 0
        assert benchmark.result().obs["agentview_image"].shape == (256, 256, 3)
        transition = benchmark.execute_action({"actions": [0.0] * 6 + [-1.0]})
        assert benchmark.result() is transition
        assert benchmark.steps() == 1
        assert transition.info["success"] == environment.check_success()

        with pytest.raises(ValueError, match="contiguous"):
            asyncio.run(benchmark.start_episode({**tasks[0], "episode_idx": 2}))
        assert benchmark.native_env() is environment
        assert benchmark.steps() == 1

        asyncio.run(benchmark.start_episode({**tasks[0], "episode_idx": 1}))
        assert benchmark.native_env() is environment
        assert benchmark.steps() == 0
        assert benchmark.result().reward == 0.0
        asyncio.run(benchmark.start_episode({**tasks[1], "episode_idx": 0}))
        assert benchmark.native_env() is not environment
        assert benchmark.current_task_id() == 1
        assert torch.load is original_load
        with pytest.raises(ValueError, match="contiguous"):
            asyncio.run(benchmark.start_episode({**tasks[0], "episode_idx": 0}))
    finally:
        benchmark.cleanup()
    assert benchmark.native_env() is None
    with pytest.raises(RuntimeError, match="unavailable"):
        benchmark.execute_action({"actions": [0.0] * 6 + [-1.0]})


def test_harness_field_change_fails_before_simulator_creation(monkeypatch):
    from alphacore.environments.robotics.protocol import RobotProtocolError

    from alphaapollo.domains.robotics.runtime.backends.libero import protocol

    def changed_constructor(self, **options):
        self._task_suite = None

    monkeypatch.setattr(protocol.LIBEROBenchmark, "__init__", changed_constructor)
    with pytest.raises(RobotProtocolError, match="lacks required fields.*_env"):
        protocol.Benchmark(benchmark="libero", suite="libero_spatial")


def test_harness_recorder_signature_change_fails_before_suite_initialization(monkeypatch):
    from alphacore.environments.robotics.protocol import RobotProtocolError
    from libero.libero import benchmark as native_benchmark

    from alphaapollo.domains.robotics.runtime.backends.libero import protocol

    async def changed_start(self, task):
        raise AssertionError("incompatible start_episode must not execute")

    def unexpected_suite_initialization():
        raise AssertionError("signature checks must run before suite initialization")

    monkeypatch.setattr(protocol.LIBEROBenchmark, "start_episode", changed_start)
    monkeypatch.setattr(native_benchmark, "get_benchmark_dict", unexpected_suite_initialization)
    with pytest.raises(RobotProtocolError, match="incompatible start_episode signature"):
        protocol.Benchmark(benchmark="libero", suite="libero_spatial")


def test_neutral_step_uses_public_episode_recorder_and_preserves_frames(monkeypatch):
    import numpy as np

    from alphaapollo.domains.robotics.runtime.backends.libero.adapter import load

    class Recorder:
        def __init__(self):
            self.frames = []
            self.steps = []

        def record_video(self, frame):
            self.frames.append(None if frame is None else frame.copy())

        def record_step(self, **values):
            self.steps.append(values)

    recorder = Recorder()
    benchmark = load(benchmark="libero", suite="libero_spatial", seed=7, max_steps=231)
    try:
        task = benchmark.get_tasks()[0]
        asyncio.run(benchmark.start_episode({**task, "episode_idx": 0}, recorder=recorder))
        initial = benchmark.result().obs
        np.testing.assert_array_equal(
            recorder.frames[0], np.ascontiguousarray(initial["agentview_image"][::-1, ::-1])
        )
        # A neutral step must not use the foreign private recorder/frame helper.
        # Upstream is still free to use its own internals on reset/nonzero steps.
        monkeypatch.setattr(benchmark, "_recorder", None)

        def unexpected_private_frame_call(raw):
            raise AssertionError("neutral step must not call the private frame helper")

        monkeypatch.setattr(benchmark, "_extract_frame", unexpected_private_frame_call)
        result = benchmark.execute_action({"actions": [0.0] * 7})
        assert len(recorder.frames) == 2
        np.testing.assert_array_equal(
            recorder.frames[-1],
            np.ascontiguousarray(result.obs["agentview_image"][::-1, ::-1]),
        )
        assert recorder.steps == [
            {
                "reward": float(result.reward),
                "done": bool(result.done),
                "success": bool(result.done),
            }
        ]
        assert benchmark.steps() == 1
    finally:
        benchmark.cleanup()


@pytest.mark.parametrize("gripper", [0.0, -1.0, 1.0])
def test_real_harness_gripper_matches_native_lifelong_settling(gripper):
    """Check actual physics, including the zero input upstream mapped to +1."""

    from pathlib import Path

    import numpy as np
    from libero.libero import benchmark as native_benchmark
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from alphaapollo.domains.robotics.runtime.backends.libero.adapter import load
    from alphaapollo.domains.robotics.runtime.backends.libero.runtime import load_initial_states

    seed = 10000
    action = [0.0] * 6 + [gripper]
    benchmark = load(benchmark="libero", suite="libero_spatial", seed=seed, max_steps=606)
    snapshots = []
    try:
        task = benchmark.get_tasks()[0]
        np.random.seed(seed)
        asyncio.run(benchmark.start_episode({**task, "episode_idx": 0}))
        for index in range(5):
            result = benchmark.execute_action({"actions": action})
            snapshots.append(
                (
                    result.obs["robot0_gripper_qpos"].copy(),
                    result.obs["robot0_eef_pos"].copy(),
                    result.reward,
                    result.info["success"],
                )
            )
            assert benchmark.result() is result
            assert benchmark.steps() == index + 1
        native_suite = native_benchmark.get_benchmark_dict()["libero_spatial"]()
        state = load_initial_states(native_suite, 0)[0]
    finally:
        benchmark.cleanup()
    task_obj = task["task_obj"]
    bddl = Path(get_libero_path("bddl_files")) / task_obj.problem_folder / task_obj.bddl_file
    np.random.seed(seed)
    native = OffScreenRenderEnv(
        bddl_file_name=str(bddl), camera_heights=256, camera_widths=256, horizon=606
    )
    try:
        native.seed(seed)
        native.reset()
        native.set_init_state(state)
        for expected_gripper, expected_eef, expected_reward, expected_success in snapshots:
            obs, reward, _, _ = native.step(action)
            np.testing.assert_array_equal(obs["robot0_gripper_qpos"], expected_gripper)
            np.testing.assert_array_equal(obs["robot0_eef_pos"], expected_eef)
            assert reward == expected_reward
            assert native.check_success() == expected_success
    finally:
        native.close()


@pytest.mark.parametrize("render_mode", ["native", "single_sample"])
def test_real_rgb_only_harness_supports_depth_grounding(tmp_path, render_mode):
    import math

    from alphacore.environments.robotics.schemas import EpisodeResetContext, RobotAction, RobotTask
    from alphadiana.data_preprocess.robotics._prepare_libero.catalog import libero_rows

    from alphaapollo.domains.robotics.runtime.backends.libero import LiberoBackend, runtime
    from alphaapollo.tool_execution.workspace import ArtifactStore

    metadata = dict(libero_rows("libero_spatial")[0][0])
    task = RobotTask(
        task_id=metadata.pop("source_record_id"),
        instruction=metadata.pop("language"),
        benchmark="libero",
        environment_version=runtime.environment_version("libero"),
        backend_metadata={
            **metadata,
            "source_revision": runtime.LIBERO_REVISION,
            "protocol": "openpi",
            "action_format": "libero_7d",
        },
    )
    backend = LiberoBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        enable_depth=True,
        render_mode=render_mode,
    )
    try:
        for episode in range(2):
            backend.reset(task, EpisodeResetContext(f"depth-{episode}", episode, 7))
            environment = backend.observe().backend_metadata["environment"]
            if render_mode == "single_sample":
                assert environment["rendering"]["offscreen_samples"] == 0
                assert environment["rendering"]["renderer"]
                assert environment["diagnostic_only"]
            else:
                assert "rendering" not in environment
            for step in range(2):
                if step:
                    backend.execute(
                        RobotAction(kind="continuous", arguments={"values": [0.0] * 6 + [-1.0]})
                    )
                for camera in ("fixed_camera", "wrist_camera"):
                    point = backend.back_project(camera=camera, pixel_x=128, pixel_y=128)
                    assert math.isfinite(point.depth_m) and point.depth_m > 0
                    assert all(math.isfinite(value) for value in point.world_xyz)
                    assert point.steps_used == backend.steps_used == step
                assert not backend.observe().backend_metadata.get("depth_warnings")
    finally:
        backend.close()


def test_single_sample_refresh_preserves_native_state_and_repeated_pixels():
    import mujoco
    import numpy as np

    from alphaapollo.domains.robotics.runtime.backends.libero.adapter import load
    from alphaapollo.domains.robotics.runtime.backends.libero.observation import (
        single_sample_reset_observation,
    )

    benchmark_name = os.environ.get("ALPHAAPOLLO_LIBERO_PARITY_BENCHMARK", "libero")
    suite = "libero_spatial" if benchmark_name == "libero" else "libero_spatial_object"
    benchmark = load(benchmark=benchmark_name, suite=suite, seed=7)
    try:
        task = benchmark.get_tasks()[0]
        for episode in range(2):
            asyncio.run(benchmark.start_episode({**task, "episode_idx": episode}))
            environment = benchmark.native_env()
            sim = environment.sim
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            before = np.empty(mujoco.mj_stateSize(sim.model._model, spec))
            after = np.empty_like(before)
            mujoco.mj_getState(sim.model._model, sim.data._data, before, spec)
            raw = benchmark.result().obs
            first, metadata = single_sample_reset_observation(environment, raw)
            for _ in range(16):
                refreshed, repeated_metadata = single_sample_reset_observation(environment, raw)
                assert repeated_metadata == metadata
                for name in raw:
                    if name.endswith("_image"):
                        np.testing.assert_array_equal(refreshed[name], first[name])
                    else:
                        np.testing.assert_array_equal(refreshed[name], raw[name])
            mujoco.mj_getState(sim.model._model, sim.data._data, after, spec)
            np.testing.assert_array_equal(after, before)
            assert benchmark.steps() == 0
    finally:
        benchmark.cleanup()
