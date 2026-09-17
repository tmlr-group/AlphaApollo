"""Constructed official-wrapper contract tests; no physics or GPU claim."""

from __future__ import annotations

import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends import robomme
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotTask,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def task(**changes):
    metadata = dict(
        task_name="PickXtimes",
        split="test",
        episode_idx=0,
        episode_seed=510000,
        difficulty="easy",
        source_revision=robomme.REVISION,
        suite="counting",
        task_index=0,
        task_order_index=0,
    )
    metadata.update(changes)
    return RobotTask(
        "pick-0", "robomme", "resolved on reset", f"robomme-{robomme.REVISION}", metadata
    )


def context(index=0, seed=510000, episode="episode-0"):
    return EpisodeResetContext(episode, index, seed)


def action():
    return RobotAction("continuous", {"values": [0.1, -0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.035]})


def frames(count=3):
    return {
        "front_rgb_list": [np.full((2, 3, 3), i, dtype=np.uint8) for i in range(count)],
        "wrist_rgb_list": [np.full((2, 3, 3), 10 + i, dtype=np.uint8) for i in range(count)],
        "joint_state_list": [np.arange(7, dtype=float) + i for i in range(count)],
        "gripper_state_list": [np.array([0.035, 0.027]) for _ in range(count)],
    }


class Scene:
    def __init__(self):
        self._elapsed_steps = np.array([8])
        self.steps_without_demonstration = 1
        self.threads = []
        self.actions = []
        self.closed = 0
        self.failure = None
        self.status = "ongoing"
        self.initial = frames()
        self.info = {
            "task_goal": ["pick the cube three times"],
            "status": "ongoing",
            "simple_subgoal": "private",
            "grounded_subgoal": "private",
        }

    def reset(self):
        self.threads.append(threading.get_ident())
        return self.initial, self.info

    def step(self, values):
        self.threads.append(threading.get_ident())
        self.actions.append(values.copy())
        self._elapsed_steps += 2
        self.steps_without_demonstration += 2
        if self.failure == "lost":
            raise RuntimeError("simulator failed after advancing")
        if self.failure == "error":
            return None, 0, True, False, {"status": "error", "error_message": "demo failure"}
        return (
            frames(1),
            0,
            np.array([self.status in {"success", "fail"}]),
            np.array([self.status == "timeout"]),
            {"status": self.status},
        )

    def close(self):
        self.threads.append(threading.get_ident())
        self.closed += 1


class Builder:
    def __init__(self, scene):
        self.scene = scene
        self.options = None
        self.record = (510000, "easy")
        self.indices = []

    def __call__(self, **options):
        self.options = options
        return self

    def resolve_episode(self, index):
        self.indices.append(("resolve", index))
        return self.record

    def make_env_for_episode(self, index):
        self.indices.append(("make", index))
        return self.scene


@pytest.fixture
def setup(tmp_path, monkeypatch):
    scene = Scene()
    builder = Builder(scene)
    store = ArtifactStore(tmp_path / "artifacts")
    backend = robomme.RoboMMEBackend(artifact_store=store, factory=benchmark(builder, monkeypatch))
    yield backend, scene, builder, store
    backend.close()


def test_reset_preserves_complete_public_history_and_raw_views(setup):
    backend, scene, builder, store = setup
    result = backend.reset(task(), context())
    observation = result.observation
    public = observation.state["public_history"]
    assert public["exec_start_idx"] == 2
    assert public["episode_id"] == "episode-0"
    assert len(public["frames"]) == 3
    assert len(observation.artifact_refs) == 2
    assert len(public.refs) == 6
    assert list(public["frames"][-1]["state"]) == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.035]
    assert list(observation.state["proprio"]["gripper_qpos"]) == [0.035]
    assert observation.state["instruction"] == "pick the cube three times"
    assert "subgoal" not in str(observation.state)
    assert builder.options == dict(
        env_id="PickXtimes",
        dataset="test",
        action_space="joint_angle",
        max_steps=1300,
        gui_render=False,
    )
    assert builder.indices == [("resolve", 0), ("make", 0)]
    assert backend.status().episode_steps_used == 0
    assert result.info["initialization"]["native_control_steps"] == 8
    assert result.info["environment"]["image_orientation"] == "raw"
    assert result.info["runtime_provenance"]["revision"] is None
    assert result.info["runtime_provenance"]["assets_verified"] is False
    import io

    from PIL import Image

    ref = public.ref(public["frames"][0]["front"])
    assert np.array_equal(
        np.asarray(Image.open(io.BytesIO(store.get(ref)))), scene.initial["front_rgb_list"][0]
    )


def test_actions_history_native_audit_and_single_thread_ownership(setup):
    backend, scene, builder, store = setup
    initial = backend.reset(task(), context())
    transition = backend.execute(action())
    assert transition.steps_used == 1
    assert transition.info["native_control_delta"] == 2
    assert transition.info["native_after"]["non_demo_steps"] == 3
    assert transition.success is None
    assert list(scene.actions[0]) == list(action().arguments["values"])
    history = transition.observation.state["public_history"]
    assert len(history["frames"]) == 4 and history["exec_start_idx"] == 2
    assert len(initial.observation.state["public_history"]["frames"]) == 3
    assert backend.observe() is transition.observation
    assert len(scene.actions) == 1
    backend.close()
    backend.close()
    assert scene.closed == 1
    assert len(set(scene.threads)) == 1
    assert scene.threads[0] != threading.get_ident()


@pytest.mark.parametrize(
    "status,success,truncated",
    [("success", True, False), ("fail", False, False), ("timeout", False, True)],
)
def test_terminal_status_comes_from_official_wrapper(setup, status, success, truncated):
    backend, scene, _, _ = setup
    backend.reset(task(), context())
    scene.status = status
    transition = backend.execute(action())
    assert transition.done and transition.success is success
    assert transition.truncated is truncated
    with pytest.raises(RobotProtocolError, match="termination"):
        backend.execute(action())


def test_external_1301st_action_timeout_precedes_native_success(setup):
    backend, scene, _, _ = setup
    backend.reset(task(), context())
    backend._state = RobotEpisodeStatus(False, False, None, None, 1300)
    scene.status = "success"
    transition = backend.execute(action())
    assert transition.steps_used == 1301
    assert transition.truncated and not transition.terminated and transition.success is False
    assert transition.termination_reason == "external_horizon"
    assert transition.info["official_status"] == "success"


@pytest.mark.parametrize("failure", ["lost", "error"])
def test_action_failure_quarantines_and_closes_episode(setup, failure):
    backend, scene, _, _ = setup
    backend.reset(task(), context())
    scene.failure = failure
    with pytest.raises(RuntimeError):
        backend.execute(action())
    assert len(scene.actions) == 1 and scene.closed == 1
    for call in (backend.observe, backend.status, lambda: backend.execute(action())):
        with pytest.raises(RobotEvidenceError, match="unknown"):
            call()


@pytest.mark.parametrize(
    "changes",
    [
        {"episode_idx": 50},
        {"source_revision": "wrong"},
        {"split": "train"},
        {"task_index": 1},
        {"task_order_index": 1},
    ],
)
def test_invalid_prepared_identity_is_rejected_before_builder(setup, changes):
    backend, _, builder, _ = setup
    with pytest.raises((ValueError, RobotProtocolError)):
        backend.reset(task(**changes), context())
    assert builder.options is None


@pytest.mark.parametrize("index,seed", [(1, 510000), (0, 7)])
def test_context_must_match_metadata(setup, index, seed):
    backend, _, builder, _ = setup
    with pytest.raises(RobotProtocolError, match="context"):
        backend.reset(task(), context(index, seed))
    assert builder.options is None


def test_builder_metadata_mismatch_rejected_before_environment(setup):
    backend, _, builder, _ = setup
    builder.record = (None, None)
    with pytest.raises(RobotProtocolError, match="metadata"):
        backend.reset(task(), context())
    assert builder.indices == [("resolve", 0)]


@pytest.mark.parametrize("corruption", ["alignment", "state", "goal", "error", "terminal"])
def test_bad_reset_closes_and_has_no_cached_observation(setup, corruption):
    backend, scene, _, _ = setup
    if corruption == "alignment":
        scene.initial["wrist_rgb_list"].pop()
    elif corruption == "state":
        scene.initial["joint_state_list"][0][0] = np.nan
    elif corruption == "goal":
        scene.info["task_goal"] = []
    elif corruption == "error":
        scene.info["status"] = "error"
    else:
        scene.info["status"] = "success"
    with pytest.raises((RobotProtocolError, RobotEvidenceError, RuntimeError)):
        backend.reset(task(), context())
    assert scene.closed == 1
    with pytest.raises(RobotEvidenceError):
        backend.observe()


def test_missing_native_counter_is_not_invented(setup):
    backend, scene, _, _ = setup
    del scene._elapsed_steps
    result = backend.reset(task(), context())
    assert result.info["initialization"]["native_control_steps"] is None


@pytest.mark.parametrize(
    "dirty,revision", [(" M src/robomme/file.py", robomme.REVISION), ("", "other")]
)
def test_loader_rejects_unverified_source_before_import(monkeypatch, dirty, revision):
    monkeypatch.setattr(
        robomme.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin="/checkout/src/robomme/__init__.py"),
    )
    outputs = iter(["/checkout\n", revision + "\n", dirty])
    monkeypatch.setattr(robomme.subprocess, "check_output", lambda *args, **kwargs: next(outputs))
    with pytest.raises(RobotEvidenceError, match="clean"):
        robomme._builder(env_id="PickXtimes")


def test_new_episode_drops_previous_history_and_closes_old_scene(setup):
    backend, first, builder, _ = setup
    backend.reset(task(), context())
    backend.execute(action())
    second = Scene()
    builder.scene = second
    result = backend.reset(task(), context(episode="second"))
    assert first.closed == 1
    assert len(result.observation.state["public_history"]["frames"]) == 3
    assert result.observation.state["public_history"]["episode_id"] == "second"


def test_worker_advertises_implementation_without_fake_source_verification(setup):
    from alphaapollo.common.execution.robotics.worker import Worker

    backend, scene, _, store = setup
    worker = Worker(backend, artifact_store=store)
    assert worker.probe() == {
        "version": 2,
        "geometry": False,
        "artifacts": True,
        "exclusive": True,
        "settling": "controller",
        "history": "delta",
        "backend": "harness",
        "benchmark": "robomme",
        "step_unit": "external_action",
        "source_revision": None,
    }
    assert not scene.threads and not scene.closed


def test_remote_transfers_entire_demonstration_history(setup, tmp_path):
    from alphaapollo.common.execution.robotics.backends.remote import RemoteBackend
    from alphaapollo.common.execution.robotics.worker import Worker

    backend, _, _, store = setup
    worker = Worker(backend, artifact_store=store)

    class Transport:
        def call(self, method, **kwargs):
            return worker.call(method, **kwargs)

        def close(self):
            pass

    target = ArtifactStore(tmp_path / "client")
    remote = RemoteBackend(Transport(), version=2, artifact_store=target)
    try:
        initial = remote.reset(task(), context())
        assert len(initial.observation.state["public_history"]["frames"]) == 3
        for ref in initial.observation.state["public_history"].refs:
            assert target.get(ref) == store.get(ref)
        transition = remote.execute(action())
        assert len(transition.observation.state["public_history"]["frames"]) == 4
        assert transition.steps_used == 1
    finally:
        remote.close()


def test_intermediate_success_does_not_finish_before_official_terminal_flag(setup):
    backend, scene, _, _ = setup
    backend.reset(task(), context())
    scene.step = lambda values: (frames(1), 0, False, False, {"status": "success"})
    result = backend.execute(action())
    assert not result.done and result.success is None
    assert backend.status().success is None


@pytest.mark.parametrize("corruption", ["offset", "episode", "previous", "digest", "old_frame"])
def test_remote_history_delta_rejects_stale_or_corrupted_prefix(setup, tmp_path, corruption):
    from alphaapollo.common.execution.robotics.backends.remote import RemoteBackend, RobotRpcError
    from alphaapollo.common.execution.robotics.worker import Worker

    backend, scene, _, store = setup
    worker = Worker(backend, artifact_store=store)

    class Transport:
        def call(self, method, **kwargs):
            response = worker.call(method, **kwargs)
            if method == "robot.execute":
                delta = response["history"]
                if corruption == "offset":
                    delta["offset"] -= 1
                elif corruption == "episode":
                    delta["episode_id"] = "other"
                elif corruption == "previous":
                    delta["previous"] = "0" * 64
                elif corruption == "digest":
                    delta["digest"] = "0" * 64
                else:
                    delta["frames"][0]["state"][0] += 1
            return response

        def close(self):
            pass

    remote = RemoteBackend(
        Transport(), version=2, artifact_store=ArtifactStore(tmp_path / "client")
    )
    try:
        first = remote.reset(task(), context())
        old = first.observation.state["public_history"]
        digest = old.digest
        with pytest.raises((RobotRpcError, ValueError)):
            remote.execute(action())
        assert old.count == 3 and old.digest == digest
        with pytest.raises(RuntimeError, match="unknown"):
            remote.observe()
        with pytest.raises(RuntimeError, match="unknown"):
            remote.execute(action())
        assert len(scene.actions) == 1
    finally:
        remote.close()


def test_remote_sends_only_new_frames_and_unknown_artifacts(setup, tmp_path):
    from alphaapollo.common.execution.robotics.backends.remote import RemoteBackend
    from alphaapollo.common.execution.robotics.worker import Worker

    backend, _, _, store = setup
    worker = Worker(backend, artifact_store=store)
    responses = []

    class Transport:
        def call(self, method, **kwargs):
            result = worker.call(method, **kwargs)
            if method in {"robot.reset", "robot.execute"}:
                responses.append(result)
            return result

        def close(self):
            pass

    remote = RemoteBackend(
        Transport(), version=2, artifact_store=ArtifactStore(tmp_path / "client")
    )
    try:
        remote.reset(task(), context())
        for _ in range(20):
            remote.execute(action())
        assert len(responses[0]["history"]["frames"]) == 3
        assert len(responses[0]["artifacts"]) == 6
        for response in responses[1:]:
            assert len(response["history"]["frames"]) == 1
            assert len(response["value"]["observation"]["artifact_refs"]) == 2
            assert not response["artifacts"]  # Fixture repeats existing pixels.
        assert remote.observe().state["public_history"].count == 23
    finally:
        remote.close()


def benchmark(builder, monkeypatch):
    """Real pinned benchmark methods; only the simulator builder is constructed."""
    RoboMMEBenchmark = pytest.importorskip("vla_eval.benchmarks.robomme.benchmark").RoboMMEBenchmark

    monkeypatch.setattr(RoboMMEBenchmark, "_render_env", {})
    package = types.ModuleType("robomme")
    package.__path__ = []
    wrappers = types.ModuleType("robomme.env_record_wrapper")
    wrappers.BenchmarkEnvBuilder = builder
    monkeypatch.setitem(sys.modules, "robomme", package)
    monkeypatch.setitem(sys.modules, "robomme.robomme_env", types.ModuleType("robomme.robomme_env"))
    monkeypatch.setitem(sys.modules, "robomme.env_record_wrapper", wrappers)
    builder.calls = []

    class Observed(robomme._Capture, RoboMMEBenchmark):
        def reset(self, task):
            builder.calls.append(("reset", dict(task)))
            return super().reset(task)

        def step(self, action):
            builder.calls.append(("step", action))
            return super().step(action)

        def cleanup(self):
            builder.calls.append(("cleanup", None))
            return super().cleanup()

    def create(**options):
        return Observed(
            resolver=builder.resolve_episode,
            tasks=[options["env_id"]],
            action_space=options["action_space"],
            dataset=options["dataset"],
            max_steps=options["max_steps"],
            send_subgoal=False,
        )

    return create


def test_real_upstream_methods_own_reset_step_and_cleanup(setup):
    backend, scene, builder, _ = setup
    reset = backend.reset(task(), context())
    backend.execute(action())
    backend.close()
    assert [name for name, _ in builder.calls] == ["reset", "step", "cleanup"]
    assert builder.calls[0][1] == {"name": "PickXtimes", "env_id": "PickXtimes", "episode_idx": 0}
    assert len(scene.actions) == 1 and scene.closed == 1
    assert reset.info["environment"]["adapter"] == "harness"
    assert reset.info["environment"]["backend"] == "harness"
    assert reset.info["environment"]["upstream_benchmark"] == "RoboMMEBenchmark"
    assert reset.observation.backend_metadata["backend"] == "harness"
    assert reset.info["environment"]["harness_revision"] is None


def test_single_runtime_uses_shared_harness_session(setup):
    from alphaapollo.common.execution.robotics.backends.harness import Session

    backend, scene, builder, _ = setup
    assert robomme.RoboMMEBackend.__bases__ == (Session,)
    backend.reset(task(), context())
    backend.execute(action())
    backend.close()
    assert [name for name, _ in builder.calls] == ["reset", "step", "cleanup"]
    assert scene.closed == 1


def test_old_native_factory_cannot_silently_bypass_harness(tmp_path):
    scene = Scene()
    backend = robomme.RoboMMEBackend(artifact_store=ArtifactStore(tmp_path), factory=Builder(scene))
    try:
        with pytest.raises(TypeError, match="captured upstream benchmark"):
            backend.reset(task(), context())
        assert not scene.threads
    finally:
        backend.close()


def test_upstream_cannot_swallow_cleanup_failure(setup):
    backend, scene, builder, _ = setup
    backend.reset(task(), context())

    def fail():
        scene.closed += 1
        raise RuntimeError("constructed cleanup failure")

    scene.close = fail
    with pytest.raises(RuntimeError, match="constructed cleanup failure"):
        backend.close()
    assert builder.calls[-1][0] == "cleanup" and scene.closed == 1


@pytest.mark.parametrize("flags", [(1, False), (False, 0), ([True, False], False)])
def test_capture_rejects_flags_before_upstream_bool_conversion(setup, flags):
    backend, scene, builder, _ = setup
    backend.reset(task(), context())
    scene.step = lambda values: (frames(1), 0, *flags, {"status": "ongoing"})
    with pytest.raises(RobotProtocolError, match="scalar booleans"):
        backend.execute(action())
    assert [name for name, _ in builder.calls] == ["reset", "step", "cleanup"]
    assert scene.closed == 1
    with pytest.raises(RobotEvidenceError, match="unknown"):
        backend.observe()


def test_loader_uses_actual_pinned_benchmark_and_defers_scene_creation(monkeypatch):
    scene = Scene()
    builder = Builder(scene)
    benchmark(builder, monkeypatch)
    monkeypatch.setattr(robomme, "_builder", builder)
    loaded = robomme.load(
        env_id="PickXtimes", dataset="test", action_space="joint_angle", max_steps=1300
    )
    assert loaded.__class__.__mro__[2].__module__ == "vla_eval.benchmarks.robomme.benchmark"
    assert loaded._env is None and not scene.threads
    assert loaded.resolve(0) == (510000, "easy")
    try:
        raw = loaded.reset({"name": "PickXtimes", "env_id": "PickXtimes", "episode_idx": 0})
        assert raw is scene.initial
        assert loaded._env.initial[1] is scene.info
        assert loaded.send_wrist_image and loaded.send_state and loaded.send_video_history
        assert loaded.send_subgoal is False
    finally:
        loaded.cleanup()
    assert scene.closed == 1
