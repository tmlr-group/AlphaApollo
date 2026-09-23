"""Real pinned upstream adapter with constructed Gym physics; no GPU claim."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends import robocasa
from alphaapollo.common.execution.robotics.backends.robocasa import adapter as implementation
from alphaapollo.common.execution.robotics.backends.robocasa import runtime
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotImageOrientation,
    RobotTask,
    to_public_robot_observation,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def task(**changes):
    metadata = {
        "protocol": robocasa.PROTOCOL,
        "action_format": robocasa.ACTION_FORMAT,
        "task_name": "CoffeeSetupMug",
        "suite": "atomic_seen",
        "split": "pretrain",
        "max_episode_steps": 4,
        "success_check_interval": 1,
        "source_revision": runtime.ROBOCASA_REVISION,
        "robosuite_revision": runtime.ROBOSUITE_REVISION,
    }
    metadata.update(changes)
    version = f"robocasa-{runtime.ROBOCASA_REVISION}+robosuite-{runtime.ROBOSUITE_REVISION}"
    return RobotTask("coffee", "robocasa", "instruction supplied by reset", version, metadata)


def context(seed=7, index=0):
    return EpisodeResetContext(f"episode-{seed}", index, seed)


def action(**changes):
    values = [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.75, 0.1, 0.2, 0.3, 0.4, 0.25]
    for index, value in changes.items():
        values[int(index)] = value
    return RobotAction("continuous", {"values": values})


class Wrapper:
    """Constructed official wrapper surface, retaining every supplied action."""

    def __init__(self):
        self.seeds = []
        self.actions = []
        self.steps = 0
        self.closed = False
        self.successes = {2}
        self.failure = False
        self.initial_success = False
        self.unwrapped = SimpleNamespace(env=SimpleNamespace(_check_success=self.oracle))

    def oracle(self):
        return self.initial_success

    def observation(self):
        return {
            "video.robot0_agentview_left": np.array([[[1, 2, 3]], [[4, 5, 6]]], dtype=np.uint8),
            "video.robot0_agentview_right": np.zeros((2, 1, 3), dtype=np.uint8),
            "video.robot0_eye_in_hand": np.zeros((2, 1, 3), dtype=np.uint8),
            "state.end_effector_position_relative": np.array([0.1, 0.2, 0.3]),
            "state.end_effector_rotation_relative": np.array([0.0, 0.0, 0.0, 1.0]),
            "state.gripper_qpos": np.array([0.01, -0.01]),
            "state.base_position": np.array([1.0, 2.0, 3.0]),
            "state.base_rotation": np.array([0.0, 0.0, 0.0, 1.0]),
            "annotation.human.task_description": "put the sampled mug in the coffee machine",
        }

    def reset(self, seed=None):
        self.seeds.append(seed)
        self.steps = 0
        return self.observation(), {"success": False}

    def step(self, named):
        self.actions.append({key: value.copy() for key, value in named.items()})
        self.steps += 1
        if self.failure:
            raise RuntimeError("constructed step failed after actuation")
        return self.observation(), 0.0, False, False, {"success": self.steps in self.successes}

    def close(self):
        self.closed = True


@pytest.fixture
def backend(tmp_path, monkeypatch):
    upstream = pytest.importorskip("vla_eval.benchmarks.robocasa365.benchmark")
    monkeypatch.setattr(
        upstream,
        "_task_registry",
        lambda: {
            "atomic_seen": ["CoffeeSetupMug", "KettleBoiling"],
            "composite_seen": [],
            "composite_unseen": [],
        },
    )
    monkeypatch.setattr(upstream, "_task_horizon", lambda name: 4)
    wrappers, adapters = [], []

    def make(benchmark, name):
        assert name in {"CoffeeSetupMug", "KettleBoiling"}
        wrapper = Wrapper()
        wrappers.append(wrapper)
        return wrapper

    from alphaapollo.common.execution.robotics.backends.robocasa.protocol import Benchmark

    monkeypatch.setattr(Benchmark, "_make_env", make)

    def factory(**options):
        adapter = Benchmark(**options)
        adapters.append(adapter)
        return adapter

    value = robocasa.RoboCasaBackend(artifact_store=ArtifactStore(tmp_path), factory=factory)
    yield value, wrappers, adapters
    value.close()


def test_upstream_reset_maps_images_state_instruction_and_episode_seed(backend):
    value, wrappers, adapters = backend
    reset = value.reset(task(), context())
    assert wrappers[0].seeds == [None]
    assert wrappers[0].steps == 0
    assert adapters[0]._task["episode_idx"] == 0
    assert reset.info["environment"]["runtime"] == "harness"
    assert reset.info["environment"]["backend"] == "harness"
    assert reset.info["environment"]["benchmark"] == "robocasa"
    assert reset.observation.backend_metadata["backend"] == "harness"
    assert reset.info["environment"]["harness_revision"] is None
    assert (
        reset.observation.state["instruction"]
        == wrappers[0].observation()["annotation.human.task_description"]
    )
    public = to_public_robot_observation(reset.observation)
    assert public.proprioception.end_effector_position_in_base_m == (0.1, 0.2, 0.3)
    assert public.proprioception.end_effector_position_m == pytest.approx((1.1, 2.2, 3.3))
    assert public.proprioception.joint_positions_rad is None
    assert all(frame.orientation is RobotImageOrientation.UPRIGHT for frame in public.rgb_views)
    value.execute(action())
    value.reset(task(), context(index=1))
    assert not wrappers[0].closed and len(adapters) == 1
    assert wrappers[0].seeds == [None, None]
    assert value.steps_used == 0 and value.success is None


def test_actual_upstream_decodes_all_twelve_actions_without_native_shortcut(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())
    transition = value.execute(action())
    named = wrappers[0].actions[0]
    assert set(named) == {
        "action.end_effector_position",
        "action.end_effector_rotation",
        "action.gripper_close",
        "action.base_motion",
        "action.control_mode",
    }
    assert named["action.end_effector_position"].tolist() == [0.1, 0.2, 0.3]
    assert named["action.gripper_close"].tolist() == [0.75]
    assert named["action.base_motion"].tolist() == [0.1, 0.2, 0.3, 0.4]
    assert named["action.control_mode"].tolist() == [0.25]
    assert transition.info["action_format"] == robocasa.ACTION_FORMAT
    assert (
        type(value._benchmark).__module__
        == "alphaapollo.common.execution.robotics.backends.robocasa.protocol"
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"protocol": "legacy"},
        {"action_format": "native"},
        {"layout_id": 2},
        {"style_id": 1},
        {"obj_instance_split": "target"},
        {"suite": "other"},
        {"split": "test"},
        {"max_episode_steps": 0},
        {"success_check_interval": True},
    ],
)
def test_unsupported_protocol_rejected_before_adapter_creation(backend, changes):
    value, _, adapters = backend
    with pytest.raises(ValueError):
        value.reset(task(**changes), context())
    assert adapters == []


def test_upstream_task_membership_and_horizon_are_checked(backend):
    value, wrappers, _ = backend
    with pytest.raises(ValueError, match="target50"):
        value.reset(task(task_name="Unknown"), context())
    with pytest.raises(ValueError, match="horizon"):
        value.reset(task(max_episode_steps=3), context())
    assert wrappers[0].closed
    with pytest.raises(RobotEvidenceError, match="unknown"):
        value.observe()
    value.reset(task(), context())
    assert value.steps_used == 0


def test_initial_state_index_and_version_rejected_before_creation(backend):
    value, _, adapters = backend
    with pytest.raises(ValueError, match="index"):
        value.reset(task(), context(index=1))
    value._version = "another-runtime"
    with pytest.raises(ValueError, match="environment_version"):
        value.reset(task(), context())
    assert adapters == []


@pytest.mark.parametrize("values", [[0.0] * 7, [float("nan")] * 12, [True] * 12])
def test_invalid_actions_do_not_reach_upstream(backend, values):
    value, wrappers, _ = backend
    value.reset(task(), context())
    with pytest.raises(ValueError):
        value.execute(RobotAction("continuous", {"values": values}))
    assert wrappers[0].steps == 0 and value.steps_used == 0


def test_unknown_step_closes_environment_and_new_reset_recovers(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())
    wrappers[0].failure = True
    with pytest.raises(RuntimeError, match="after actuation"):
        value.execute(action())
    assert wrappers[0].closed
    for operation in (value.observe, value.status, lambda: value.execute(action())):
        with pytest.raises(RobotEvidenceError, match="unknown"):
            operation()
    value.reset(task(), context(seed=31))
    assert wrappers[1].seeds == [None] and value.steps_used == 0


def test_production_reset_verifies_simulator_sources_before_loading_adapter(tmp_path, monkeypatch):
    loaded = []

    def reject(prepared):
        assert prepared == task()
        raise RobotEvidenceError("constructed source mismatch")

    monkeypatch.setattr(runtime, "verify", reject)
    monkeypatch.setattr(implementation, "load", lambda **options: loaded.append(options))
    value = robocasa.RoboCasaBackend(artifact_store=ArtifactStore(tmp_path))
    try:
        with pytest.raises(RobotEvidenceError, match="source mismatch"):
            value.reset(task(), context())
        assert loaded == []
    finally:
        value.close()


@pytest.mark.parametrize("field", ["source_revision", "robosuite_revision"])
@pytest.mark.parametrize("value", [None, "", "a" * 40])
def test_bad_source_identity_fails_before_adapter_creation(backend, field, value):
    backend_value, _, adapters = backend
    with pytest.raises(ValueError, match=field):
        backend_value.reset(task(**{field: value}), context())
    assert adapters == []


def test_bad_environment_identity_fails_before_adapter_creation(backend):
    value, _, adapters = backend
    prepared = replace(task(), environment_version="robocasa-unpinned")
    with pytest.raises(ValueError, match="environment_version"):
        value.reset(prepared, context())
    assert adapters == []


def test_new_protocol_passes_actual_production_source_preflight(tmp_path, monkeypatch):
    from tests.common.execution.robotics.test_robocasa_backend import (
        _stub_official_robocasa_runtime,
    )

    _stub_official_robocasa_runtime(monkeypatch, tmp_path)
    robocasa.validate(task())
    measured = runtime.verify(task())
    assert measured == {
        "benchmark": "robocasa",
        "revision": runtime.ROBOCASA_REVISION,
        "robosuite_revision": runtime.ROBOSUITE_REVISION,
    }


def test_first_success_ends_immediately(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())
    wrappers[0].successes = {1}
    transition = value.execute(action())
    assert transition.success and transition.terminated
    assert value.steps_used == 1 and transition.termination_reason == "task_success"
    with pytest.raises(RobotProtocolError, match="terminal"):
        value.execute(action())


def test_unsuccessful_episode_reaches_registry_horizon(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())
    wrappers[0].successes = set()
    results = [value.execute(action()) for _ in range(4)]
    assert [item.success for item in results] == [None, None, None, False]
    assert results[-1].truncated and results[-1].termination_reason == "native_horizon"


def test_finite_out_of_range_predictions_reach_official_decoder(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())
    value.execute(action(**{"6": -0.2, "11": 1.2}))
    assert wrappers[0].actions[0]["action.gripper_close"].tolist() == [-0.2]
    assert wrappers[0].actions[0]["action.control_mode"].tolist() == [1.2]


def test_legacy_fixed_scene_rows_require_regeneration(backend):
    value, _, adapters = backend
    legacy = replace(
        task(),
        backend_metadata={
            "task_name": "CoffeeSetupMug",
            "layout_id": 1,
            "style_id": 1,
            "obj_instance_split": "pretrain",
        },
    )
    with pytest.raises(ValueError, match="regenerate"):
        value.reset(legacy, context())
    assert not adapters


def test_skipped_rollout_invalidates_stream_and_requires_replay(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())
    with pytest.raises(ValueError, match="contiguous"):
        value.reset(task(), context(index=2))
    assert wrappers[0].closed
    with pytest.raises(ValueError, match="start at zero"):
        value.reset(task(), context(index=1))
    value.reset(task(), context())


def test_encoding_failure_retains_post_step_state(backend):
    value, wrappers, _ = backend
    value.reset(task(), context())

    def fail(image):
        raise RuntimeError("constructed encoding fault")

    value._image_encoder = fail
    transition = value.execute(action())
    assert value.steps_used == 1 and not wrappers[0].closed
    assert transition.observation.artifact_refs == ()
    assert "encoding fault" in transition.observation.backend_metadata["observation_warning"]
    assert value.observe() == transition.observation


@pytest.mark.parametrize(
    "options",
    [
        {"camera_height": 32},
        {"camera_height": 32, "camera_width": 64},
    ],
)
def test_square_camera_contract_fails_at_construction(tmp_path, options):
    with pytest.raises(ValueError):
        robocasa.RoboCasaBackend(artifact_store=ArtifactStore(tmp_path), **options)


def test_loader_uses_shared_openpi_benchmark(monkeypatch):
    from alphaapollo.common.execution.robotics.backends.robocasa import protocol

    captured = []
    monkeypatch.setattr(protocol, "Benchmark", lambda **kw: captured.append(kw) or "loaded")
    assert robocasa.load(split="pretrain") == "loaded"
    assert captured == [{"split": "pretrain"}]


def test_task_changes_keep_benchmark_and_global_rng_stream(backend, monkeypatch):
    value, wrappers, adapters = backend
    seeds = []
    monkeypatch.setattr(np.random, "seed", seeds.append)
    value.reset(task(), context())
    value.reset(task(task_name="KettleBoiling"), context())
    assert len(adapters) == 1 and len(wrappers) == 2
    assert seeds == [7]
    assert wrappers[0].closed
    assert wrappers[1].seeds == [None]
    assert value.observe().backend_metadata["environment"]["seed_lifecycle"] == {
        "simulator_seed_applied": True,
        "environment_reused": False,
        "seed_scope": "task_environment",
    }
    with pytest.raises(ValueError, match="already completed"):
        value.reset(task(), context())


def test_projection_tables_mirror_the_pinned_wrapper_schema():
    """observation._CAMERAS/_STATE are the second harness seam; drift fails here."""
    upstream = pytest.importorskip("vla_eval.benchmarks.robocasa365.benchmark")
    from alphaapollo.common.execution.robotics.backends.robocasa import observation

    assert tuple(source for source, _ in observation._CAMERAS) == upstream.VIDEO_KEYS
    assert tuple(source for source, _ in observation._STATE) == upstream.STATE_KEYS


def test_adapter_touches_the_benchmark_only_through_public_accessors():
    """A harness upgrade surfaces in protocol.py; scan the adapter-side modules."""
    import re
    from pathlib import Path

    for name in ("adapter", "control", "observation"):
        module = (
            Path(__file__).resolve().parents[4]
            / f"alphaapollo/common/execution/robotics/backends/robocasa/{name}.py"
        ).read_text(encoding="utf-8")
        assert re.search(r"self\._benchmark\s*\.\s*_", module) is None, name
        assert re.search(r"\bbenchmark\s*\.\s*_[a-z]", module) is None, name
