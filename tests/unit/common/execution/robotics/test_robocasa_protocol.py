"""Official OpenPI rollout semantics with constructed Gym observations (no GPU)."""

from __future__ import annotations

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("vla_eval")
from alphaapollo.domains.robotics.runtime.backends.robocasa import protocol as module


class Gym:
    def __init__(self, **options):
        self.options = options
        self.resets = []
        self.steps = 0
        self.closed = False
        self.fail = False

    def reset(self, *args, **kwargs):
        self.resets.append((args, kwargs))
        self.steps = 0
        return {"sample": len(self.resets)}, {}

    def step(self, action):
        self.steps += 1
        if self.fail:
            raise RuntimeError("physics failed")
        return {}, 0, False, False, {"success": self.steps == 2}

    def close(self):
        self.closed = True


@pytest.fixture
def created(monkeypatch):
    values = []
    monkeypatch.setattr(module, "stabilize_counter_regions", lambda: None)

    def make(name, **options):
        env = Gym(name=name, **options)
        values.append(env)
        return env

    monkeypatch.setitem(sys.modules, "gymnasium", SimpleNamespace(make=make))
    for name in ("robocasa", "robocasa.wrappers", "robocasa.wrappers.gym_wrapper"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setattr(
        module.upstream,
        "_task_registry",
        lambda: {
            "atomic_seen": ["CoffeeSetupMug", "KettleBoiling"],
            "composite_seen": [],
            "composite_unseen": [],
        },
    )
    monkeypatch.setattr(module.upstream, "_task_horizon", lambda name: 8)
    return values


def start(benchmark, episode=0, name="CoffeeSetupMug"):
    asyncio.run(benchmark.start_episode({"name": name, "episode_idx": episode}))


def test_diagnostic_extension_reaches_native_termination(created, monkeypatch):
    value = module.Benchmark()
    asyncio.run(value.start_episode({"name": "CoffeeSetupMug", "extra_episode_steps": 1000}))
    assert value.horizon() == 1008
    # Keep success false, so this measures the extended horizon itself.
    created[0].step = lambda action: ({}, 0, False, False, {"success": False})
    monkeypatch.setattr(module.upstream, "decode_action", lambda action: {})
    for _ in range(1007):
        assert not value.step({}).done
    assert value.step({}).done
    value.cleanup()


def test_seeds_construction_once_and_resets_without_reseeding(created):
    value = module.Benchmark(seed=7, enable_depth=True)
    start(value)
    start(value, 1)
    assert len(created) == 1
    assert created[0].options["seed"] == 7
    assert created[0].options["camera_depths"] is True
    assert created[0].resets == [((), {}), ((), {})]
    assert value._last_result.obs["sample"] == 2
    start(value, name="KettleBoiling")
    assert created[0].closed
    assert created[1].options["seed"] == 7
    value.cleanup()
    assert created[1].closed


def test_transient_success_ends_before_horizon_and_records_terminal_step(created):
    value = module.Benchmark()
    start(value)
    records = []
    value._recorder = SimpleNamespace(
        record_video=lambda frame: None,
        record_step=lambda **row: records.append(row),
    )
    asyncio.run(value.apply_action({"actions": [0.0] * 12}))
    assert not asyncio.run(value.is_done())
    asyncio.run(value.apply_action({"actions": [0.0] * 12}))
    assert asyncio.run(value.is_done())
    assert asyncio.run(value.get_result()) == {"success": True}
    assert created[0].steps == 2
    assert records[-1] == {"reward": 1.0, "done": True, "success": True}
    with pytest.raises(RuntimeError, match="terminal"):
        value.step({"actions": [0.0] * 12})
    value.cleanup()


def test_failed_episode_stops_at_exact_registry_horizon(created):
    value = module.Benchmark()
    start(value)
    created[0].step = lambda action: ({}, 0, False, False, {"success": False})
    for _ in range(8):
        asyncio.run(value.apply_action({"actions": [0.0] * 12}))
    assert value._steps == 8
    assert asyncio.run(value.is_done())
    assert asyncio.run(value.get_result()) == {"success": False}
    value.cleanup()


def test_out_of_order_shards_fail_before_environment_creation(created):
    value = module.Benchmark()
    with pytest.raises(ValueError, match="contiguous"):
        start(value, 3)
    assert not created
    start(value)
    with pytest.raises(ValueError, match="contiguous"):
        start(value, 2)
    assert len(created[0].resets) == 1
    value.cleanup()


def test_uncertain_physics_failure_cannot_continue_the_random_stream(created):
    value = module.Benchmark()
    start(value)
    created[0].fail = True
    with pytest.raises(RuntimeError, match="physics"):
        value.step({"actions": [0.0] * 12})
    assert created[0].closed
    with pytest.raises(RuntimeError, match="restart"):
        start(value, 1)


@pytest.mark.parametrize(
    "options",
    [
        {"seed": True},
        {"seed": -1},
        {"seed": 2**32},
        {"enable_depth": "true"},
        {"camera_size": False},
    ],
)
def test_bad_protocol_options_fail_before_simulation(created, options):
    with pytest.raises(ValueError):
        module.Benchmark(**options)
    assert not created


def test_invalid_action_does_not_advance_physics(created):
    value = module.Benchmark()
    start(value)
    with pytest.raises(ValueError, match="finite"):
        value.step({"actions": [np.nan] * 12})
    assert created[0].steps == 0
    value.cleanup()


def test_cleanup_cannot_recreate_first_scene_as_a_later_episode(created):
    value = module.Benchmark()
    start(value)
    value.cleanup()
    with pytest.raises(RuntimeError, match="restart"):
        start(value, 1)
    assert len(created) == 1
