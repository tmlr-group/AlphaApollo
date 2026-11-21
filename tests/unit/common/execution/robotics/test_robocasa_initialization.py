"""Counter candidate ordering must not change eligibility or advance RNG."""

from __future__ import annotations

import sys
from types import ModuleType

import numpy as np
import pytest

from alphaapollo.domains.robotics.runtime.backends.robocasa.initialization import (
    stabilize_counter_regions,
)


@pytest.fixture
def counter(monkeypatch):
    class Counter:
        def __init__(self, regions):
            self.regions = regions
            self.calls = []
            self.error = None

        def get_reset_regions(self, env, ref=None, *args, **kwargs):
            self.calls.append((env, ref, args, kwargs))
            if self.error is not None:
                raise self.error
            return self.regions

    module = ModuleType("robocasa.models.fixtures.counter")
    module.Counter = Counter
    monkeypatch.setitem(sys.modules, module.__name__, module)
    stabilize_counter_regions.cache_clear()
    yield Counter
    stabilize_counter_regions.cache_clear()


def test_same_region_choices_across_reversed_native_order_without_rng_draws(counter, monkeypatch):
    left = {"size": [1.75, 1.16], "offset": [-1.02, 0, 0.46]}
    right = {"size": [1.37, 1.16], "offset": [1.21, 0, 0.46]}
    first = counter({"geom_0": left, "geom_1": right})
    second = counter({"geom_0": right, "geom_1": left})

    def unexpected_random_call(*args, **kwargs):
        pytest.fail("ordering must not construct, seed, or draw a random generator")

    with monkeypatch.context() as patch:
        for name in ("default_rng", "seed", "choice", "random"):
            patch.setattr(np.random, name, unexpected_random_call)
        stabilize_counter_regions()
        a = first.get_reset_regions("env", "sink", loc="left_right")
        b = second.get_reset_regions("env", "sink", loc="left_right")
    assert list(a.items()) == list(b.items()) == [("geom_0", left), ("geom_1", right)]
    assert a["geom_0"] is left and a["geom_1"] is right
    assert first.calls == second.calls == [("env", "sink", (), {"loc": "left_right"})]
    # Upstream still owns the random draw over this identical eligible population.
    for seed in range(8):
        indices = [np.random.default_rng(seed).integers(2) for _ in range(2)]
        assert list(a.values())[indices[0]] == list(b.values())[indices[1]]


def test_no_reference_keeps_existing_xml_order_and_installs_once(counter):
    regions = {"geom_0": {"size": [2, 1], "offset": [1, 0, 0]}}
    value = counter(regions)
    stabilize_counter_regions()
    installed = counter.get_reset_regions
    stabilize_counter_regions()
    assert counter.get_reset_regions is installed
    assert value.get_reset_regions("env") is regions


def test_empty_regions_and_placement_errors_remain_upstream_decisions(counter):
    value = counter({})
    stabilize_counter_regions()
    assert value.get_reset_regions("env", "sink") == {}
    value.error = RuntimeError("no valid placement; retry layout")
    with pytest.raises(RuntimeError, match="retry layout") as failure:
        value.get_reset_regions("env", "sink")
    assert failure.value is value.error
