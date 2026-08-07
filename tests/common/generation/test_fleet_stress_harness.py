# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline gates for the fleet soak harness (scripts/stress_generation_fleet.py).

The harness itself only runs against a live fleet. These tests pin the parts
that decide *what load is generated* -- if the wave layout or capability mix
silently changed, an l2-vs-inprocess comparison would be measuring two
different workloads and still look clean.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from alphaapollo.common.generation.fleet import load_registry
from alphaapollo.common.generation.routing import FleetBackend

_ROOT = Path(__file__).resolve().parents[3]
_SCRIPT = _ROOT / "scripts" / "stress_generation_fleet.py"
_SPEC = importlib.util.spec_from_file_location("stress_generation_fleet", _SCRIPT)
assert _SPEC and _SPEC.loader
stress = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = stress
_SPEC.loader.exec_module(stress)

FLEET = _ROOT / "config" / "examples" / "generation_fleet.json"


class _RecordingFleet:
    """A client factory that answers every call and remembers the concurrency."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self._lock = threading.Lock()

    def factory(self, endpoint: str):
        outer = self

        def create(**kwargs):
            with outer._lock:
                outer.calls.append(endpoint)
                outer.in_flight += 1
                outer.peak_in_flight = max(outer.peak_in_flight, outer.in_flight)
            try:
                message = SimpleNamespace(content="ANSWER: ok", reasoning_content=None)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=message, finish_reason="stop")],
                    usage=None,
                )
            finally:
                with outer._lock:
                    outer.in_flight -= 1

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )


def _backend(fleet: _RecordingFleet, *, balance: bool = True) -> FleetBackend:
    return FleetBackend(
        load_registry(FLEET),
        balance_replicas=balance,
        client_factory=fleet.factory,
    )


# ------------------------------------------------------------------ load shape


def test_every_task_lands_in_a_layer_and_layers_stay_within_bounds():
    specs = stress.build_task_specs(count=48, layers=4, agents=8)

    assert len(specs) == 48
    layers = Counter(spec.layer for spec in specs)
    assert sorted(layers) == [0, 1, 2, 3]
    assert sum(layers.values()) == 48


def test_no_task_count_spills_past_the_last_layer():
    """A ragged count must not invent an extra, thinner wave at the end.

    Swept rather than spot-checked: the bound comes from ``width = ceil(...)``
    arithmetic, which is easy to break in a way a single (count, layers) pair
    would not notice.
    """
    for count in range(1, 60):
        for layers in range(1, min(count, 9) + 1):
            specs = stress.build_task_specs(count=count, layers=layers, agents=8)
            assert len(specs) == count, (count, layers)
            assert len({spec.task_id for spec in specs}) == count, (count, layers)
            assert max(spec.layer for spec in specs) <= layers - 1, (count, layers)


def test_the_load_mix_is_deterministic_not_sampled():
    """Two builds of the same shape must be identical, or the l2-vs-inprocess
    comparison is measuring the dice rather than the routing policy."""
    first = stress.build_task_specs(count=64, layers=4, agents=16)
    second = stress.build_task_specs(count=64, layers=4, agents=16)

    assert first == second


def test_both_specialist_families_receive_traffic():
    specs = stress.build_task_specs(count=64, layers=4, agents=16)
    capabilities = {spec.capability for spec in specs}

    assert capabilities & set(stress._CODE_CAPABILITIES)
    assert capabilities & set(stress._REASONING_CAPABILITIES)


def test_reasoning_tasks_route_to_reasoning_agents():
    """Affinity keys must match the task family, otherwise session stickiness
    spreads one model's traffic over the wrong agent pool."""
    specs = stress.build_task_specs(count=64, layers=4, agents=16)

    for spec in specs:
        family = "reasoning-" if spec.capability in stress._REASONING_CAPABILITIES else "code-"
        assert spec.routing_key.startswith(family)


def test_agent_ids_are_unique_and_cover_both_families():
    names = stress.agent_ids(64)

    assert len(names) == len(set(names)) == 64
    assert any(name.startswith("code-") for name in names)
    assert any(name.startswith("reasoning-") for name in names)


# -------------------------------------------------------------------- the soak


def test_a_layered_soak_completes_every_task_with_no_residual_in_flight():
    fleet = _RecordingFleet()
    backend = _backend(fleet)
    specs = stress.build_task_specs(count=128, layers=8, agents=32)

    result = asyncio.run(
        stress.run_waves(backend, specs, model="qwen3_4b_inst", concurrency=16, max_tokens=8)
    )

    assert result["succeeded"] == 128
    assert result["failures"] == {}
    assert sum(result["agent_assignments"].values()) == 128
    assert len(fleet.calls) == 128
    # A leaked in-flight counter would silently corrupt every later balancing
    # decision, so this is the harness's central assertion.
    assert all(row["in_flight"] == 0 for row in backend.stats().values())


def test_layers_are_barriers_not_a_smooth_stream():
    """Two layers must never be in flight at once -- the bursts are the point.

    A fleet fed one smooth stream is the easy case; this harness exists to
    produce the bursty one, so losing the per-layer barrier would quietly turn
    every soak run into a gentler experiment that still looked clean.

    Measured by holding each call open long enough that overlapping layers
    would be observed if they occurred. Under a working barrier the overlap is
    impossible by construction, so this cannot flake in the passing direction.
    A peak-concurrency check does not work here: the fake answers instantly, so
    a broken barrier still shows a low peak.
    """

    class _LayerTracker(_RecordingFleet):
        def __init__(self) -> None:
            super().__init__()
            self.active: Counter[int] = Counter()
            self.max_distinct_active = 0

        def factory(self, endpoint: str):
            outer = self

            def create(**kwargs):
                layer = int(kwargs["messages"][0]["content"].split("layer-")[1][:2])
                with outer._lock:
                    outer.active[layer] += 1
                    outer.max_distinct_active = max(outer.max_distinct_active, len(outer.active))
                try:
                    time.sleep(0.02)
                    message = SimpleNamespace(content="ANSWER: ok", reasoning_content=None)
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=message, finish_reason="stop")],
                        usage=None,
                    )
                finally:
                    with outer._lock:
                        outer.active[layer] -= 1
                        if not outer.active[layer]:
                            del outer.active[layer]

            return SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            )

    fleet = _LayerTracker()
    specs = stress.build_task_specs(count=32, layers=4, agents=8)

    asyncio.run(
        stress.run_waves(
            _backend(fleet), specs, model="qwen3_4b_inst", concurrency=32, max_tokens=8
        )
    )

    assert fleet.max_distinct_active == 1


def test_a_failing_endpoint_is_reported_not_swallowed():
    class _Broken(_RecordingFleet):
        def factory(self, endpoint: str):
            def create(**_kwargs):
                raise RuntimeError("endpoint down")

            return SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            )

    backend = _backend(_Broken())
    specs = stress.build_task_specs(count=8, layers=2, agents=4)

    result = asyncio.run(
        stress.run_waves(backend, specs, model="qwen3_4b_inst", concurrency=4, max_tokens=8)
    )

    assert result["succeeded"] == 0
    assert len(result["failures"]) == 8
    assert all("endpoint down" in detail for detail in result["failures"].values())


def test_reset_stats_clears_warmup_traffic():
    fleet = _RecordingFleet()
    backend = _backend(fleet)
    specs = stress.build_task_specs(count=8, layers=1, agents=4)

    asyncio.run(
        stress.run_waves(backend, specs, model="qwen3_4b_inst", concurrency=4, max_tokens=8)
    )
    assert any(row["requests"] for row in backend.stats().values())

    backend.reset_stats()

    assert all(row["requests"] == 0 for row in backend.stats().values())
    assert all(row["p95_ms"] == 0.0 for row in backend.stats().values())
