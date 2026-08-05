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

"""L2 deterministic replica balancing, circuit breaking, and failover."""

from __future__ import annotations

import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from alphaapollo.common.generation.fleet import load_registry
from alphaapollo.common.generation.routing import FleetBackend
from alphaapollo.common.generation.types import (
    GenerationRequest,
    RequestContext,
    SamplingOptions,
)

FLEET = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "examples"
    / "generation_fleet.json"
)


def _response(text: str = "ANSWER: ok"):
    message = SimpleNamespace(content=text, reasoning_content=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason="stop")],
        usage=None,
    )


def _request(caps: list[str], priority: int = 0) -> GenerationRequest:
    return GenerationRequest(
        model="auto",
        messages=[{"role": "user", "content": "q"}],
        sampling=SamplingOptions(temperature=0.2, max_tokens=64),
        context=RequestContext(capabilities=tuple(caps), priority=priority),
    )


class ScriptedFleet:
    def __init__(self, behavior=None, *, delay_s: float = 0.0):
        self.behavior = behavior or {}
        self.delay_s = delay_s
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def factory(self, endpoint: str):
        outer = self

        def create(**kwargs):
            with outer._lock:
                outer.calls.append((endpoint, kwargs["model"]))
            if outer.delay_s:
                time.sleep(outer.delay_s)
            action = outer.behavior.get(endpoint)
            if isinstance(action, Exception):
                raise action
            return _response(action or "ANSWER: ok")

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )


def _backend(fleet: ScriptedFleet, *, balance: bool = True) -> FleetBackend:
    backend = FleetBackend(
        load_registry(FLEET),
        balance_replicas=balance,
        client_factory=fleet.factory,
    )
    backend._now = lambda: 100.0
    return backend


def test_high_priority_picks_least_loaded():
    fleet = ScriptedFleet()
    backend = _backend(fleet)
    backend._load = {
        "http://localhost:8002/v1": [5, 0.1, 0.0],
        "http://localhost:8003/v1": [0, 0.1, 0.0],
    }

    backend.generate(_request(["reasoning"], priority=1))

    assert fleet.calls[0][0] == "http://localhost:8003/v1"


def test_power_of_two_deterministic_with_seeded_rng():
    fleet = ScriptedFleet()
    backend = _backend(fleet)
    urls = ["http://localhost:8000/v1", "http://localhost:8001/v1"]
    expected = random.Random(0).sample(urls, 2)[0]
    backend._rng = random.Random(0)

    backend.generate(_request(["code"]))

    assert fleet.calls[0][0] == expected


def test_dead_replica_fails_over_and_opens_circuit():
    dead = "http://localhost:8002/v1"
    live = "http://localhost:8003/v1"
    fleet = ScriptedFleet({dead: ConnectionError("dead")})
    backend = _backend(fleet)

    response = backend.generate(_request(["reasoning"], priority=1))

    assert response.first.content == "ANSWER: ok"
    assert fleet.calls[:2] == [
        (dead, "qwen2_5_14b_inst"),
        (live, "qwen2_5_14b_inst"),
    ]
    assert backend._load[dead][2] > 100.0


def test_all_replicas_dead_fails_over_to_default_model():
    fleet = ScriptedFleet(
        {
            "http://localhost:8002/v1": ConnectionError("dead-2"),
            "http://localhost:8003/v1": ConnectionError("dead-3"),
        }
    )
    backend = _backend(fleet)

    response = backend.generate(_request(["reasoning"], priority=1))

    assert response.first.content == "ANSWER: ok"
    assert fleet.calls[-1] == ("http://localhost:8000/v1", "qwen3_4b_inst")
    assert len(fleet.calls) == 3


def test_inflight_returns_to_zero_after_concurrent_calls():
    fleet = ScriptedFleet(delay_s=0.005)
    backend = _backend(fleet)
    backend._rng = random.Random(7)

    def call_once(_):
        return backend.generate(_request(["reasoning"]))

    with ThreadPoolExecutor(max_workers=8) as executor:
        responses = list(executor.map(call_once, range(40)))

    assert len(responses) == 40
    assert all(r.first.content == "ANSWER: ok" for r in responses)
    for state in backend._load.values():
        assert state[0] == 0


def test_balance_off_keeps_l2_endpoint_behavior():
    fleet = ScriptedFleet()
    backend = _backend(fleet, balance=False)

    backend.generate(_request(["reasoning"]))

    assert fleet.calls[0][0] == "http://localhost:9001/v1"


def test_external_l2_path_is_the_default():
    fleet = ScriptedFleet()
    backend = FleetBackend(load_registry(FLEET), client_factory=fleet.factory)
    backend._now = lambda: 100.0

    backend.generate(_request(["reasoning"]))

    assert fleet.calls[0][0] == "http://localhost:9001/v1"


def test_concurrent_success_does_not_clear_newly_opened_circuit():
    fleet = ScriptedFleet()
    backend = _backend(fleet)
    url = "http://localhost:8002/v1"
    now = [100.0]
    backend._now = lambda: now[0]
    backend._load[url] = [2, 0.0, 0.0]

    backend._finish_call(url, started=99.0, failed=True)
    opened_until = backend._load[url][2]
    now[0] = 101.0
    backend._finish_call(url, started=99.5, failed=False)

    assert opened_until == 130.0
    assert backend._load[url][2] == opened_until
