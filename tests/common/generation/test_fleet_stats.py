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

"""Observability counters and latency summaries."""

from __future__ import annotations

from collections import deque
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


def _response():
    message = SimpleNamespace(content="ANSWER: ok", reasoning_content=None)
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


def test_stats_request_sum_matches_number_of_calls():
    calls = []

    def factory(endpoint):
        def create(**kwargs):
            calls.append((endpoint, kwargs["model"]))
            return _response()

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )

    backend = FleetBackend(load_registry(FLEET), client_factory=factory)
    backend._now = lambda: 1.0
    for index in range(12):
        capability = "reasoning" if index % 2 else "code"
        backend.generate(_request([capability]))

    stats = backend.stats()
    assert sum(row["requests"] for row in stats.values()) == 12
    assert sum(row["errors"] for row in stats.values()) == 0
    assert all(row["in_flight"] == 0 for row in stats.values())
    assert len(calls) == 12


def test_stats_record_error_and_recovery_endpoint_failover():
    dead = "http://localhost:8002/v1"
    recovered = "http://localhost:8003/v1"

    def factory(endpoint):
        def create(**kwargs):
            if endpoint == dead:
                raise ConnectionError("dead")
            return _response()

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        )

    backend = FleetBackend(
        load_registry(FLEET),
        balance_replicas=True,
        client_factory=factory,
    )
    backend._now = lambda: 10.0
    backend.generate(_request(["reasoning"], priority=1))

    stats = backend.stats()
    assert stats[dead]["requests"] == 1
    assert stats[dead]["errors"] == 1
    assert stats[recovered]["requests"] == 1
    assert stats[recovered]["failovers"] == 1
    assert sum(row["requests"] for row in stats.values()) == 2


def test_stats_percentiles_use_recorded_latency_samples():
    backend = FleetBackend(
        load_registry(FLEET),
        client_factory=lambda endpoint: SimpleNamespace(),
    )
    url = "http://localhost:8000/v1"
    backend._metrics[url] = {
        "requests": 4,
        "errors": 0,
        "failovers": 0,
        "latencies_s": [0.001, 0.002, 0.003, 0.100],
    }

    row = backend.stats()[url]

    assert row["p50_ms"] == 2.0
    assert row["p95_ms"] == 100.0
    assert row["p99_ms"] == 100.0


def test_latency_samples_are_bounded_to_recent_window():
    backend = FleetBackend(
        load_registry(FLEET),
        client_factory=lambda endpoint: SimpleNamespace(),
    )
    url = "http://localhost:9000/v1"
    backend._now = lambda: 1.0

    for _ in range(1200):
        backend._begin_call(url, is_failover=False)
        backend._finish_call(url, started=1.0, failed=False)

    samples = backend._metrics[url]["latencies_s"]
    assert isinstance(samples, deque)
    assert samples.maxlen == 1000
    assert len(samples) == 1000
