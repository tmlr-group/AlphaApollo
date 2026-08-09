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

"""Offline gates for the fleet health probe (scripts/fleet_health.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "fleet_health.py"
_SPEC = importlib.util.spec_from_file_location("fleet_health", _SCRIPT)
assert _SPEC and _SPEC.loader
fleet_health = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = fleet_health
_SPEC.loader.exec_module(fleet_health)


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(self._payload).encode()


def test_load_probes_includes_l2_and_every_replica(tmp_path):
    path = tmp_path / "fleet.json"
    path.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "name": "model-a",
                        "endpoint": "http://l2/v1",
                        "replicas": ["http://r1/v1", "http://r2/v1"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    probes = fleet_health.load_probes(path)

    assert [(probe.role, probe.endpoint) for probe in probes] == [
        ("l2", "http://l2/v1"),
        ("replica-1", "http://r1/v1"),
        ("replica-2", "http://r2/v1"),
    ]


def test_probe_requires_exact_expected_model(monkeypatch):
    """An endpoint that answers but serves the wrong model is a FAIL.

    Reachability is not the property under test: capability routing is only
    meaningful if the name in the registry matches what the server hosts.
    """
    monkeypatch.setattr(
        fleet_health.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response({"data": [{"id": "foreign-model"}]}),
    )
    probe = fleet_health.Probe("our-model", "l2", "http://localhost:1/v1")

    result = fleet_health.probe_endpoint(probe)

    assert result.ok is False
    assert "foreign-model" in result.detail


def test_probe_accepts_expected_model(monkeypatch):
    monkeypatch.setattr(
        fleet_health.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: _Response({"data": [{"id": "our-model"}]}),
    )
    probe = fleet_health.Probe("our-model", "replica-1", "http://localhost:1/v1")

    result = fleet_health.probe_endpoint(probe)

    assert result.ok is True
    assert result.detail == "model=our-model"


def test_probe_reports_connection_failure(monkeypatch):
    def fail(*_args, **_kwargs):
        raise OSError("offline")

    monkeypatch.setattr(fleet_health.urllib.request, "urlopen", fail)
    probe = fleet_health.Probe("our-model", "l2", "http://localhost:1/v1")

    result = fleet_health.probe_endpoint(probe)

    assert result.ok is False
    assert result.detail == "OSError: offline"


def test_the_shipped_a100_example_probes_every_configured_endpoint():
    """The example config and the probe loader must not drift apart."""
    root = Path(__file__).resolve().parents[3]
    probes = fleet_health.load_probes(root / "config/examples/generation_fleet_a100_2.json")

    # 2 models x (1 L2 + 2 replicas)
    assert len(probes) == 6
    assert {probe.role for probe in probes} == {"l2", "replica-1", "replica-2"}
    assert len({probe.endpoint for probe in probes}) == 6
