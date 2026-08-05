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

"""L1 fleet registry: strict parsing and deterministic capability selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from alphaapollo.common.generation.fleet import load_registry

FLEET = Path(__file__).resolve().parents[3] / "config" / "examples" / "generation_fleet.json"
REG = load_registry(FLEET)


# --------------------------------------------------------------- the spec
def test_capability_picks_big_model():
    assert REG.select(["reasoning"]).name == "qwen2_5_14b_inst"


def test_capability_picks_fast_model():
    assert REG.select(["code"]).name == "qwen3_4b_inst"


def test_empty_caps_falls_back_to_default():
    assert REG.select([]).name == REG.default_model == "qwen3_4b_inst"


def test_unknown_caps_falls_back_to_default():
    assert REG.select(["nonsense"]).name == "qwen3_4b_inst"


def test_bad_default_rejected(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"default_model": "ghost", "models": []}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_registry(p)


# -------------------------------------------------------- registry basics
def test_registry_shape_matches_the_fleet_file():
    assert [m.name for m in REG.models] == ["qwen3_4b_inst", "qwen2_5_14b_inst"]
    assert REG.session_affinity is True and REG.failover is True


def test_by_name_returns_the_model_and_raises_on_unknown():
    assert REG.by_name("qwen2_5_14b_inst").endpoint == "http://localhost:9001/v1"
    with pytest.raises(KeyError):
        REG.by_name("ghost")


def test_l2_endpoint_and_raw_replicas_are_distinct():
    """Routing calls `endpoint`; only opt-in balancing touches `replicas`."""
    big = REG.by_name("qwen2_5_14b_inst")
    assert big.endpoint == "http://localhost:9001/v1"
    assert big.replicas == ["http://localhost:8002/v1", "http://localhost:8003/v1"]
    assert big.endpoint not in big.replicas


def test_unknown_field_in_fleet_json_is_rejected(tmp_path):
    """extra='forbid' — a typo'd key must fail loudly, not be ignored."""
    p = tmp_path / "typo.json"
    p.write_text(
        json.dumps(
            {
                "default_model": "m",
                "models": [{"name": "m", "endpoint": "http://x/v1", "endpoints": ["typo"]}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_registry(p)


def test_selection_is_deterministic_across_calls():
    assert REG.select(["reasoning"]).name == REG.select(["reasoning"]).name


def test_weight_beats_name_order(tmp_path):
    """Higher weight wins even when the name would sort later."""
    p = tmp_path / "weighted.json"
    p.write_text(
        json.dumps(
            {
                "default_model": "a_model",
                "models": [
                    {
                        "name": "a_model",
                        "endpoint": "http://a/v1",
                        "capabilities": ["x"],
                        "weight": 1,
                    },
                    {
                        "name": "z_model",
                        "endpoint": "http://z/v1",
                        "capabilities": ["x"],
                        "weight": 5,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    assert load_registry(p).select(["x"]).name == "z_model"


def test_multi_capability_picks_by_name_not_by_match_count(tmp_path):
    """Matching is an intersection, so a model covering ONE requested capability
    ties with a model covering TWO; the name breaks the tie. Pinning it here
    means a future decision to prefer the better-covering model shows up as a
    failing test rather than a silent behaviour change.
    """
    p = tmp_path / "overlap.json"
    p.write_text(
        json.dumps(
            {
                "default_model": "aaa",
                "models": [
                    {
                        "name": "aaa",
                        "endpoint": "http://a/v1",
                        "capabilities": ["fast"],
                        "weight": 1,
                    },
                    {
                        "name": "zzz",
                        "endpoint": "http://z/v1",
                        "capabilities": ["fast", "code"],
                        "weight": 1,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    reg = load_registry(p)
    assert reg.select(["fast", "code"]).name == "aaa", (
        "one-match 'aaa' beats two-match 'zzz' on name"
    )
