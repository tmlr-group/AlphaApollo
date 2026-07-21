# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

"""Input normalization for the text-opt command-line entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from alphaapollo.learning.text_opt.main_text_opt import _load_split, _resolve_seed_text
from alphaapollo.session.workspace import default_solver_system_prompt


def test_load_split_accepts_canonical_aime_answer_field(tmp_path) -> None:
    path = tmp_path / "aime.jsonl"
    path.write_text(
        json.dumps({"id": "60", "problem": "Compute 1+1.", "answer": "2"}) + "\n",
        encoding="utf-8",
    )

    rows = _load_split(str(path))

    assert rows == [{"id": "60", "problem": "Compute 1+1.", "answer": "2", "gold": "2"}]


def test_load_split_does_not_mutate_inline_rows() -> None:
    source = [{"problem": "Compute 2+2.", "answer": "4"}]

    rows = _load_split(source)

    assert rows[0]["gold"] == "4"
    assert "gold" not in source[0]


def test_load_split_resolves_path_and_slice_relative_to_config(tmp_path) -> None:
    path = tmp_path / "aime.jsonl"
    path.write_text(
        "\n".join(json.dumps({"problem": f"p{index}", "answer": str(index)}) for index in range(3)) + "\n",
        encoding="utf-8",
    )

    rows = _load_split({"path": "aime.jsonl", "start": 1, "stop": 3}, base_dir=tmp_path)

    assert [row["problem"] for row in rows] == ["p1", "p2"]
    assert [row["gold"] for row in rows] == ["1", "2"]


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"start": 0, "stop": 1}, "path"),
        ({"path": "missing.jsonl", "extra": 1}, "unknown"),
    ],
)
def test_load_split_rejects_invalid_path_specs(spec, message, tmp_path) -> None:
    with pytest.raises(ValueError, match=message):
        _load_split(spec, base_dir=tmp_path)


def test_example_config_uses_bundled_disjoint_aime_splits() -> None:
    config_path = Path(__file__).parents[3] / "alphaapollo/learning/text_opt/configs/text_opt_aime.yaml"
    root = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = root["alphaapollo"]["learning"]["text_opt"]

    train = _load_split(cfg["data"]["train"], base_dir=config_path.parent)
    val = _load_split(cfg["data"]["val"], base_dir=config_path.parent)

    assert len(train) == 20
    assert len(val) == 10
    assert {row["id"] for row in train}.isdisjoint(row["id"] for row in val)
    assert cfg["budget"]["max_tokens"] == 32768
    assert cfg["endpoint"]["model_source"] == "Qwen/Qwen3.6-27B"


def test_alphaapollo_seed_preset_uses_production_solver_prompt() -> None:
    seed, source = _resolve_seed_text({"seed_preset": "alphaapollo_solver"})

    assert source == "alphaapollo_solver"
    assert seed == default_solver_system_prompt()
    assert "verifiable truth" in seed


@pytest.mark.parametrize(
    "row, missing",
    [
        ({"gold": "1"}, "problem"),
        ({"problem": "Compute 0+1."}, "gold"),
    ],
)
def test_load_split_rejects_rows_missing_required_fields(row, missing) -> None:
    with pytest.raises(ValueError, match=missing):
        _load_split([row])
