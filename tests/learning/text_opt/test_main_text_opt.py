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
import sys
import types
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
    assert cfg["batch_size"] == 3
    assert cfg["budget"]["max_tokens"] == 32768
    assert cfg["endpoint"]["request_timeout_s"] == 7200
    assert cfg["endpoint"]["presence_penalty"] == 0.0
    assert cfg["endpoint"]["model_source"] == "Qwen/Qwen3.6-27B"
    assert cfg["endpoint"]["enable_thinking"] is False
    assert cfg["reflection_endpoint"]["enable_thinking"] is True
    assert cfg["reflection_endpoint"]["presence_penalty"] == 0.0


def test_text_opt_extra_uses_the_tested_official_backends() -> None:
    tomllib = pytest.importorskip("tomllib")
    pyproject = Path(__file__).parents[3] / "pyproject.toml"
    metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = metadata["project"]["optional-dependencies"]

    assert "gepa==0.1.3" in extras["text-opt-gepa"]
    assert "gepa==0.1.3" in extras["text-opt"]
    skillopt_requirement = (
        "skillopt @ git+https://github.com/microsoft/SkillOpt.git"
        "@e4ea6a6771e797ef820cdd8bfea64c57e0481065"
    )
    assert skillopt_requirement in extras["text-opt-skillopt"]
    assert skillopt_requirement in extras["text-opt"]


def test_main_entry_forwards_configured_request_timeout(monkeypatch) -> None:
    pytest.importorskip("textgrad")

    import alphaapollo.learning.text_opt.optimizers.textgrad as textgrad_module
    import alphaapollo.reasoning.session_llm as session_llm_module
    from alphaapollo.learning.text_opt.main_text_opt import main_entry

    constructed: list[dict] = []

    class FakeOpenAISessionLLM:
        def __init__(self, **kwargs) -> None:
            constructed.append(kwargs)

    def fake_optimize_text(**kwargs):  # noqa: ARG001
        return "optimized", {
            "val_history": [0.0],
            "best_val": 0.0,
            "batch_size": 3,
            "stop_reason": "steps_exhausted",
            "calls": {"task": 0, "reflection": 0, "verify": 0},
        }

    monkeypatch.setattr(session_llm_module, "OpenAISessionLLM", FakeOpenAISessionLLM)
    monkeypatch.setattr(textgrad_module, "optimize_text", fake_optimize_text)
    config_path = Path(__file__).parents[3] / "alphaapollo/learning/text_opt/configs/text_opt_aime.yaml"

    result = main_entry(str(config_path))

    assert len(constructed) == 2
    assert [client["request_timeout_s"] for client in constructed] == [7200, 7200]
    assert [client["presence_penalty"] for client in constructed] == [0.0, 0.0]
    assert [client["enable_thinking"] for client in constructed] == [False, True]
    assert result["request_timeout_s"] == 7200
    assert result["presence_penalty"] == 0.0
    assert result["reflection_model"] == "Qwen3.6-27B-local"
    assert result["reflection_enable_thinking"] is True
    assert result["reflection_presence_penalty"] == 0.0


@pytest.mark.parametrize("optimizer_name", ["textgrad", "gepa", "skillopt"])
def test_main_entry_dispatches_all_official_backends(
    monkeypatch,
    tmp_path,
    optimizer_name,
) -> None:
    import alphaapollo.reasoning.session_llm as session_llm_module
    from alphaapollo.learning.text_opt.main_text_opt import main_entry

    received: dict = {}

    class FakeOpenAISessionLLM:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    def fake_optimize_text(**kwargs):
        received.update(kwargs)
        return f"{optimizer_name}-optimized", {
            "backend": optimizer_name,
            "val_history": [0.0],
            "best_val": 0.0,
            "batch_size": kwargs["batch_size"],
            "stop_reason": "steps_exhausted",
            "calls": {"task": 0, "reflection": 0, "verify": 0},
        }

    module_name = f"alphaapollo.learning.text_opt.optimizers.{optimizer_name}"
    optimizer_module = types.ModuleType(module_name)
    optimizer_module.optimize_text = fake_optimize_text
    monkeypatch.setitem(sys.modules, module_name, optimizer_module)
    monkeypatch.setattr(session_llm_module, "OpenAISessionLLM", FakeOpenAISessionLLM)

    config = {
        "alphaapollo": {
            "learning": {
                "text_opt": {
                    "optimizer": optimizer_name,
                    "optimizer_config": {"objective": "test objective"},
                    "steps": 2,
                    "batch_size": 1,
                    "seed_text": "seed",
                    "endpoint": {
                        "base_url": "http://localhost:1/v1",
                        "model": "fake",
                    },
                    "budget": {"wall_time_s": 100},
                    "data": {
                        "train": [{"problem": "train", "gold": "1"}],
                        "val": [{"problem": "val", "gold": "2"}],
                    },
                }
            }
        }
    }
    config_path = tmp_path / f"{optimizer_name}.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = main_entry(str(config_path))

    assert result["optimizer"] == optimizer_name
    assert result["best_text"] == f"{optimizer_name}-optimized"
    assert received["optimizer_config"] == {"objective": "test objective"}
    assert received["steps"] == 2
    assert received["batch_size"] == 1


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
