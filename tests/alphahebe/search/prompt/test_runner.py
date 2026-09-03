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

"""Input validation and dispatch for configured prompt search."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
import yaml

from alphahebe.search.prompt.run_identity import _callable_descriptor
from alphahebe.search.prompt.runner import _load_examples, _prompt_search_config


def test_load_examples_preserves_provider_fields(tmp_path) -> None:
    path = tmp_path / "aime.jsonl"
    path.write_text(
        json.dumps({"id": "60", "problem": "Compute 1+1.", "answer": "2"}) + "\n",
        encoding="utf-8",
    )

    rows = _load_examples(str(path))

    assert rows == [{"id": "60", "problem": "Compute 1+1.", "answer": "2"}]


def test_load_examples_does_not_mutate_inline_rows() -> None:
    source = [{"problem": "Compute 2+2.", "answer": "4"}]

    rows = _load_examples(source)

    assert rows == source
    assert rows[0] is not source[0]


def test_load_examples_resolves_path_and_slice_relative_to_config(tmp_path) -> None:
    path = tmp_path / "aime.jsonl"
    path.write_text(
        "\n".join(json.dumps({"problem": f"p{index}", "answer": str(index)}) for index in range(3))
        + "\n",
        encoding="utf-8",
    )

    rows = _load_examples({"path": "aime.jsonl", "start": 1, "stop": 3}, base_dir=tmp_path)

    assert [row["problem"] for row in rows] == ["p1", "p2"]
    assert [row["answer"] for row in rows] == ["1", "2"]


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"start": 0, "stop": 1}, "path"),
        ({"path": "missing.jsonl", "extra": 1}, "unknown"),
    ],
)
def test_load_examples_rejects_invalid_path_specs(spec, message, tmp_path) -> None:
    with pytest.raises(ValueError, match=message):
        _load_examples(spec, base_dir=tmp_path)


def test_example_config_declares_disjoint_aime_splits() -> None:
    """The example config must stay coherent now that gold is not bundled.

    The referenced file is a prepared-dataset build output, so it is absent in a
    clean checkout; the split ranges are asserted structurally instead of by
    loading rows.
    """

    config_path = Path(__file__).parents[4] / "examples/aime/configs/alphahebe_prompt_search.yaml"
    root = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg = root["alphahebe"]["prompt_search"]

    train = cfg["data"]["train"]
    val = cfg["data"]["val"]

    assert train["stop"] - train["start"] == 20
    assert val["stop"] - val["start"] == 10
    assert train["stop"] <= val["start"], "train and val ranges must not overlap"
    assert not Path(train["path"]).is_absolute()
    assert "data_preprocess" not in train["path"], "gold is no longer shipped in the package"
    assert cfg["batch_size"] == 3
    assert cfg["budget"]["max_tokens"] == 32768
    assert cfg["budget"]["wall_time_s"] == 7200
    assert cfg["endpoint"]["request_timeout_s"] == 7200
    assert cfg["endpoint"]["model_source"] == "Qwen/Qwen3.5-27B"
    assert cfg["endpoint"]["enable_thinking"] is False
    assert cfg["reflection_endpoint"]["enable_thinking"] is True
    assert cfg["seed_text"] == (
        "You are a careful mathematician. Solve the problem step by step and put the "
        "final answer in \\boxed{...}. Only the boxed value is graded."
    )


def test_optimizer_extras_are_separate_from_model_learning() -> None:
    tomllib = pytest.importorskip("tomllib")
    pyproject = Path(__file__).parents[4] / "pyproject.toml"
    metadata = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = metadata["project"]["optional-dependencies"]

    assert "textgrad==0.1.8" in extras["alphahebe-textgrad"]
    gepa_requirement = (
        "gepa @ git+https://github.com/gepa-ai/gepa.git@0632cdb5dcc052e690eab439e1b4a7e3e9cfe407"
    )
    assert gepa_requirement in extras["alphahebe-gepa"]
    assert gepa_requirement in extras["alphahebe-optimize-anything"]
    skillopt_requirement = (
        "skillopt @ git+https://github.com/microsoft/SkillOpt.git"
        "@e4ea6a6771e797ef820cdd8bfea64c57e0481065"
    )
    assert skillopt_requirement in extras["alphahebe-skillopt"]
    assert all(
        not requirement.startswith(("textgrad", "gepa", "skillopt"))
        for requirement in extras["learning"]
    )


@pytest.mark.parametrize("optimizer_name", ["textgrad", "gepa", "skillopt"])
def test_run_prompt_search_dispatches_all_official_backends(
    monkeypatch,
    tmp_path,
    optimizer_name,
) -> None:
    import alphahebe.search.prompt.runner as main_module

    received: dict = {}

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

    module_name = {
        "textgrad": "alphahebe.methods.textgrad.optimizer",
        "gepa": "alphahebe.methods.gepa.engine",
        "skillopt": "alphahebe.methods.skillopt.optimizer",
    }[optimizer_name]
    optimizer_module = types.ModuleType(module_name)
    optimizer_module.optimize_text = fake_optimize_text
    monkeypatch.setitem(sys.modules, module_name, optimizer_module)
    config = {
        "alphahebe": {
            "prompt_search": {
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
    config_path = tmp_path / f"{optimizer_name}.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    task_llm = object()
    reflection_llm = object()

    def score_fn(inst, completion):  # noqa: ARG001
        return 0.0, "feedback"

    result = main_module.run_prompt_search(
        str(config_path),
        task_llm=task_llm,
        reflection_llm=reflection_llm,
        score_fn=score_fn,
    )

    assert result["optimizer"] == optimizer_name
    assert result["best_text"] == f"{optimizer_name}-optimized"
    assert received["optimizer_config"] == {"objective": "test objective"}
    assert received["steps"] == 2
    assert received["batch_size"] == 1
    assert received["task_llm"] is task_llm
    assert received["reflection_llm"] is reflection_llm
    assert received["score_fn"] is score_fn


@pytest.mark.parametrize(
    "row",
    [
        {"gold": "1"},
    ],
)
def test_load_split_rejects_rows_missing_problem(row) -> None:
    with pytest.raises(ValueError, match="problem"):
        _load_examples([row])


def test_load_split_accepts_evaluator_owned_rows_without_gold() -> None:
    assert _load_examples([{"problem": "Compute 0+1."}]) == [{"problem": "Compute 0+1."}]


def test_load_split_rejects_boolean_slice_bounds(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"problem":"p","gold":"g"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="integers"):
        _load_examples({"path": str(path), "start": False, "stop": True})


def test_config_rejects_unknown_prompt_search_fields() -> None:
    with pytest.raises(ValueError, match="batch_szie"):
        _prompt_search_config(
            {
                "alphahebe": {
                    "prompt_search": {
                        "seed_text": "seed",
                        "batch_szie": 1,
                    }
                }
            }
        )


def test_scorer_fingerprint_is_independent_of_install_path() -> None:
    source = 'def score(inst, completion):\n    return 0.0, "feedback"\n'
    first: dict = {}
    second: dict = {}
    exec(compile(source, "/install/a/scorer.py", "exec"), first)
    exec(compile(source, "/install/b/scorer.py", "exec"), second)

    assert _callable_descriptor(first["score"]) == _callable_descriptor(second["score"])


def test_run_prompt_search_rejects_empty_validation_before_constructing_models(
    tmp_path,
) -> None:
    from alphahebe.search.prompt.runner import run_prompt_search

    config = {
        "alphahebe": {
            "prompt_search": {
                "optimizer": "textgrad",
                "steps": 1,
                "seed_text": "seed",
                "endpoint": {"base_url": "http://localhost:1/v1", "model": "fake"},
                "data": {
                    "train": [{"problem": "train", "gold": "1"}],
                    "val": [],
                },
            }
        }
    }
    path = tmp_path / "empty-val.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="validation"):
        run_prompt_search(
            str(path),
            task_llm=object(),
            reflection_llm=object(),
            score_fn=lambda inst, completion: (0.0, "feedback"),  # noqa: ARG005
        )
