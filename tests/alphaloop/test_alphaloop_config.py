from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from alphaapollo.applications.optimization.config import load_config, with_output_directory


def _write_config(tmp_path: Path, **overrides: object) -> Path:
    raw: dict[str, object] = {
        "version": 1,
        "mutable_role": "solver",
        "output_directory": "outputs/run-1",
        "tasks": [{"task_id": "circle", "problem": "pack circles", "gold": "withheld"}],
        "run": {
            "version": 1,
            "workflow": {
                "version": 1,
                "name": "circle-packing",
                "roles": [
                    {
                        "id": "solver",
                        "target": "solver",
                        "system_prompt": "seed prompt",
                        "tools": [],
                    }
                ],
                "steps": [{"id": "solve", "kind": "agent", "role": "solver", "output": True}],
                "entry_step": "solve",
                "transitions": [],
            },
            "runtimes": {"solver": {"type": "alphaapollo", "options": {}}},
            "verifiers": {},
            "environment": {"type": "circle_packing", "options": {}},
            "execution": {"samples": 1, "concurrency": 1, "resume": False},
            "scoring": None,
        },
        "alphaapollo": {
            "learning": {
                "text_opt": {
                    "optimizer": "gepa",
                    "steps": 1,
                    "batch_size": 1,
                    "seed_text": "seed prompt",
                    "endpoint": {"base_url": "http://task/v1", "model": "luna"},
                    "reflection_endpoint": {
                        "base_url": "http://reflection/v1",
                        "model": "terra",
                    },
                    "budget": {"max_tokens": 32768},
                    "data": {
                        "train": [{"problem": "pack circles", "gold": "withheld"}],
                        "val": [{"problem": "pack circles", "gold": "withheld"}],
                    },
                }
            }
        },
    }
    raw.update(overrides)
    path = tmp_path / "alphaloop.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_load_config_builds_one_validated_run_recipe(tmp_path: Path) -> None:
    source = _write_config(tmp_path)
    config = load_config(source)

    assert config.source == source.resolve()
    assert config.run_config.workflow.roles[0].system_prompt == "seed prompt"
    assert config.run_config.dataset.path == (tmp_path / "outputs/run-1/inputs.jsonl").resolve()
    assert config.tasks[0].dataset_row() == {"task_id": "circle", "question": "pack circles"}
    assert config.mutable_role == "solver"


def test_load_config_rejects_unknown_fields(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown AlphaLoop config fields"):
        load_config(_write_config(tmp_path, iterations=20))


def test_load_config_refuses_run_owned_dataset_override(tmp_path: Path) -> None:
    source = _write_config(tmp_path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["run"]["dataset"] = {"path": "other.jsonl"}
    source.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="owned by AlphaLoop"):
        load_config(source)


def test_output_override_rebinds_dataset_and_workflow_outputs(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))

    rebound = with_output_directory(config, tmp_path / "different")

    assert rebound.output_directory == (tmp_path / "different").resolve()
    assert rebound.run_config.dataset.path == (tmp_path / "different/inputs.jsonl").resolve()
    assert rebound.run_config.output.directory == (tmp_path / "different/workflow").resolve()


def test_packaged_circle_packing_gepa_is_the_only_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPHAAPOLLO_API_KEY", "test-key")
    source = files("alphaapollo.applications.optimization.configs").joinpath("circle_packing_gepa.yaml")
    config = load_config(Path(str(source)))
    recipe = yaml.safe_load(config.source.read_text(encoding="utf-8"))
    text_opt = recipe["alphaapollo"]["learning"]["text_opt"]

    assert config.run_config.workflow.roles[0].id == "solver"
    assert config.run_config.workflow.roles[0].system_prompt == text_opt["seed_text"]
    assert config.tasks[0].problem == text_opt["data"]["train"][0]["problem"]
    assert sorted(path.name for path in Path(str(files("alphaapollo.applications.optimization.configs"))).glob("*.yaml")) == [
        "circle_packing_gepa.yaml"
    ]
