from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from alphaapollo.applications.optimization.config import load_config, with_output_directory


def _write_config(tmp_path: Path, **overrides: object) -> Path:
    raw: dict[str, object] = {
        "version": 2,
        "mutable_role": "solver",
        "output_directory": "outputs/run-1",
        "search": {
            "dataset": {
                "path": "search.jsonl",
                "input_key": "question",
                "id_key": "task_id",
            },
            "evaluator": "public-v1",
        },
        "promotion": {
            "dataset": {
                "path": "promotion.jsonl",
                "input_key": "question",
                "id_key": "task_id",
            },
            "evaluator": "protected-v1",
        },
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
        "alphahebe": {
            "prompt_search": {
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
        },
    }
    raw.update(overrides)
    path = tmp_path / "alphahebe.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def test_load_config_builds_one_validated_run_recipe(tmp_path: Path) -> None:
    source = _write_config(tmp_path)
    config = load_config(source)

    assert config.source == source.resolve()
    assert config.search.run_config.workflow.roles[0].system_prompt == "seed prompt"
    assert config.search.run_config.dataset.path == (tmp_path / "search.jsonl").resolve()
    assert config.promotion.run_config.dataset.path == (tmp_path / "promotion.jsonl").resolve()
    assert config.search.evaluator_id == "public-v1"
    assert config.promotion.evaluator_id == "protected-v1"
    assert config.mutable_role == "solver"


def test_load_config_rejects_unknown_fields(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown AlphaHebe config fields"):
        load_config(_write_config(tmp_path, iterations=20))


def test_load_config_refuses_run_owned_dataset_override(tmp_path: Path) -> None:
    source = _write_config(tmp_path)
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw["run"]["dataset"] = {"path": "other.jsonl"}
    source.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    with pytest.raises(ValueError, match="belong to evidence bindings"):
        load_config(source)


def test_output_override_preserves_datasets_and_rebinds_outputs(tmp_path: Path) -> None:
    config = load_config(_write_config(tmp_path))

    rebound = with_output_directory(config, tmp_path / "different")

    assert rebound.output_directory == (tmp_path / "different").resolve()
    assert rebound.search.run_config.dataset.path == config.search.run_config.dataset.path
    assert rebound.promotion.run_config.dataset.path == config.promotion.run_config.dataset.path
    assert rebound.search.run_config.output.directory == (tmp_path / "different/search").resolve()
    assert (
        rebound.promotion.run_config.output.directory
        == (tmp_path / "different/promotion").resolve()
    )


def test_circle_packing_recipe_is_an_example_not_an_application_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALPHAAPOLLO_API_KEY", "test-key")
    source = Path("examples/circle_packing/configs/optimization_gepa.yaml").resolve()
    config = load_config(source)
    recipe = yaml.safe_load(config.source.read_text(encoding="utf-8"))
    prompt_search = recipe["alphahebe"]["prompt_search"]

    assert config.search.run_config.workflow.roles[0].id == "solver"
    assert config.search.run_config.workflow.roles[0].system_prompt == prompt_search["seed_text"]
    assert config.search.run_config.dataset.path.name == "search.jsonl"
    assert config.promotion.run_config.dataset.path.name == "promotion.jsonl"
    assert prompt_search["data"]["train"] == "../data/search.jsonl"
    assert not list(Path("alphaapollo/applications/optimization/configs").glob("*.yaml"))
