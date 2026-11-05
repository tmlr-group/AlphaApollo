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
    source = Path("examples/math/circle_packing/configs/optimization_gepa.yaml").resolve()
    config = load_config(source)
    recipe = yaml.safe_load(config.source.read_text(encoding="utf-8"))
    prompt_search = recipe["alphahebe"]["prompt_search"]

    assert config.search.run_config.workflow.roles[0].id == "solver"
    assert config.search.run_config.workflow.roles[0].system_prompt == prompt_search["seed_text"]
    assert config.search.run_config.dataset.path.name == "search.jsonl"
    assert config.promotion.run_config.dataset.path.name == "promotion.jsonl"
    assert prompt_search["data"]["train"] == "../data/search.jsonl"
    assert not list(Path("alphaapollo/applications/optimization/configs").glob("*.yaml"))


def test_example_config_declares_disjoint_aime_splits() -> None:
    """The example config must stay coherent now that gold is not bundled.

    The referenced file is a prepared-dataset build output, so it is absent in a
    clean checkout; the split ranges are asserted structurally instead of by
    loading rows.
    """

    config_path = Path(__file__).parents[4] / "examples/math/aime/optimization/prompt_search.yaml"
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

    assert extras["optimization"] == ["alphahebe>=0.1.0,<0.2"]
    for name in ("textgrad", "gepa", "optimize-anything", "skillopt"):
        assert extras[f"alphahebe-{name}"] == [f"alphahebe[{name}]>=0.1.0,<0.2"]
    assert all(
        not requirement.startswith(("textgrad", "gepa", "skillopt"))
        for requirement in extras["learning"]
    )
