"""Configuration and catalog-selection tests for the unified Math evaluator."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest
import yaml

from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.records import WorkflowInput
from examples.math.evaluation_config import EvaluationConfig, resolve_config
from examples.math.registry import catalog_rows, select_tasks

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]


def _namespace(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "config": None,
        "benchmark": None,
        "verifier": None,
        "task_ids": None,
        "official_task_ids": None,
        "all_tasks": False,
        "repeats": None,
        "run_config": None,
        "model": None,
        "output_root": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _write_yaml(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _yaml_payload(tmp_path: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "evaluation": {
            "benchmark": "horizon_math",
            "verifier": "math.horizon_math",
            "tasks": {"mode": "subset", "ids": [0, 2]},
            "repeats_per_task": 3,
            "verifier_options": {"required_digits": 30},
        },
        "run": {
            "config": str(REPOSITORY_ROOT / "examples/math/horizon_math/config.yaml"),
            "model": "fixture-model",
            "output_root": str(tmp_path / "runs"),
        },
    }


def _catalog(
    benchmark: str = "horizon_math",
    *official_ids: str,
) -> tuple[WorkflowInput, ...]:
    identifiers = official_ids or ("zeta_task", "alpha_task", "middle_task")
    return tuple(
        WorkflowInput(
            input_id=official_id,
            problem=f"Problem for {official_id}",
            metadata={"benchmark": benchmark, "task_id": official_id},
        )
        for official_id in identifiers
    )


def _evaluation_config(
    tmp_path: Path,
    *,
    benchmark: str = "horizon_math",
    verifier: str = "math.horizon_math",
    tasks: dict[str, object] | None = None,
) -> EvaluationConfig:
    return EvaluationConfig(
        benchmark=benchmark,
        verifier=verifier,
        tasks={"mode": "all"} if tasks is None else tasks,
        repeats_per_task=1,
        run_config=REPOSITORY_ROOT / f"examples/math/{benchmark}/config.yaml",
        model=None,
        output_root=tmp_path / "runs",
        verifier_options={},
    )


def test_yaml_resolves_the_complete_evaluation_contract(tmp_path: Path) -> None:
    source = _write_yaml(tmp_path, _yaml_payload(tmp_path))

    config = resolve_config(_namespace(config=source))

    assert config.benchmark == "horizon_math"
    assert config.verifier == "math.horizon_math"
    assert dict(config.tasks or {}) == {"mode": "subset", "ids": [0, 2]}
    assert config.repeats_per_task == 3
    assert config.run_config == REPOSITORY_ROOT / "examples/math/horizon_math/config.yaml"
    assert config.model == "fixture-model"
    assert config.output_root == tmp_path / "runs"
    assert config.verifier_options == {"required_digits": 30}


def test_relative_run_paths_are_resolved_from_the_evaluation_yaml(
    tmp_path: Path,
) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("version: 1\n", encoding="utf-8")
    payload = _yaml_payload(tmp_path)
    payload["run"] = {
        "config": "recipe.yaml",
        "output_root": "results",
    }
    source = _write_yaml(tmp_path, payload)

    config = resolve_config(_namespace(config=source))

    assert config.run_config == recipe
    assert config.output_root == tmp_path / "results"


def test_yaml_official_ids_resolve_to_the_same_catalog_indices(tmp_path: Path) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["tasks"] = {
        "mode": "subset",
        "official_ids": ["middle_task", "zeta_task"],
    }
    source = _write_yaml(tmp_path, payload)

    config = resolve_config(_namespace(config=source))

    assert select_tasks(config, _catalog()) == (2, 0)


def test_yaml_verifier_paths_are_resolved_from_the_config_directory(
    tmp_path: Path,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["verifier_options"] = {
        "upstream_root": "upstream",
        "data_dir": "data",
        "generation_file": "reports/generation.json",
        "timeout_s": 30,
    }
    source = _write_yaml(tmp_path, payload)

    config = resolve_config(_namespace(config=source))

    assert config.verifier_options == {
        "upstream_root": str(tmp_path / "upstream"),
        "data_dir": str(tmp_path / "data"),
        "generation_file": str(tmp_path / "reports/generation.json"),
        "timeout_s": 30,
    }


def test_cli_values_override_yaml_and_a_cli_selector_replaces_yaml_selection(
    tmp_path: Path,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["tasks"] = {
        "mode": "subset",
        "official_ids": ["zeta_task"],
    }
    source = _write_yaml(tmp_path, payload)
    cli_recipe = tmp_path / "cli-recipe.yaml"
    cli_output = tmp_path / "cli-runs"

    config = resolve_config(
        _namespace(
            config=source,
            task_ids=[1, 2],
            repeats=5,
            run_config=cli_recipe,
            model="cli-model",
            output_root=cli_output,
        )
    )

    assert dict(config.tasks or {}) == {"mode": "subset", "ids": [1, 2]}
    assert config.repeats_per_task == 5
    assert config.run_config == cli_recipe.resolve()
    assert config.model == "cli-model"
    assert config.output_root == cli_output.resolve()


def test_cli_benchmark_change_resets_yaml_benchmark_defaults(tmp_path: Path) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["verifier_options"] = {}
    source = _write_yaml(tmp_path, payload)

    config = resolve_config(
        _namespace(
            config=source,
            benchmark="algotune",
            all_tasks=True,
        )
    )

    assert config.benchmark == "algotune"
    assert config.verifier == "math.algotune"
    assert config.run_config == REPOSITORY_ROOT / "examples/math/algotune/config.yaml"


def test_cli_benchmark_change_requires_a_replacement_cli_selector(tmp_path: Path) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["verifier_options"] = {}
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="tasks.*benchmark|benchmark.*tasks"):
        resolve_config(_namespace(config=source, benchmark="algotune"))


def test_cli_benchmark_change_rejects_yaml_verifier_options(tmp_path: Path) -> None:
    source = _write_yaml(tmp_path, _yaml_payload(tmp_path))

    with pytest.raises(ConfigError, match="verifier_options.*benchmark"):
        resolve_config(
            _namespace(
                config=source,
                benchmark="algotune",
                all_tasks=True,
            )
        )


def test_cli_benchmark_change_rejects_an_implicit_custom_yaml_recipe(
    tmp_path: Path,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["verifier_options"] = {}
    payload["run"]["config"] = "custom-recipe.yaml"
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match=r"run\.config.*benchmark"):
        resolve_config(
            _namespace(
                config=source,
                benchmark="algotune",
                all_tasks=True,
            )
        )


def test_explicit_cli_recipe_permits_a_yaml_benchmark_change(tmp_path: Path) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["verifier_options"] = {}
    payload["run"]["config"] = "old-custom-recipe.yaml"
    source = _write_yaml(tmp_path, payload)
    selected_recipe = tmp_path / "selected-recipe.yaml"

    config = resolve_config(
        _namespace(
            config=source,
            benchmark="algotune",
            all_tasks=True,
            run_config=selected_recipe,
        )
    )

    assert config.benchmark == "algotune"
    assert config.verifier == "math.algotune"
    assert config.run_config == selected_recipe.resolve()


@pytest.mark.parametrize(
    "selector",
    (
        {"official_task_ids": ["middle_task", "zeta_task"]},
        {"all_tasks": True},
    ),
)
def test_each_cli_selector_replaces_the_yaml_task_block(
    tmp_path: Path,
    selector: dict[str, object],
) -> None:
    source = _write_yaml(tmp_path, _yaml_payload(tmp_path))

    config = resolve_config(_namespace(config=source, **selector))

    if selector.get("all_tasks"):
        assert dict(config.tasks or {}) == {"mode": "all"}
    else:
        assert dict(config.tasks or {}) == {
            "mode": "subset",
            "official_ids": ["middle_task", "zeta_task"],
        }


@pytest.mark.parametrize(
    "selectors",
    (
        {"task_ids": [0], "official_task_ids": ["zeta_task"]},
        {"task_ids": [0], "all_tasks": True},
        {"official_task_ids": ["zeta_task"], "all_tasks": True},
    ),
)
def test_cli_task_selectors_are_mutually_exclusive(
    tmp_path: Path,
    selectors: dict[str, object],
) -> None:
    source = _write_yaml(tmp_path, _yaml_payload(tmp_path))

    with pytest.raises(ConfigError, match="task|selector|exclusive"):
        resolve_config(_namespace(config=source, **selectors))


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("unexpected",), True),
        (("evaluation", "unexpected"), True),
        (("evaluation", "tasks", "unexpected"), True),
        (("run", "unexpected"), True),
    ),
)
def test_yaml_rejects_unknown_keys(
    tmp_path: Path,
    path: tuple[str, ...],
    value: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    cursor: dict[str, Any] = payload
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="unknown"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize("version", (0, 2, True, 1.0, "1"))
def test_yaml_requires_schema_version_one(tmp_path: Path, version: object) -> None:
    payload = _yaml_payload(tmp_path)
    payload["version"] = version
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="version.*1"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize("section", (None, [], "horizon_math"))
def test_evaluation_section_must_be_a_mapping(tmp_path: Path, section: object) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"] = section
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="evaluation.*mapping"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize("benchmark", ("unknown", "", True, ["horizon_math"]))
def test_unknown_or_malformed_benchmark_is_rejected(
    tmp_path: Path,
    benchmark: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["benchmark"] = benchmark
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="benchmark"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize(
    ("benchmark", "verifier"),
    (
        ("horizon_math", "math.ale_bench"),
        ("ale_bench", "math.algotune"),
        ("algotune", "math.horizon_math"),
        ("horizon_math", "math.missing"),
    ),
)
def test_benchmark_rejects_an_incompatible_verifier(
    tmp_path: Path,
    benchmark: str,
    verifier: str,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["benchmark"] = benchmark
    payload["evaluation"]["verifier"] = verifier
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="incompatible with benchmark"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize(
    "tasks",
    (
        None,
        [],
        "all",
        {},
        {"mode": "missing"},
        {"mode": "all", "ids": [0]},
        {"mode": "subset"},
        {"mode": "subset", "ids": [0], "official_ids": ["zeta_task"]},
    ),
)
def test_yaml_rejects_malformed_or_ambiguous_task_selection(
    tmp_path: Path,
    tasks: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["tasks"] = tasks
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="tasks|mode|exactly one"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize("mode", ([], {}))
def test_unhashable_task_mode_is_a_configuration_error(
    tmp_path: Path,
    mode: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["tasks"] = {"mode": mode, "ids": [0]}
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match=r"tasks\.mode"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize(
    "ids",
    (
        [],
        "0",
        [True],
        [-1],
        [1.5],
        [0, 0],
    ),
)
def test_numeric_task_ids_are_non_negative_unique_integers(
    tmp_path: Path,
    ids: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["tasks"] = {"mode": "subset", "ids": ids}
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="ids|non-negative|duplicate"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize(
    "official_ids",
    (
        [],
        "zeta_task",
        [True],
        [""],
        ["  "],
        ["zeta_task", "zeta_task"],
    ),
)
def test_official_task_ids_are_non_empty_unique_strings(
    tmp_path: Path,
    official_ids: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["tasks"] = {
        "mode": "subset",
        "official_ids": official_ids,
    }
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="official_ids|non-empty|duplicate"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize("repeats", (0, -1, True, 1.5, "3"))
def test_repeats_per_task_must_be_a_positive_integer(
    tmp_path: Path,
    repeats: object,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["repeats_per_task"] = repeats
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="repeats_per_task|positive integer"):
        resolve_config(_namespace(config=source))


@pytest.mark.parametrize("options", (None, [], "timeout_s=1"))
def test_verifier_options_must_be_a_mapping(tmp_path: Path, options: object) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["verifier_options"] = options
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="verifier_options.*mapping"):
        resolve_config(_namespace(config=source))


def test_cli_model_override_must_be_non_empty(tmp_path: Path) -> None:
    source = _write_yaml(tmp_path, _yaml_payload(tmp_path))

    with pytest.raises(ConfigError, match="model"):
        resolve_config(_namespace(config=source, model="  "))


def test_native_recipe_defaults_to_the_selected_benchmark_config() -> None:
    config = resolve_config(
        _namespace(
            benchmark="algotune",
            verifier="math.algotune",
            all_tasks=True,
            repeats=1,
        )
    )

    assert config.run_config == REPOSITORY_ROOT / "examples/math/algotune/config.yaml"
    assert config.run_config.is_file()
    assert config.verifier == "math.algotune"
    assert config.repeats_per_task == 1
    assert config.model is None
    assert config.output_root == REPOSITORY_ROOT / "runs/math/evaluations"


def test_registered_native_recipe_cannot_be_used_for_another_benchmark(
    tmp_path: Path,
) -> None:
    payload = _yaml_payload(tmp_path)
    payload["evaluation"]["benchmark"] = "algotune"
    payload["evaluation"]["verifier"] = "math.algotune"
    payload["evaluation"]["verifier_options"] = {}
    source = _write_yaml(tmp_path, payload)

    with pytest.raises(ConfigError, match="belongs to benchmark.*horizon_math.*algotune"):
        resolve_config(_namespace(config=source))


def test_catalog_rows_expose_numeric_and_official_ids_without_sorting() -> None:
    catalog = _catalog()

    assert catalog_rows(catalog) == [
        {"task_id": 0, "official_task_id": "zeta_task"},
        {"task_id": 1, "official_task_id": "alpha_task"},
        {"task_id": 2, "official_task_id": "middle_task"},
    ]


@pytest.mark.parametrize("operation", (catalog_rows,))
def test_catalog_projection_rejects_an_empty_catalog(operation: object) -> None:
    with pytest.raises(ConfigError, match="catalog must not be empty"):
        operation(())  # type: ignore[operator]


def test_task_selection_rejects_an_empty_catalog(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="catalog must not be empty"):
        select_tasks(_evaluation_config(tmp_path), ())


@pytest.mark.parametrize(
    ("tasks", "expected"),
    (
        ({"mode": "subset", "ids": [2, 0]}, (2, 0)),
        (
            {"mode": "subset", "official_ids": ["middle_task", "zeta_task"]},
            (2, 0),
        ),
        ({"mode": "all"}, (0, 1, 2)),
    ),
)
def test_task_selection_preserves_requested_or_catalog_order(
    tmp_path: Path,
    tasks: dict[str, object],
    expected: tuple[int, ...],
) -> None:
    config = _evaluation_config(tmp_path, tasks=tasks)

    assert select_tasks(config, _catalog()) == expected


@pytest.mark.parametrize("ids", ([3], [0, 3]))
def test_numeric_selection_rejects_out_of_range_ids(
    tmp_path: Path,
    ids: list[int],
) -> None:
    config = _evaluation_config(tmp_path, tasks={"mode": "subset", "ids": ids})

    with pytest.raises(ConfigError, match="out of range"):
        select_tasks(config, _catalog())


def test_official_selection_rejects_unknown_ids(tmp_path: Path) -> None:
    config = _evaluation_config(
        tmp_path,
        tasks={"mode": "subset", "official_ids": ["missing_task"]},
    )

    with pytest.raises(ConfigError, match="unknown official task IDs.*missing_task"):
        select_tasks(config, _catalog())


def test_catalog_rejects_duplicate_official_ids(tmp_path: Path) -> None:
    config = _evaluation_config(tmp_path)

    with pytest.raises(ConfigError, match="duplicate official task IDs"):
        select_tasks(config, _catalog("horizon_math", "zeta_task", "zeta_task"))


def test_catalog_rejects_tasks_from_another_benchmark(tmp_path: Path) -> None:
    config = _evaluation_config(tmp_path)

    with pytest.raises(ConfigError, match="does not belong"):
        select_tasks(config, _catalog("ale_bench"))
