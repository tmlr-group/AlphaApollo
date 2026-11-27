"""Packaged Math search recipes and their exact candidate budget."""

from __future__ import annotations

import importlib.resources
from pathlib import Path

import pytest

from alphaapollo.records.values import _thaw_json
from alphaapollo.workflows.config import load_run_config, load_workflow_config
from alphaapollo.workflows.setup.composition import validate_composition_config

REPOSITORY_ROOT = Path(__file__).parents[3]
PRESET_ROOT = REPOSITORY_ROOT / "alphaapollo" / "configs" / "domains" / "math" / "preset"
EXAMPLE_ROOT = REPOSITORY_ROOT / "examples" / "math" / "circle_packing" / "configs"
METHODS = (
    "topk",
    "best_of_n",
    "beam_search",
    "openevolve_native",
    "adaevolve",
)
WORKFLOW_NAMES = {
    "topk": "math_topk",
    "best_of_n": "math_best_of_n",
    "beam_search": "math_beam_search",
    "openevolve_native": "math_openevolve_native",
    "adaevolve": "math_adaevolve",
}


@pytest.mark.parametrize("method", METHODS)
def test_math_preset_has_one_sequential_twenty_candidate_topology(method: str) -> None:
    workflow = load_workflow_config(PRESET_ROOT / f"{method}.yaml")

    assert workflow.name == WORKFLOW_NAMES[method]
    assert workflow.ensemble is None
    assert [(step.id, step.kind, step.output) for step in workflow.steps] == [
        ("evolve", "agent", False),
        ("final", "agent", True),
    ]
    assert [
        (transition.source, transition.target, transition.max_iterations)
        for transition in workflow.transitions
    ] == [
        ("evolve", "evolve", 18),
        ("evolve", "final", None),
    ]
    assert workflow.entry_step == "evolve"
    assert "history" not in (PRESET_ROOT / f"{method}.yaml").read_text(encoding="utf-8").lower()


@pytest.mark.parametrize("method", METHODS)
def test_circle_packing_math_example_uses_official_policy_and_twenty_rounds(
    method: str,
) -> None:
    config = load_run_config(EXAMPLE_ROOT / f"{method}.yaml")
    options = _thaw_json(config.memory.options)  # type: ignore[union-attr]

    assert config.workflow.name == WORKFLOW_NAMES[method]
    assert config.memory is not None
    assert config.memory.adapter == "math"
    assert options["candidate_budget"] == 20
    assert options["retry_times"] == 3
    assert (
        Path(options["initial_program_path"]).resolve()
        == (
            REPOSITORY_ROOT / "examples" / "math" / "circle_packing" / "initial_program.py"
        ).resolve()
    )
    assert config.execution.samples == 1
    assert config.execution.limit == 1
    assert config.workflow.ensemble is None


@pytest.mark.parametrize("method", METHODS)
def test_circle_packing_math_example_is_a_valid_composition(method: str) -> None:
    pytest.importorskip("skydiscover")

    validate_composition_config(load_run_config(EXAMPLE_ROOT / f"{method}.yaml"))


@pytest.mark.parametrize("method", METHODS)
def test_math_preset_composes_from_a_recipe_outside_the_checkout(
    method: str, tmp_path: Path
) -> None:
    recipe = tmp_path / "run.yaml"
    recipe.write_text(
        f"""\
defaults:
  - domains/math/preset@workflow: {method}
  - /shared/dataset@dataset: default
  - /shared/runtime@runtimes.solver: alphaapollo
  - /shared/environment@environment: none
  - _self_
version: 1
dataset:
  path: tasks.jsonl
verifiers: {{}}
output:
  directory: output
""",
        encoding="utf-8",
    )

    config = load_run_config(recipe)

    assert config.workflow == load_workflow_config(PRESET_ROOT / f"{method}.yaml")


def test_only_complete_math_search_methods_are_packaged() -> None:
    assert {path.stem for path in PRESET_ROOT.glob("*.yaml")} == set(METHODS)
    assert not (EXAMPLE_ROOT / "gepa_native.yaml").exists()
    assert not (EXAMPLE_ROOT / "evox.yaml").exists()
    assert not list(
        (REPOSITORY_ROOT / "alphaapollo/configs/shared/preset/search/skydiscover").glob("*.yaml")
    )

    packaged = importlib.resources.files("alphaapollo.configs").joinpath("domains/math/preset")
    assert {item.name for item in packaged.iterdir() if item.name.endswith(".yaml")} == {
        f"{method}.yaml" for method in METHODS
    }
