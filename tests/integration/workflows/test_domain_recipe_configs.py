"""Operator recipes load domain resources outside the source tree."""

from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from alphaapollo.workflows.config import compose_config_mapping, load_run_config
from examples.software.flashinfer_bench.run import read_config

ROOT = Path(__file__).resolve().parents[3]


def test_domain_defaults_leave_input_and_output_beside_operator_recipe(tmp_path: Path) -> None:
    raw = compose_config_mapping(ROOT / "examples/math/ale_bench/config.yaml")
    raw.pop("workflow")
    raw["defaults"] = [{"/domains/math/ale_bench@workflow": "one_shot"}, "_self_"]
    raw["dataset"]["path"] = "inputs/tasks.jsonl"
    raw["output"]["directory"] = "outputs"
    source = tmp_path / "run.yaml"
    source.write_text(yaml.safe_dump(raw), encoding="utf-8")

    actual = load_run_config(source)

    assert actual.dataset.path == tmp_path / "inputs/tasks.jsonl"
    assert actual.output.directory == tmp_path / "outputs"
    assert "algorithm_engineer" in {role.id for role in actual.workflow.roles}
    assert "domains" not in compose_config_mapping(source)


@pytest.mark.parametrize("name", ["config", "config_iterative", "config_apollo_pi"])
def test_ale_recipe_loads_without_a_sibling_workflow(name: str, tmp_path: Path) -> None:
    source = ROOT / "examples/math/ale_bench" / f"{name}.yaml"
    copied = tmp_path / source.name
    copied.write_bytes(source.read_bytes())

    expected = load_run_config(source)
    actual = load_run_config(copied)

    assert actual.workflow == expected.workflow
    assert actual.runtimes == expected.runtimes
    assert actual.verifiers == expected.verifiers
    assert actual.runtimes["solver"].options["candidate_file"] == "solution.cpp"
    assert "algorithm_engineer" in {role.id for role in actual.workflow.roles}


@pytest.mark.parametrize("backend", ["direct", "pi", "apollo"])
def test_flashinfer_recipe_keeps_backend_specific_workflow(backend: str, tmp_path: Path) -> None:
    directory = files("alphaapollo.configs").joinpath("domains/software/flashinfer_bench")
    source = directory / f"{backend}.yaml"
    copied = tmp_path / source.name
    copied.write_bytes(source.read_bytes())
    (tmp_path / "common.yaml").write_bytes((directory / "common.yaml").read_bytes())

    expected = read_config(source)
    actual = read_config(copied)

    assert actual == expected
    assert actual["agent"] == backend
    assert ("workflow" in actual) == (backend == "apollo")
    assert actual["settings"]["rounds"] == 10
    assert "frozen snapshot of main.py" in actual["prompts"]["file_submission"]
