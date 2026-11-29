"""Shared package groups and local recipe names resolve independently."""

from pathlib import Path

from alphaapollo.workflows.config import compose_config_mapping, load_run_config

REPOSITORY_ROOT = Path(__file__).parents[4]


def test_local_workflow_inheritance_keeps_its_own_execution_policy() -> None:
    recipe = REPOSITORY_ROOT / "examples/basic/local_inference/readonly_stream.yaml"

    config = load_run_config(recipe)

    assert config.workflow.name == "local_readonly"
    assert config.verifiers == {}
    assert config.runtimes["solver"].options["model"] == "qwen2.5-0.5b-instruct"


def test_shared_root_binds_operator_overrides_to_top_level_fields(tmp_path: Path) -> None:
    recipe = tmp_path / "run.yaml"
    recipe.write_text(
        """\
defaults:
  - /shared/workflow
  - override /shared/preset@workflow: vanilla_ensemble
  - _self_
dataset:
  path: questions.jsonl
runtimes:
  solver:
    options:
      model: operator-model
output:
  directory: results
""",
        encoding="utf-8",
    )

    raw = compose_config_mapping(recipe)
    config = load_run_config(recipe)

    assert "shared" not in raw
    assert config.workflow.name == "vanilla_ensemble"
    assert config.runtimes["solver"].options["model"] == "operator-model"
    assert set(config.runtimes) == {"solver", "verifier_runtime"}
    assert config.dataset.path == tmp_path / "questions.jsonl"
    assert config.output.directory == tmp_path / "results"
