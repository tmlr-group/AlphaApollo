from __future__ import annotations

import copy
from pathlib import Path

import pytest

from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.workflows import resources as workflow_resources
from alphaapollo.workflows import run as workflow_run
from alphaapollo.workflows.config import (
    compose_config_mapping,
    load_run_config,
    parse_run_config,
    read_config_mapping,
)

_ROOT = Path(__file__).resolve().parents[2]


def _example(name: str):
    return load_run_config(_ROOT / "examples" / "aime" / "configs" / name)


def test_aime26_examples_fit_their_turn_budget_without_a_thinking_trace() -> None:
    """`max_tokens` is bounded by the turn budget, not by the prompt.

    Every turn's output is retained in the next turn's prompt, so one problem
    costs `prompt + max_turns * max_tokens` and the server rejects the request
    that would exceed `max_model_len`. At 65536 with `max_turns: 4` the ceiling
    is about 15,800 whatever the prompt is, which is why 60000 could never have
    worked. Thinking is off for the same budget: a trace is retained too.
    """

    for name in ("vanilla", "tool", "cli"):
        raw = compose_config_mapping(
            _ROOT / "examples" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        solver = raw["runtimes"]["solver"]["options"]
        assert solver["sampling"]["max_tokens"] * solver["max_turns"] < 65536
        for runtime in raw["runtimes"].values():
            sampling = runtime["options"]["sampling"]
            assert sampling["max_tokens"] == 12000
            assert (
                sampling["provider_options"]["extra_body"]["chat_template_kwargs"][
                    "enable_thinking"
                ]
                is False
            )


def test_aime26_examples_name_a_model_instead_of_the_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The packaged default is `served-model`, which a real server 404s.

    Every cell then fails and the report reads as a score of zero, so the
    shipped examples must name a model themselves -- through the same env-var
    indirection as base_url, so a different deployment overrides it without
    editing the file.
    """

    for name in ("vanilla", "tool", "cli"):
        raw = compose_config_mapping(
            _ROOT / "examples" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        for runtime in raw["runtimes"].values():
            assert runtime["options"]["model"] == "qwen3.5-27b"

    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "other-model")
    raw = compose_config_mapping(_ROOT / "examples" / "aime" / "configs" / "aime26_vanilla.yaml")
    assert raw["runtimes"]["solver"]["options"]["model"] == "other-model"
    assert raw["runtimes"]["verifier_runtime"]["options"]["model"] == "other-model"


def test_aime26_variants_override_the_general_base_directly() -> None:
    config_dir = _ROOT / "examples" / "aime" / "configs"
    raw = {
        name: read_config_mapping(config_dir / f"aime26_{name}.yaml")
        for name in ("vanilla", "tool", "cli")
    }

    common = {"defaults", "dataset", "runtimes", "scoring", "output"}
    assert set(raw["vanilla"]) == common
    assert set(raw["tool"]) == common | {"environment"}
    assert set(raw["cli"]) == common
    assert all(value["defaults"] == ["workflow", "_self_"] for value in raw.values())
    assert list(config_dir.glob("*/*.yaml")) == []


def test_cli_override_applies_after_hydra_composition() -> None:
    config_dir = _ROOT / "examples" / "aime" / "configs"
    raw = compose_config_mapping(config_dir / "aime26_tool.yaml")

    workflow_run._apply_override(raw, "runtimes.solver.options.model=override-model")
    config = parse_run_config(raw, base_dir=config_dir)

    assert config.runtimes["solver"].options["model"] == "override-model"


def test_cli_example_resolves_bash_schema_and_task_grant() -> None:
    config = _example("aime26_cli.yaml")

    verifier_specs = workflow_resources._validate_composition_config(config)
    schemas = workflow_resources._runtime_tool_schemas(config, verifier_specs, "solver")
    workflow = workflow_resources._effective_workflow_config(config, verifier_specs)
    solver_roles = [role for role in workflow.roles if role.target == "solver"]
    verifier_roles = [role for role in workflow.roles if role.target == "verifier"]
    environment = workflow_resources._environment_factory(config.environment)(
        AgentTask("tool", "system", "problem", tools=solver_roles[0].tools)
    )

    assert [schema["function"]["name"] for schema in schemas] == ["bash"]
    assert solver_roles and all(role.tools == ("bash",) for role in solver_roles)
    assert verifier_roles and all(role.tools == () for role in verifier_roles)
    assert environment._environment._tool_bridge._allowed_tool_ids == frozenset({"bash"})
    environment.close()


def test_tool_example_enables_only_python_code_compatibility() -> None:
    config = _example("aime26_tool.yaml")

    verifier_specs = workflow_resources._validate_composition_config(config)
    schemas = workflow_resources._runtime_tool_schemas(config, verifier_specs, "solver")
    environment = workflow_resources._environment_factory(config.environment)(
        AgentTask("cli", "system", "problem")
    )

    assert schemas == ()
    assert environment._environment._tool_bridge._allowed_tool_ids == frozenset({"python"})
    environment.close()


def test_aime26_variants_share_the_same_workflow_topology_and_prompts() -> None:
    configs = [_example(f"aime26_{name}.yaml") for name in ("vanilla", "tool", "cli")]
    baseline = configs[0].workflow

    for config in configs[1:]:
        assert config.workflow == baseline


def test_aime26_run_configs_differ_only_in_tool_settings_and_output_path() -> None:
    raw_by_name = {
        name: compose_config_mapping(
            _ROOT / "examples" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        for name in ("vanilla", "tool", "cli")
    }

    assert raw_by_name["vanilla"]["environment"]["options"]["enable_python_code"] is False
    assert raw_by_name["tool"]["environment"]["options"]["enable_python_code"] is True
    assert raw_by_name["cli"]["runtimes"]["solver"]["options"]["tools"] == ["bash"]
    assert raw_by_name["cli"]["runtimes"]["solver"]["options"]["sampling"]["tool_choice"] == "auto"

    normalized = []
    for raw in raw_by_name.values():
        value = copy.deepcopy(raw)
        value["output"]["directory"] = "<variant-output>"
        value["runtimes"]["solver"]["options"].pop("tools", None)
        value["runtimes"]["solver"]["options"]["sampling"].pop("tool_choice", None)
        value["environment"]["options"]["enable_python_code"] = False
        normalized.append(value)

    assert normalized[1:] == normalized[:-1]


def test_tool_launchers_use_the_canonical_workflow_entrypoint() -> None:
    """Every launcher prepares the same build and runs the same entry point.

    The prepared build, the repository root, and the local-endpoint proxy
    handling live in one sourced prelude rather than in three copies, so this
    asserts each launcher reaches them through it.
    """

    prelude = _ROOT / "examples" / "aime" / "_aime26_common.sh"
    assert "python -m alphaapollo.data_preprocess.prepare_aime" in prelude.read_text(
        encoding="utf-8"
    )
    for name in (
        "run_aime26_vanilla.sh",
        "run_aime26_tool.sh",
        "run_aime26_cli.sh",
    ):
        script = (_ROOT / "examples" / "aime" / name).read_text(encoding="utf-8")
        assert "_aime26_common.sh" in script
        assert "python -m alphaapollo.workflows.main" in script
