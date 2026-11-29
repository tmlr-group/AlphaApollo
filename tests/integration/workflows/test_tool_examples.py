from __future__ import annotations

import copy
from pathlib import Path

import pytest

import alphaapollo.workflows.setup.composition as workflow_resources
import alphaapollo.workflows.setup.runtime as runtime_resources
from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.workflows import run as workflow_run
from alphaapollo.workflows.config import (
    compose_config_mapping,
    load_run_config,
    parse_run_config,
    read_config_mapping,
)

_ROOT = Path(__file__).resolve().parents[3]


def _example(name: str):
    return load_run_config(_ROOT / "examples" / "math" / "aime" / "configs" / name)


def test_aime26_examples_fit_their_turn_budget_without_a_thinking_trace() -> None:
    """`max_tokens` is bounded by the turn budget, not by the prompt.

    Every turn's output is retained in the next turn's prompt, so one role-step
    episode costs `base_prompt + max_turns * max_tokens + retained tool results`
    and the server rejects the request that would exceed `max_model_len`.
    Thinking is off for the same budget: a trace is retained too.

    This asserts the terms each config owns and that all three arms hold the same
    values, so the arms stay comparable. The full bound -- including the retained
    tool results, which the Environment now caps per stream -- is pinned by
    `tests/unit/common/environment/test_budget_context_bound.py`, which is the one
    place the whole sum is checked against 65,536.

    Solver and verifier hold different ceilings on purpose: the verifier runs a
    single turn, so the turn budget never squeezes it and cutting it would only
    truncate the one role measured to run away.
    """

    for name in ("vanilla", "tool", "cli"):
        raw = compose_config_mapping(
            _ROOT / "examples" / "math" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        solver = raw["runtimes"]["solver"]["options"]
        assert solver["sampling"]["max_tokens"] * solver["max_turns"] < 65536
        assert solver["sampling"]["max_tokens"] == 6000
        assert raw["runtimes"]["verifier_runtime"]["options"]["sampling"]["max_tokens"] == 12000
        for runtime in raw["runtimes"].values():
            sampling = runtime["options"]["sampling"]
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
            _ROOT / "examples" / "math" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        for runtime in raw["runtimes"].values():
            assert runtime["options"]["model"] == "qwen3.5-27b"

    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "other-model")
    raw = compose_config_mapping(
        _ROOT / "examples" / "math" / "aime" / "configs" / "aime26_vanilla.yaml"
    )
    assert raw["runtimes"]["solver"]["options"]["model"] == "other-model"
    assert raw["runtimes"]["verifier_runtime"]["options"]["model"] == "other-model"


def test_aime26_examples_read_the_endpoint_key_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An authenticated endpoint needs a key without putting it on the command line.

    `--set` overrides are not interpolated, so a key can only reach these recipes
    through the same env indirection as base_url and model.
    """

    monkeypatch.delenv("ALPHAAPOLLO_API_KEY", raising=False)
    for name in ("vanilla", "tool", "cli"):
        raw = compose_config_mapping(
            _ROOT / "examples" / "math" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        for runtime in raw["runtimes"].values():
            assert runtime["options"]["backend"]["options"]["api_key"] == "EMPTY"

    monkeypatch.setenv("ALPHAAPOLLO_API_KEY", "test-key")
    for name in ("vanilla", "tool", "cli"):
        raw = compose_config_mapping(
            _ROOT / "examples" / "math" / "aime" / "configs" / f"aime26_{name}.yaml"
        )
        for runtime in raw["runtimes"].values():
            assert runtime["options"]["backend"]["options"]["api_key"] == "test-key"


def test_aime26_variants_override_the_general_base_directly() -> None:
    config_dir = _ROOT / "examples" / "math" / "aime" / "configs"
    raw = {
        name: read_config_mapping(config_dir / f"aime26_{name}.yaml")
        for name in ("vanilla", "tool", "cli")
    }

    common = {"defaults", "dataset", "runtimes", "scoring", "output"}
    assert set(raw["vanilla"]) == common
    assert set(raw["tool"]) == common | {"environment"}
    assert set(raw["cli"]) == common
    # A tool arm selects the preset whose role prompts state the tool it grants.
    # Vanilla keeps the packaged default, which is what makes it the baseline.
    assert raw["vanilla"]["defaults"] == ["/shared/workflow", "_self_"]
    assert raw["tool"]["defaults"] == [
        "/shared/workflow",
        {"override /shared/preset@workflow": "python_code_reasoning"},
        "_self_",
    ]
    assert raw["cli"]["defaults"] == [
        "/shared/workflow",
        {"override /shared/preset@workflow": "bash_reasoning"},
        "_self_",
    ]
    assert list(config_dir.glob("*/*.yaml")) == []


def test_aime26_examples_score_against_the_build_they_read() -> None:
    """The private gold root must be the prepared build the public rows come from.

    `_aime26_common.sh` prepares `aime2026_30` under the repository's `data/`.
    A `scoring.dataset_root` one level short resolved to `examples/data`, so
    every documented AIME run stopped before its first cell.
    """

    prepared = _ROOT / "data"
    for name in ("vanilla", "tool", "cli"):
        config = _example(f"aime26_{name}.yaml")
        assert config.scoring is not None
        assert config.scoring.dataset_root == prepared
        build = prepared / config.scoring.source_id / config.scoring.version
        assert Path(config.dataset.path).is_relative_to(build)


def test_cli_override_applies_after_hydra_composition() -> None:
    config_dir = _ROOT / "examples" / "math" / "aime" / "configs"
    raw = compose_config_mapping(config_dir / "aime26_tool.yaml")

    workflow_run._apply_override(raw, "runtimes.solver.options.model=override-model")
    config = parse_run_config(raw, base_dir=config_dir)

    assert config.runtimes["solver"].options["model"] == "override-model"


def test_cli_example_resolves_bash_schema_and_task_grant() -> None:
    config = _example("aime26_cli.yaml")

    verifier_specs = workflow_resources._validate_composition_config(config)
    schemas = workflow_resources._runtime_tool_schemas(config, verifier_specs, "solver")
    workflow = runtime_resources._effective_workflow_config(config, verifier_specs)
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


def test_aime26_variants_share_one_topology_and_differ_only_in_tool_prompts() -> None:
    """One topology, three prompt sets: the arms differ by the tool text alone.

    The three used to share their prompts outright, which is what made the tool
    arms measure the no-tool condition: a solver handed `bash` was never told.
    Vanilla still resolves the packaged `roles.*`, so its numbers stay
    comparable with every run recorded before the tool arms were told.
    """

    configs = {name: _example(f"aime26_{name}.yaml") for name in ("vanilla", "tool", "cli")}
    baseline = configs["vanilla"].workflow

    for name, config in configs.items():
        workflow = config.workflow
        assert workflow.steps == baseline.steps, name
        assert workflow.transitions == baseline.transitions, name
        assert workflow.entry_step == baseline.entry_step, name
        assert [(role.id, role.target) for role in workflow.roles] == [
            (role.id, role.target) for role in baseline.roles
        ], name

    prompts = {
        name: {role.id: role.system_prompt for role in config.workflow.roles}
        for name, config in configs.items()
    }
    solver_ids = [role.id for role in baseline.roles if role.target == "solver"]
    assert solver_ids == ["problem_analyst", "proposer", "reviser", "finalizer"]
    for role_id in solver_ids:
        assert "`bash` tool" in prompts["cli"][role_id]
        assert "<python_code>" in prompts["tool"][role_id]
        assert prompts["vanilla"][role_id] not in (
            prompts["cli"][role_id],
            prompts["tool"][role_id],
        )
    # The verifier holds no grant on either arm, so all three share one prompt.
    assert len({prompts[name]["verifier"] for name in prompts}) == 1


def test_aime26_run_configs_differ_only_in_tool_settings_prompts_and_output_path() -> None:
    raw_by_name = {
        name: compose_config_mapping(
            _ROOT / "examples" / "math" / "aime" / "configs" / f"aime26_{name}.yaml"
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
        # The composed preset is the arm's role prompts; that they differ by the
        # tool text and nothing else is pinned above, not repeated here.
        value.pop("workflow")
        normalized.append(value)

    assert normalized[1:] == normalized[:-1]


def test_tool_launchers_use_the_canonical_workflow_entrypoint() -> None:
    """Every launcher prepares the same build and runs the same entry point.

    The prepared build, the repository root, and the local-endpoint proxy
    handling live in one sourced prelude rather than in three copies, so this
    asserts each launcher reaches them through it.
    """

    prelude = _ROOT / "examples" / "math" / "aime" / "_aime26_common.sh"
    assert "python -m alphacore_cli.evaluation.data_prepare_aime" in prelude.read_text(
        encoding="utf-8"
    )
    for name in (
        "run_aime26_vanilla.sh",
        "run_aime26_tool.sh",
        "run_aime26_cli.sh",
    ):
        script = (_ROOT / "examples" / "math" / "aime" / name).read_text(encoding="utf-8")
        assert "_aime26_common.sh" in script
        assert "python -m alphaapollo.workflows.main" in script
