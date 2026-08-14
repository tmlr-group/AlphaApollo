from __future__ import annotations

import importlib
from pathlib import Path

from alphaapollo.reasoning.runtime import AgentTask
from alphaapollo.workflows.config import load_run_config, read_config_mapping

_ROOT = Path(__file__).resolve().parents[2]
workflow_main = importlib.import_module("alphaapollo.workflows.main")


def _example(name: str):
    return load_run_config(_ROOT / "examples" / "workflows" / "configs" / name)


def test_aime26_examples_use_128k_thinking_generation() -> None:
    for name in ("vanilla", "tool", "cli"):
        raw = read_config_mapping(
            _ROOT / "examples" / "workflows" / "configs" / f"aime26_{name}.yaml"
        )
        for runtime in raw["runtimes"].values():
            sampling = runtime["options"]["sampling"]
            assert sampling["max_tokens"] == 131072
            assert (
                sampling["provider_options"]["extra_body"]["chat_template_kwargs"][
                    "enable_thinking"
                ]
                is True
            )


def test_native_tool_example_resolves_bash_schema_and_task_grant() -> None:
    config = _example("aime26_tool.yaml")

    verifier_specs = workflow_main._validate_composition_config(config)
    schemas = workflow_main._runtime_tool_schemas(config, verifier_specs, "solver")
    environment = workflow_main._environment_factory(config.environment)(
        AgentTask("tool", "system", "problem", tools=("bash",))
    )

    assert [schema["function"]["name"] for schema in schemas] == ["bash"]
    assert environment._environment._tool_bridge._allowed_tool_ids == frozenset({"bash"})
    environment.close()


def test_cli_example_enables_only_python_code_compatibility() -> None:
    config = _example("aime26_cli.yaml")

    verifier_specs = workflow_main._validate_composition_config(config)
    schemas = workflow_main._runtime_tool_schemas(config, verifier_specs, "solver")
    environment = workflow_main._environment_factory(config.environment)(
        AgentTask("cli", "system", "problem")
    )

    assert schemas == ()
    assert environment._environment._tool_bridge._allowed_tool_ids == frozenset({"python"})
    environment.close()


def test_tool_launchers_use_the_canonical_workflow_entrypoint() -> None:
    for name in (
        "run_aime26_vanilla.sh",
        "run_aime26_tool.sh",
        "run_aime26_cli.sh",
    ):
        script = (_ROOT / "examples" / "workflows" / name).read_text(encoding="utf-8")
        assert "python -m alphaapollo.data_preprocess" in script
        assert "build aime2026_30" in script
        assert "python -m alphaapollo.workflows.main" in script
