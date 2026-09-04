"""Configuration and registration tests for the unified Math entry point."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.runtime.external_agent_runtime import workflow_workspace_path
from alphaapollo.reasoning.verification import (
    Verifier,
    available_custom_verifiers,
    create_custom_verifier,
)
from alphaapollo.workflows.resources import validate_composition_config
from examples.math.main import TASKS, _display_path, _require_direct_tool_use, configured_run
from examples.math.registry import MATH_VERIFIERS, register_math_verifiers
from examples.math.verifier_support import (
    FeedbackVerifierConfig,
    candidate_process_environment,
)


def test_every_math_verifier_is_explicitly_registered() -> None:
    register_math_verifiers()

    assert set(MATH_VERIFIERS) <= set(available_custom_verifiers())


@pytest.mark.parametrize("task_name", tuple(TASKS))
def test_full_math_run_configs_use_native_reused_workspaces_and_custom_verifiers(
    tmp_path: Path,
    task_name: str,
) -> None:
    register_math_verifiers()
    task = TASKS[task_name]
    run_root = tmp_path / task_name
    config = configured_run(
        task,
        run_root=run_root,
        model=None,
        agent_timeout_s=30.0,
        verifier_timeout_s=15.0,
        keep_workspaces=False,
    )

    validate_composition_config(config)
    runtime = config.runtimes["solver"]
    assert runtime.type == "external"
    assert runtime.options["reuse_workspace"] is True
    assert runtime.options["keep_workspaces"] is False
    verifier = config.verifiers[task.verifier_key]
    assert verifier.type == "custom"
    custom_config = verifier.options["config"]
    assert custom_config["workspace"] == str(
        workflow_workspace_path(
            run_root / "workspaces",
            workflow_name=config.workflow.name,
            input_id=task.input_id,
            branch_index=0,
        )
    )
    assert custom_config["round_budget"] in {8, 10, 12}
    assert custom_config["timeout_s"] == 15.0
    assert config.output.directory == run_root / "apollo"
    granted_tools = {tool_id for role in config.workflow.roles for tool_id in role.tools}
    if task.required_tool is None:
        assert not granted_tools
    else:
        assert granted_tools == {task.required_tool}
        assert config.environment.type == "none"


def test_display_path_accepts_publish_targets_outside_the_repository(tmp_path: Path) -> None:
    target = tmp_path / "run-data.js"

    assert _display_path(target) == str(target)


def test_cgal_demo_pins_sol_high_and_solver_owned_tool_execution(tmp_path: Path) -> None:
    config = configured_run(
        TASKS["cgal-remeshing"],
        run_root=tmp_path / "cgal-remeshing",
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    runtime = config.runtimes["solver"]

    assert runtime.options["model"] == "gpt-5.6-sol"
    assert runtime.options["session"]["model"] == "gpt-5.6-sol"
    assert runtime.options["session"]["sandbox"] == "workspace-write"
    assert runtime.options["session"]["eventless_error_retries"] == 2
    assert runtime.options["session"]["config_overrides"] == ('model_reasoning_effort="high"',)
    assert config.workflow.roles[0].tools == ("cgal_surface_remesh",)


def test_command_line_model_override_replaces_the_cgal_default(tmp_path: Path) -> None:
    config = configured_run(
        TASKS["cgal-remeshing"],
        run_root=tmp_path / "cgal-remeshing",
        model="gpt-5.5",
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )

    assert config.runtimes["solver"].options["model"] == "gpt-5.5"
    assert config.runtimes["solver"].options["session"]["model"] == "gpt-5.5"


def test_required_math_tool_must_appear_in_every_agent_invocation() -> None:
    def result(*names: str) -> SimpleNamespace:
        calls = [SimpleNamespace(name=name) for name in names]
        response = SimpleNamespace(tool_calls=calls)
        return SimpleNamespace(turns=[SimpleNamespace(generation_response=response)])

    assert (
        _require_direct_tool_use(
            (result("alphaapollo.matlab_execute"), result("matlab_execute")),
            "matlab_execute",
        )
        == 2
    )
    with pytest.raises(RuntimeError, match=r"missing from calls \[2\]"):
        _require_direct_tool_use(
            (result("alphaapollo.matlab_execute"), result("shell")),
            "matlab_execute",
        )


@pytest.mark.parametrize(
    ("task_name", "scaffold", "version"),
    (
        ("steiner", "optimizer.py", "round-00-scaffold.py"),
        ("robot-routing", "planner.py", "round-00-scaffold.py"),
        ("non-obtuse-mesh", "optimizer.py", "round-00-scaffold.py"),
        ("jobshop", "scheduler.py", "round-00-scaffold.py"),
        ("cgal-remeshing", "strategy.json", "round-00-scaffold.json"),
        ("matlab-topology", "strategy.json", "round-00-scaffold.json"),
        ("sage-spectral", "strategy.json", "round-00-scaffold.json"),
    ),
)
def test_every_math_factory_initializes_its_isolated_workspace(
    tmp_path: Path,
    task_name: str,
    scaffold: str,
    version: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    register_math_verifiers()
    task = TASKS[task_name]
    config = configured_run(
        task,
        run_root=tmp_path / task_name,
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    resource = config.verifiers[task.verifier_key]
    options = resource.options
    custom_config = options["config"]

    if task_name == "matlab-topology":
        from examples.math.matlab_topology import verifier as matlab_verifier

        class FakeMatlabEvaluator:
            def __init__(self, _workspace: Path, *, timeout_s: float) -> None:
                assert timeout_s > 0

            def evaluate(
                self, candidate: dict[str, object]
            ) -> tuple[dict[str, object], dict[str, str]]:
                problem = candidate["problem"]
                assert isinstance(problem, dict)
                volume = float(problem["volume_fraction"])
                return (
                    {
                        "compliance": 100.0,
                        "load_compliances": [34.0, 33.0, 33.0],
                        "max_displacement": 0.2,
                        "volume_fraction": volume,
                        "gray_fraction": 1.0,
                    },
                    {"source": "test", "revision": "test"},
                )

            def close(self) -> None:
                return None

        monkeypatch.setattr(
            matlab_verifier,
            "MatlabTopologyEvaluator",
            FakeMatlabEvaluator,
        )

    verifier = create_custom_verifier(options["name"], custom_config)
    assert isinstance(verifier, Verifier)
    assert (Path(custom_config["workspace"]) / scaffold).is_file()
    assert (Path(custom_config["algorithm_versions"]) / version).is_file()


def test_math_verifier_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        FeedbackVerifierConfig.from_mapping(
            {
                "suite": "suite.json",
                "workspace": "workspace",
                "algorithm_versions": "versions",
                "round_budget": 1,
                "timeout_s": 1,
                "unexpected": True,
            }
        )


def test_candidate_environment_does_not_forward_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXAMPLE_API_KEY", "secret")

    environment = candidate_process_environment(tmp_path)

    assert "EXAMPLE_API_KEY" not in environment
    assert environment["PWD"] == str(tmp_path)
    assert environment["PYTHONHASHSEED"] == "0"


def test_math_factory_refuses_to_overwrite_an_existing_run_workspace(tmp_path: Path) -> None:
    register_math_verifiers()
    task = TASKS["jobshop"]
    config = configured_run(
        task,
        run_root=tmp_path / task.name,
        model=None,
        agent_timeout_s=None,
        verifier_timeout_s=None,
        keep_workspaces=False,
    )
    options = config.verifiers[task.verifier_key].options

    create_custom_verifier(options["name"], options["config"])
    with pytest.raises(FileExistsError):
        create_custom_verifier(options["name"], options["config"])
