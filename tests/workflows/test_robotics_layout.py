"""Public imports, execution routing, and source identity after the Robotics split."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from alphaapollo.workflows import robotics, robotics_ensemble, robotics_workflow
from alphaapollo.workflows._robotics import ensemble, run, workflow
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


def test_public_robotics_imports_keep_one_implementation_identity() -> None:
    assert robotics.build_robotics_episode_plan is run.build_robotics_episode_plan
    assert robotics_workflow.RoboticsWorkflowRuntime is workflow.RoboticsWorkflowRuntime
    assert robotics_ensemble.run_robotics_ensemble is ensemble.run_robotics_ensemble
    assert (
        robotics_ensemble.format_robotics_ensemble_report
        is ensemble.format_robotics_ensemble_report
    )


@pytest.mark.parametrize("use_ensemble", [False, True])
def test_public_entry_validates_before_routing_once(tmp_path, monkeypatch, use_ensemble) -> None:
    raw = _workflow_raw_config(tmp_path)
    if use_ensemble:
        raw["workflow"]["ensemble"] = {"replicas": 3, "strategy": "first"}
    config = parse_run_config(raw)
    inputs = []
    calls = []

    def validate(received):
        assert received is config
        calls.append("validate")

    def execute(received, **kwargs):
        assert calls == ["validate"]
        assert received is config
        assert kwargs == {"inputs": inputs, "workdir": tmp_path, "resume": False}
        calls.append("run")
        return {"status": "COMPLETE"}

    def wrong_route(*args, **kwargs):
        pytest.fail("the other Robotics execution route must not be invoked")

    monkeypatch.setattr(robotics, "validate_composition_config", validate)
    monkeypatch.setattr(
        run, "_run_robotics_evaluation_replica", wrong_route if use_ensemble else execute
    )
    monkeypatch.setattr(ensemble, "run_robotics_ensemble", execute if use_ensemble else wrong_route)
    assert robotics.run_robotics_evaluation(
        config, inputs=inputs, workdir=tmp_path, resume=False
    ) == {"status": "COMPLETE"}
    assert calls == ["validate", "run"]

    def reject(received):
        raise ConfigError("invalid resource composition")

    monkeypatch.setattr(robotics, "validate_composition_config", reject)
    with pytest.raises(ConfigError, match="invalid resource composition"):
        robotics.run_robotics_evaluation(config)
    assert calls == ["validate", "run"]


def test_robotics_package_initialization_does_not_import_implementation() -> None:
    package_init = Path(run.__file__).with_name("__init__.py")
    body = ast.parse(package_init.read_text()).body
    assert len(body) == 1 and isinstance(body[0], ast.Expr)
    assert isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str)


@pytest.mark.parametrize("module", [run, ensemble])
def test_internal_orchestration_does_not_call_back_to_public_entry(module) -> None:
    source = ast.parse(Path(module.__file__).read_text())
    for node in ast.walk(source):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "alphaapollo.workflows.robotics"
            if module is run:
                assert node.module != "alphaapollo.workflows._robotics.ensemble"


@pytest.mark.parametrize(
    "first",
    ["report", "_robotics.ensemble", "_robotics.workflow", "robotics"],
)
def test_report_and_orchestration_imports_do_not_cycle(first) -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"import alphaapollo.workflows.{first}; "
            "import alphaapollo.workflows.report; "
            "import alphaapollo.workflows._robotics.ensemble; "
            "import alphaapollo.workflows._robotics.workflow; "
            "import alphaapollo.workflows.robotics",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_source_identity_still_covers_the_entire_installed_package(tmp_path, monkeypatch) -> None:
    package = tmp_path / "alphaapollo"
    entry = package / "workflows/_robotics/run.py"
    entry.parent.mkdir(parents=True)
    entry.write_text("# moved run implementation\n")
    monkeypatch.setattr(run, "__file__", str(entry))
    paths = [
        "common/execution/robotics/backends/libero.py",
        "reasoning/robotics/controller.py",
        "configs/evaluation/profile.yaml",
        "workflows/config.py",
        "workflows/resources.py",
        "workflows/robotics.py",
        "workflows/memory/episode.py",
        *(
            f"workflows/_resources/{name}.py"
            for name in ("runtime", "verifier", "environment", "lifecycle")
        ),
        *(
            f"workflows/_robotics/{name}.py"
            for name in (
                "run",
                "resources",
                "methods",
                "environment",
                "backends",
                "providers",
                "deployment",
                "workflow",
                "ensemble",
            )
        ),
    ]
    for relative in paths:
        before = run._robotics_source_digest()
        assert before is not None
        source = package / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(f"# source content for {relative}\n")
        assert run._robotics_source_digest() != before, relative

    before = run._robotics_source_digest()
    cache = entry.parent / "__pycache__/run.cpython-312.pyc"
    cache.parent.mkdir()
    cache.write_bytes(b"compiled code does not identify source")
    assert run._robotics_source_digest() == before


def test_evaluator_identity_resolves_git_from_the_repository_root(tmp_path, monkeypatch) -> None:
    entry = tmp_path / "alphaapollo/workflows/_robotics/run.py"
    monkeypatch.setattr(run, "__file__", str(entry))
    monkeypatch.setattr(run, "_robotics_source_digest", lambda: "a" * 64)
    commands = []

    def git(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        commands.append(command)
        output = "b" * 40 if command[1] == "rev-parse" else ""
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(run.subprocess, "run", git)
    assert run._robotics_evaluator_identity() == f"git:{'b' * 40}:clean:source:{'a' * 64}"
    assert len(commands) == 2
