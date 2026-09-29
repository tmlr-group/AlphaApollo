"""Public Robotics compatibility, resource ownership, import boundaries, and source identity."""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from alphaapollo.workflows import records, resources, robotics
from alphaapollo.workflows._resources import lifecycle
from alphaapollo.workflows._robotics import (
    deployment,
    ensemble,
    run,
)
from alphaapollo.workflows._robotics import (
    resources as robot_resources,
)
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.common.test_import_boundaries import _imports
from tests.workflows.test_robotics_resources import _raw_config
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOWS_ROOT = _PROJECT_ROOT / "alphaapollo" / "workflows"


def test_public_robotics_planning_api_uses_the_internal_implementation() -> None:
    assert robotics.build_robotics_episode_plan is run.build_robotics_episode_plan


def test_public_robotics_readback_api_uses_the_internal_implementation() -> None:
    assert robotics.EpisodeReadback is records.EpisodeReadback
    assert robotics.read_episode is records.read_episode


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
    assert not any(
        name.startswith("alphaapollo.workflows._robotics") for name in _imports(package_init)
    )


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
    [
        "report",
        "_robotics.ensemble",
        "_robotics.workflow",
        "robotics",
    ],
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


def test_public_resource_classes_keep_their_canonical_identity() -> None:
    assert resources.ExecutionResources is lifecycle.ExecutionResources
    assert resources.RobotEvaluationResources is robot_resources.RobotEvaluationResources


def test_execution_resources_preserves_positional_arguments() -> None:
    workflow = object()
    runtimes = {"agent": object()}
    verifiers = {"judge": object()}
    owned = (object(),)
    legacy = resources.ExecutionResources(workflow, runtimes, verifiers, owned, True)

    assert legacy.workflow is workflow
    assert legacy.runtimes is runtimes
    assert legacy.verifiers is verifiers
    assert legacy._owned is owned
    assert legacy._closed is True
    assert legacy.environment_factory is None
    assert [field.name for field in fields(resources.ExecutionResources)] == [
        "workflow",
        "runtimes",
        "verifiers",
        "_owned",
        "_closed",
        "environment_factory",
    ]

    factory = object()
    extended = resources.ExecutionResources(workflow, runtimes, verifiers, owned, False, factory)
    assert extended.environment_factory is factory
    assert extended._closed is False


def test_robot_evaluation_resources_preserves_positional_arguments() -> None:
    driver = object()
    method = {"driver": "fake"}
    adapter_identity = {"type": "fake"}
    deployment_identity = {"type": "none"}
    backend_identity = {"type": "fake"}
    factory = object()
    owned = [driver]
    owner = resources.RobotEvaluationResources(
        driver,
        method,
        adapter_identity,
        deployment_identity,
        backend_identity,
        False,
        factory,
        owned,
    )

    assert owner.evaluation_method is driver
    assert owner.method is method
    assert owner.adapter_identity is adapter_identity
    assert owner.deployment_identity is deployment_identity
    assert owner.backend_identity is backend_identity
    assert owner.checkpoint_identity_verified is False
    assert owner._backend_factory is factory
    assert owner._owned is owned
    assert owner._backend is None
    assert owner.fatal_error is None
    assert owner._closed is False


@pytest.mark.parametrize("module", ["runtime", "verifier", "environment", "lifecycle"])
def test_shared_resources_do_not_import_robotics_or_the_public_composer(module: str) -> None:
    forbidden = ("alphaapollo.workflows.resources", "alphaapollo.workflows._robotics")
    imports = _imports(_WORKFLOWS_ROOT / "_resources" / f"{module}.py")
    assert not [
        name
        for name in imports
        if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
    ]


@pytest.mark.parametrize(
    "module", ["resources", "methods", "environment", "backends", "providers", "deployment"]
)
def test_robotics_resource_implementations_do_not_import_the_public_composer(module: str) -> None:
    prefix = "alphaapollo.workflows.resources"
    imports = _imports(_WORKFLOWS_ROOT / "_robotics" / f"{module}.py")
    assert not [name for name in imports if name == prefix or name.startswith(prefix + ".")]


def _unexpected_acquisition(*_args: object, **_kwargs: object) -> None:
    pytest.fail("public composition must reject invalid configuration before acquiring resources")


def test_public_evaluation_constructor_validates_before_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _raw_config(tmp_path)
    raw["environment"]["options"]["camera_height"] = 128
    config = parse_run_config(raw)
    monkeypatch.setattr(
        robot_resources, "compose_robotics_evaluation_resources", _unexpected_acquisition
    )

    with pytest.raises(ConfigError, match="Profile is the only authority"):
        resources.compose_robotics_evaluation_resources(config)


@pytest.mark.parametrize("replica", [None, -1, 2, True, "0"])
def test_public_replica_guard_precedes_validation_and_acquisition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replica: object
) -> None:
    raw = _workflow_raw_config(tmp_path)
    raw["workflow"]["ensemble"] = {"replicas": 2, "strategy": "first"}
    config = parse_run_config(raw)
    monkeypatch.setattr(resources, "_validate_composition_config", _unexpected_acquisition)
    monkeypatch.setattr(
        robot_resources, "compose_robotics_evaluation_resources", _unexpected_acquisition
    )

    message = (
        "compose one Robotics ensemble replica" if replica is None else "workflow_replica_index"
    )
    with pytest.raises(ConfigError, match=message):
        resources.compose_robotics_evaluation_resources(config, workflow_replica_index=replica)


def test_managed_openpi_identity_hashes_the_existing_service_files() -> None:
    service_root = _PROJECT_ROOT / "alphaapollo/common/generation/vla/serving/openpi"
    assert deployment._OPENPI_SERVICE_ROOT == service_root
    expected = {}
    for key, path, filename in (
        ("launcher_content_sha256", deployment._MANAGED_OPENPI_LAUNCHER, "serve_openpi_server.sh"),
        ("runtime_content_sha256", deployment._MANAGED_OPENPI_RUNTIME, "_openpi_runtime.sh"),
        ("server_content_sha256", deployment._MANAGED_OPENPI_SERVER, "openpi_policy_server.py"),
    ):
        assert path == service_root / filename
        assert path.is_file()
        expected[key] = hashlib.sha256(path.read_bytes()).hexdigest()

    assert deployment._managed_openpi_code_identity() == expected
