"""Public resource compatibility and the shared/Robotics composition boundary."""

from __future__ import annotations

import hashlib
from dataclasses import fields
from pathlib import Path

import pytest

from alphaapollo.workflows import resources
from alphaapollo.workflows._resources import lifecycle
from alphaapollo.workflows._robotics import deployment
from alphaapollo.workflows._robotics import resources as robot_resources
from alphaapollo.workflows.config import ConfigError, parse_run_config
from tests.common.test_import_boundaries import _imports
from tests.workflows.test_robotics_resources import _raw_config
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_WORKFLOWS_ROOT = _PROJECT_ROOT / "alphaapollo" / "workflows"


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
    service_root = _PROJECT_ROOT / "alphaapollo/common/generation/vla/serving/openpi_libero"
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
