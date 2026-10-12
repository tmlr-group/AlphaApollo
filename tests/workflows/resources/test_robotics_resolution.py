"""Validation and construction share resolved robotics configuration objects."""

from __future__ import annotations

import pytest

from alphaapollo.workflows._robotics import deployment, methods, resources
from alphaapollo.workflows._robotics.config import parse_robotics_run_config as parse_run_config
from tests.workflows.test_robotics_resources import (
    _agent_raw_config,
    _install_healthy_policy,
    _raw_config,
)
from tests.workflows.test_robotics_workflow_config import _workflow_raw_config


@pytest.mark.parametrize("kind", ["direct", "agent", "workflow", "agent_without_deployment"])
def test_composition_builds_from_the_specs_that_passed_validation(tmp_path, monkeypatch, kind):
    if kind == "direct":
        raw = _raw_config(tmp_path)
    elif kind == "workflow":
        raw = _workflow_raw_config(tmp_path)
    else:
        raw = _agent_raw_config(
            tmp_path,
            ["control_arm", "finish"]
            if kind == "agent_without_deployment"
            else ["vla_act", "finish"],
        )
    if kind == "agent_without_deployment":
        raw.pop("deployment")
    for runtime in raw["runtimes"].values():
        runtime["options"]["backend"] = {"type": "fake"}
    _install_healthy_policy(monkeypatch)
    method_specs, deployment_specs = [], []
    method_parser = (
        "_validate_robotics_workflow_options"
        if kind == "workflow"
        else "_validate_agent_method_options"
    )
    parse_method = getattr(methods, method_parser)
    parse_deployment = deployment._openpi_deployment_spec

    def resolve_method(*args, **kwargs):
        spec = parse_method(*args, **kwargs)
        method_specs.append(spec)
        return spec

    def resolve_deployment(*args, **kwargs):
        spec = parse_deployment(*args, **kwargs)
        deployment_specs.append(spec)
        return spec

    monkeypatch.setattr(methods, method_parser, resolve_method)
    monkeypatch.setattr(deployment, "_openpi_deployment_spec", resolve_deployment)
    build_method = methods._build_evaluation_method
    start_deployment = deployment._start_managed_openpi
    identify_deployment = deployment._resolved_openpi_identity

    def build(*args, **kwargs):
        if kind != "direct":
            assert len(method_specs) == 1, "composition reparsed a validated method"
            resolved = kwargs["method_spec"]
            assert (resolved if kind == "workflow" else resolved.single_agent) is method_specs[0]
        return build_method(*args, **kwargs)

    def start(spec):
        assert len(deployment_specs) == 1, "composition reparsed a validated deployment"
        assert spec is deployment_specs[0]
        return start_deployment(spec)

    def identity(policy, spec, managed):
        assert spec is deployment_specs[0]
        return identify_deployment(policy, spec, managed)

    monkeypatch.setattr(methods, "_build_evaluation_method", build)
    monkeypatch.setattr(deployment, "_start_managed_openpi", start)
    monkeypatch.setattr(deployment, "_resolved_openpi_identity", identity)
    with resources.compose_robotics_evaluation_resources(parse_run_config(raw)) as owned:
        assert owned.method["driver"] == ("direct" if kind == "direct" else "agent")
    assert len(method_specs) == (0 if kind == "direct" else 1)
    assert len(deployment_specs) == (0 if kind == "agent_without_deployment" else 1)
