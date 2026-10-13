# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Robotics-only opt-in for evidence-checked Agent stop reviews.

Shared composition still owns AgentVerifier validation and construction. Strip
only this application's stop_review option before delegating to that contract;
ordinary verifier meanings (for example plan approval) remain untouched.
"""

from dataclasses import replace

from alphaapollo.workflows._resources import runtime as runtime_resources
from alphaapollo.workflows._resources import verifier as verifier_resources
from alphaapollo.workflows.config import ConfigError, ResourceConfig


def agent_resource(resource: ResourceConfig) -> ResourceConfig:
    """Validate the local option and return the shared verifier resource."""
    if "stop_review" not in resource.options:
        return resource
    if resource.type != "agent":
        raise ConfigError("stop_review is supported only for an agent verifier")
    if type(resource.options["stop_review"]) is not bool:
        raise ConfigError("verifier.options.stop_review must be a boolean")
    return replace(
        resource,
        options={key: value for key, value in resource.options.items() if key != "stop_review"},
    )


def resolve_verifier_specs(config):
    """Resolve all shared bindings and reject unsafe stop reviewers before acquisition."""
    normalized = replace(
        config,
        verifiers={name: agent_resource(resource) for name, resource in config.verifiers.items()},
    )
    for name, resource in normalized.verifiers.items():
        verifier_resources._validate_verifier_resource(name, resource, normalized)
    specs = verifier_resources._resolve_verifier_specs(normalized)
    effective = runtime_resources._effective_workflow_config(normalized, specs)
    roles = {role.id: role for role in effective.roles}
    for name, resource in config.verifiers.items():
        if not resource.options.get("stop_review", False):
            continue
        spec = specs.get(name)
        if spec is None:
            raise ConfigError("stop_review requires a referenced agent verifier")
        if spec.config.output_format != "json":
            raise ConfigError("stop_review requires JSON output with details.stop_reason")
        if roles[spec.role.id].tools:
            raise ConfigError("stop_review requires no role or runtime tool grants")
    return specs
