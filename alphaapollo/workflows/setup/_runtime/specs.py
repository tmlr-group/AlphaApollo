# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resolved runtime specs, role/model consistency checks, and tool-grant resolution."""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypeVar

from alphaapollo.records._json import _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RoleConfig,
    RunConfig,
    WorkflowConfig,
    _non_empty_string,
)
from alphaapollo.workflows.setup import verifier as verifier_resources

_FACADE_MODULE_NAME = "alphaapollo.workflows.setup.runtime"
_T = TypeVar("_T")

_MATH_TOOL_AGENTS = ("codex", "claude_code", "pi")


def _facade_override(name: str, default: _T) -> _T:
    """Resolve an attribute via the facade module when loaded so test overrides apply."""

    facade = sys.modules.get(_FACADE_MODULE_NAME)
    return getattr(facade, name, default) if facade is not None else default


@dataclass(frozen=True, slots=True)
class _ResolvedRuntime:
    """Keep raw identity input separate from validated, effective execution options."""

    resource: ResourceConfig
    options: Mapping[str, Any]
    backend: ResourceConfig | None = None
    tool_ids: tuple[str, ...] = ()
    session_options: Mapping[str, Any] | None = None


def _external_agents() -> tuple[str, ...]:
    from alphaapollo.reasoning.agents.external import available_agents

    return available_agents()


def _uses_pi_configured_default(options: Mapping[str, Any]) -> bool:
    """Return whether an external Pi Runtime delegates identity selection to Pi."""

    session = options.get("session", {})
    return (
        options.get("agent") == "pi"
        and isinstance(session, Mapping)
        and session.get("configured_default") is True
    )


def _needed_runtime_keys(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> set[str]:
    roles = {role.id: role for role in config.workflow.roles}
    needed = {roles[step.role].target for step in config.workflow.steps if step.kind == "agent"}
    needed.update(spec.runtime_key for spec in verifier_specs.values() if spec is not None)
    return needed


def _validate_external_runtime_role_models(
    config: Any,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> None:
    """Reject explicit role/verifier models that conflict with an external Runtime.

    External runtimes fix their model at composition time (no per-task model
    switching). Omitting ``role.model`` inherits ``runtimes.<name>.options.model``;
    when both sides explicitly specify a model, they must match literally.
    """

    workflow = config.workflow
    if workflow is None:
        return
    role_kinds = {step.role: step.kind for step in workflow.steps}
    for role in workflow.roles:
        if role.model is None:
            continue
        kind = role_kinds[role.id]
        if kind == "agent":
            runtime_name = role.target
            verifier_name = None
        else:
            spec = verifier_specs.get(role.target)
            if spec is None:
                continue
            runtime_name = spec.runtime_key
            verifier_name = role.target
        resource = config.runtimes[runtime_name]
        if resource.type != "external":
            continue
        runtime_model = resource.options["model"]
        if role.model != runtime_model:
            if verifier_name is None:
                raise ConfigError(
                    f"workflow.roles.{role.id}.model ({role.model!r}) and "
                    f"runtimes.{runtime_name}.options.model ({runtime_model!r}) "
                    f"must match for external runtime {runtime_name!r}"
                )
            raise ConfigError(
                f"workflow.roles.{role.id}.model ({role.model!r}) for agent verifier "
                f"verifiers.{verifier_name} (options.runtime={runtime_name!r}) and "
                f"runtimes.{runtime_name}.options.model ({runtime_model!r}) "
                f"must match for external runtime {runtime_name!r}"
            )


def _runtime_tool_ids(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    runtime_name: str,
) -> tuple[str, ...]:
    """Return the ordered union of native tools granted through one Runtime."""

    roles = {role.id: role for role in config.workflow.roles}
    selected = list(_configured_runtime_tools(config.runtimes[runtime_name]))
    for step in config.workflow.steps:
        role = roles[step.role]
        if step.kind == "agent":
            effective_runtime = role.target
        else:
            spec = verifier_specs[role.target]
            effective_runtime = None if spec is None else spec.runtime_key
        if effective_runtime != runtime_name:
            continue
        role_tools = _expand_tool_ids(
            role.tools,
            where=f"role {role.id!r}.tools",
        )
        for tool_id in role_tools:
            if tool_id not in selected:
                selected.append(tool_id)
    return tuple(selected)


def _configured_runtime_tools(
    resource: ResourceConfig,
    *,
    where: str = "runtime",
) -> tuple[str, ...]:
    tools = _thaw_json(resource.options).get("tools", ())
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise ConfigError(f"{where}.options.tools must be a sequence of tool ids")
    normalized: list[str] = []
    for index, tool_id in enumerate(tools):
        _non_empty_string(tool_id, f"{where}.options.tools[{index}]")
        normalized.append(tool_id)
    if len(set(normalized)) != len(normalized):
        raise ConfigError(f"{where}.options.tools contains duplicate entries")
    return _expand_tool_ids(
        normalized,
        where=f"{where}.options.tools",
    )


def _expand_tool_ids(tool_ids: Sequence[str], *, where: str) -> tuple[str, ...]:
    """Resolve Math preset names before any schema, routing, or prompt consumer."""

    from alphaapollo.domains.math.tools import expand_math_tool_ids

    try:
        return expand_math_tool_ids(tool_ids)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


def _effective_workflow_config(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> WorkflowConfig:
    """Apply runtime tool grants to only the roles executed by that runtime."""

    role_kinds = {step.role: step.kind for step in config.workflow.steps}
    roles: list[RoleConfig] = []
    for role in config.workflow.roles:
        if role_kinds[role.id] == "agent":
            runtime_name = role.target
        else:
            spec = verifier_specs[role.target]
            runtime_name = None if spec is None else spec.runtime_key
        configured = (
            () if runtime_name is None else _configured_runtime_tools(config.runtimes[runtime_name])
        )
        declared = _expand_tool_ids(
            role.tools,
            where=f"role {role.id!r}.tools",
        )
        roles.append(replace(role, tools=tuple(dict.fromkeys((*declared, *configured)))))
    return replace(config.workflow, roles=tuple(roles))
