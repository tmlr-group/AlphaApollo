"""Explicit ordinary-environment injection for the existing Workflow executor.

A binding transfers each returned environment to the Workflow's existing owned
lifecycle. A supplied instance remains caller-owned until its first acquisition.
Factory code owns cleanup if it raises before returning. Identity is caller
attribution, not a replacement for installed-package provenance.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.records.values import _freeze_json_mapping, _thaw_json
from alphaapollo.tool_execution.environments.base import BaseEnvironment, EnvironmentInitResult
from alphaapollo.tool_execution.tools.base import ToolError, ToolRequest, ToolSpec
from alphaapollo.tool_execution.tools.registry import ToolCatalog
from alphaapollo.workflows.config import ConfigError, RunConfig
from alphaapollo.workflows.setup.environment import (
    _generation_response_message,
    _OwnedEnvironment,
)


@dataclass(frozen=True, slots=True)
class WorkflowEnvironmentBinding:
    """Caller-supplied factory/catalog, admitted only by ``type: provided``.

    The configured ``environment.options.identity`` must equal ``identity`` so
    normal config snapshots/digests retain the binding's attribution. Factories
    receive ordinary AgentTask inputs, never private evaluator payloads. The
    first version supports the native AlphaApollo runtime and structured tool
    calls; existing native external-agent tools retain their separate route.
    """

    factory: Callable[[AgentTask], BaseEnvironment]
    tool_specs: Sequence[ToolSpec]
    identity: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not callable(self.factory):
            raise TypeError("environment factory must be callable")
        if isinstance(self.tool_specs, (str, bytes)) or not isinstance(self.tool_specs, Sequence):
            raise TypeError("tool_specs must be a sequence of ToolSpec")
        specs = tuple(self.tool_specs)
        if any(not isinstance(spec, ToolSpec) or not spec.model_visible for spec in specs):
            raise TypeError("provided tools must be model-visible ToolSpec values")
        ToolCatalog(specs)
        if not isinstance(self.identity, Mapping) or not self.identity:
            raise TypeError("binding identity must be a nonempty JSON mapping")
        object.__setattr__(self, "tool_specs", specs)
        object.__setattr__(
            self, "identity", _freeze_json_mapping(self.identity, "binding identity")
        )

    @classmethod
    def for_environment(
        cls,
        environment: BaseEnvironment,
        *,
        tool_specs: Sequence[ToolSpec],
        identity: Mapping[str, Any],
    ) -> WorkflowEnvironmentBinding:
        """Bind a single instance; a second acquisition is always refused."""
        if not isinstance(environment, BaseEnvironment):
            raise TypeError("supplied environment must be a BaseEnvironment")
        lock = Lock()
        claimed = False

        def acquire(_task: AgentTask) -> BaseEnvironment:
            nonlocal claimed
            with lock:
                if claimed:
                    raise RuntimeError("supplied environment has already been acquired")
                claimed = True
            return environment

        return cls(acquire, tool_specs, identity)

    def owned_factory(self, execution_control=None):
        """Adapt a factory to the existing Runtime-owned cleanup boundary."""
        catalog = ToolCatalog(self.tool_specs)

        def acquire(task: AgentTask) -> _OwnedEnvironment:
            if not isinstance(task, AgentTask) or task.task_payload:
                raise ConfigError("provided environments require an ordinary AgentTask")
            unknown = set(task.tools) - {spec.tool_id for spec in self.tool_specs}
            if unknown:
                raise ConfigError(f"provided environment has no granted tools: {sorted(unknown)}")
            if execution_control is not None:
                execution_control.check()
            environment = self.factory(task)
            if not isinstance(environment, BaseEnvironment):
                close = getattr(environment, "close", None)
                if callable(close):
                    close()
                raise TypeError("environment factory must return a BaseEnvironment")
            return _ProvidedEnvironment(environment, execution_control, self, task, catalog)

        return acquire


class _ProvidedEnvironment(_OwnedEnvironment):
    def __init__(self, environment, control, binding, task, catalog):
        super().__init__(environment, control)
        self._binding = binding
        self._grants = frozenset(task.tools)
        self._catalog = catalog

    def tool_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(spec for spec in self._binding.tool_specs if spec.tool_id in self._grants)

    def init(self, context):
        result = super().init(context)
        if not isinstance(result, EnvironmentInitResult):
            raise TypeError("provided environment must return EnvironmentInitResult")
        if "environment_binding" in result.metadata:
            raise ValueError("environment_binding metadata is owned by Workflow composition")
        return replace(
            result,
            metadata={**result.metadata, "environment_binding": _thaw_json(self._binding.identity)},
        )

    def project_response(self, response):
        # Check the real structured calls before any domain projector runs.
        # Argument validation reuses Core's catalog, not a second JSON schema.
        for call in _generation_response_message(response).get("tool_calls", ()):
            function = call["function"]
            name = function["name"]
            if name not in self._grants:
                raise PermissionError(f"provided environment tool was not granted: {name}")
            request = ToolRequest(call["id"], name, json.loads(function["arguments"]), "workflow")
            resolved = self._catalog.resolve(request)
            if isinstance(resolved, ToolError):
                raise ValueError(resolved.message)
        return super().project_response(response)


def validate_environment_binding(config: RunConfig, binding: WorkflowEnvironmentBinding | None):
    """Refuse missing/conflicting injection before any execution acquisition."""
    if config.environment.type != "provided":
        if binding is not None:
            raise ConfigError("environment_binding requires environment.type='provided'")
        return
    if not isinstance(binding, WorkflowEnvironmentBinding):
        raise ConfigError("environment.type='provided' requires WorkflowEnvironmentBinding")
    if set(config.environment.options) != {"identity"}:
        raise ConfigError("provided environment options must contain only identity")
    if _thaw_json(config.environment.options["identity"]) != _thaw_json(binding.identity):
        raise ConfigError("provided environment identity does not match its binding")
    if config.scoring is not None or config.grading is not None:
        raise ConfigError("provided environments do not accept scoring or grading bindings")
    if config.dataset.task_payload_path is not None:
        raise ConfigError("provided environments do not accept private task_payload bindings")
