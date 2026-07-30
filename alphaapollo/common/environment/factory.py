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

"""Dependency-injected Environment composition without concrete tool backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from alphaapollo.common.environment.agent_environment import AgentEnvironment, Cleanup
from alphaapollo.common.environment.config import (
    EnvironmentConfig,
    EnvironmentToolConfig,
    SandboxSelection,
)
from alphaapollo.common.environment.events import EnvironmentEventSink
from alphaapollo.common.environment.session import EnvironmentSession
from alphaapollo.common.environment.tool_bridge import CanonicalToolBridge
from alphaapollo.common.environment.workspace import WorkspaceProvider
from alphaapollo.common.execution import (
    ExecutionContext,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.policy import ExecutionPolicy
from alphaapollo.common.execution.tools.specs import ToolSpec


@runtime_checkable
class ToolExecutorFactory(Protocol):
    """Build a canonical executor already bound to its sandbox selection."""

    def build(
        self,
        *,
        tool: EnvironmentToolConfig,
        sandbox: SandboxSelection | None,
    ) -> ToolExecutor: ...


@dataclass(frozen=True, slots=True)
class ToolRegistration:
    spec: ToolSpec
    executor_factory: str = "default"

    def __post_init__(self) -> None:
        if not self.executor_factory.strip():
            raise ValueError("executor_factory must be non-empty")


class EnvironmentComponentRegistry:
    """Registry of tool definitions and injected executor factories.

    Registering a tool makes it available for configuration; the config still
    decides whether that tool is enabled for a particular Environment.
    """

    def __init__(
        self,
        *,
        tools: Mapping[str, ToolRegistration],
        executor_factories: Mapping[str, ToolExecutorFactory],
    ) -> None:
        self._tools = dict(tools)
        self._executor_factories = dict(executor_factories)
        for tool_id, registration in self._tools.items():
            if tool_id != registration.spec.tool_id:
                raise ValueError(
                    f"tool registry key {tool_id!r} does not match "
                    f"ToolSpec {registration.spec.tool_id!r}"
                )
        if any(not key.strip() for key in self._executor_factories):
            raise ValueError("executor factory names must be non-empty")

    def compose(
        self,
        config: EnvironmentConfig,
    ) -> tuple[ToolCatalog, RoutingToolExecutor]:
        specs: list[ToolSpec] = []
        executors: dict[str, ToolExecutor] = {}
        for tool in config.enabled_tools():
            try:
                registration = self._tools[tool.tool_id]
            except KeyError:
                raise ValueError(
                    f"Environment config enables unregistered tool {tool.tool_id!r}"
                ) from None
            factory_name = (
                tool.executor
                if tool.executor != "default"
                else registration.executor_factory
            )
            try:
                factory = self._executor_factories[factory_name]
            except KeyError:
                raise ValueError(
                    f"tool {tool.tool_id!r} selects unregistered executor "
                    f"factory {factory_name!r}"
                ) from None
            executor = factory.build(
                tool=tool,
                sandbox=config.sandbox_for(tool),
            )
            if not isinstance(executor, ToolExecutor):
                raise TypeError(
                    f"executor factory {factory_name!r} returned "
                    f"{type(executor).__name__}, expected ToolExecutor"
                )
            specs.append(registration.spec)
            executors[tool.tool_id] = executor
        return ToolCatalog(specs), RoutingToolExecutor(executors)


class RoutingToolExecutor:
    """Route canonical requests to executors bound during composition."""

    def __init__(self, executors: Mapping[str, ToolExecutor]) -> None:
        self._executors = dict(executors)
        self._closed = False

    def execute(
        self,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        if self._closed:
            raise RuntimeError("routing executor is closed")
        try:
            executor = self._executors[request.tool_id]
        except KeyError:
            raise RuntimeError(
                f"no executor was composed for tool {request.tool_id!r}"
            ) from None
        return executor.execute(request, context)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        seen: set[int] = set()
        errors: list[Exception] = []
        for executor in self._executors.values():
            if id(executor) in seen:
                continue
            seen.add(id(executor))
            close = getattr(executor, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise RuntimeError(
                f"{len(errors)} configured tool executor(s) failed to close"
            ) from errors[0]


class EnvironmentFactory:
    """Compose an AgentEnvironment from config and injected components."""

    def __init__(
        self,
        registry: EnvironmentComponentRegistry,
        *,
        policy_factory: Callable[[EnvironmentConfig], ExecutionPolicy] | None = None,
    ) -> None:
        self._registry = registry
        self._policy_factory = policy_factory or _default_policy

    def build(
        self,
        config: EnvironmentConfig,
        *,
        event_sink: EnvironmentEventSink | None = None,
        cleanup: Cleanup | None = None,
        workspace_provider: WorkspaceProvider | None = None,
    ) -> AgentEnvironment:
        if not isinstance(config, EnvironmentConfig):
            raise TypeError("EnvironmentFactory.build requires EnvironmentConfig")
        catalog, executor = self._registry.compose(config)

        def release_components(session: EnvironmentSession) -> None:
            try:
                executor.close()
            finally:
                if cleanup is not None:
                    cleanup(session)

        return AgentEnvironment(
            tool_bridge=CanonicalToolBridge(
                executor,
                catalog=catalog,
                policy=self._policy_factory(config),
            ),
            event_sink=event_sink,
            max_steps=config.max_steps,
            tool_timeout_s=config.tool_timeout_s,
            cleanup=release_components,
            execution_mode=config.execution_mode,
            config_snapshot=config.snapshot(),
            workspace_provider=workspace_provider,
        )


def _default_policy(config: EnvironmentConfig) -> ExecutionPolicy:
    return ExecutionPolicy(
        allowed_modes=frozenset({config.execution_mode}),
        require_timeout=config.tool_timeout_s is not None,
    )


__all__ = [
    "EnvironmentComponentRegistry",
    "EnvironmentFactory",
    "RoutingToolExecutor",
    "ToolExecutorFactory",
    "ToolRegistration",
]
