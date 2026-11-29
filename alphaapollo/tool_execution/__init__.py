"""Tool execution, isolated backends, sessions, and workspaces."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ArtifactStore": "alphaapollo.tool_execution.workspace",
    "CancellationToken": "alphaapollo.tool_execution.sandbox.base",
    "ExecutionContext": "alphaapollo.tool_execution.tools.base",
    "ExecutionRuntime": "alphaapollo.tool_execution.session",
    "ExecutionRuntimeSession": "alphaapollo.tool_execution.session",
    "InMemoryArtifactStore": "alphaapollo.tool_execution.workspace",
    "OutputChunk": "alphaapollo.tool_execution.sandbox.base",
    "OutputSink": "alphaapollo.tool_execution.sandbox.base",
    "SandboxSession": "alphaapollo.tool_execution.session",
    "SandboxSessionError": "alphaapollo.tool_execution.session",
    "ToolError": "alphaapollo.tool_execution.tools.base",
    "ToolExecutor": "alphaapollo.tool_execution.tools.base",
    "ToolGateway": "alphaapollo.tool_execution.session",
    "ToolGatewayResult": "alphaapollo.tool_execution.session",
    "ToolGatewaySession": "alphaapollo.tool_execution.session",
    "ToolInvocationResult": "alphaapollo.tool_execution.session",
    "ToolRequest": "alphaapollo.tool_execution.tools.base",
    "ToolResponse": "alphaapollo.tool_execution.tools.base",
    "WorkspaceLease": "alphaapollo.tool_execution.workspace",
    "WorkspaceProvider": "alphaapollo.tool_execution.workspace",
}


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
