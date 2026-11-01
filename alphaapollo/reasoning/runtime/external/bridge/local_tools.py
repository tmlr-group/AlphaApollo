# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compose one tool catalog for direct MCP and Runtime-owned execution.

This module requires no MCP SDK. Optional engines stay lazy; workspace binding
and routing are identical whether the caller is the MCP child or its parent.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path

from alphaapollo.common.environment.default import RoutedToolBridge, ToolBridge
from alphaapollo.common.execution.sandbox.base import CancellationToken
from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS, ToolSpec
from alphaapollo.common.execution.tools.registry import ToolCatalog


def build_tool_bridge(
    tool_ids: Sequence[str],
    *,
    specs: Sequence[ToolSpec],
    max_tool_calls: int | None,
    workspace: Path | None = None,
    cancellation: CancellationToken | None = None,
) -> RoutedToolBridge:
    """Compose selected local tools without flattening their execution semantics."""

    from alphaapollo.common.environment.default import (
        ExecutorToolBridge,
        GatewayToolBridge,
    )
    from alphaapollo.common.execution import ExecutionRuntime, ToolGateway
    from alphaapollo.common.execution.tools.cgal import (
        CGAL_SURFACE_REMESH_TOOL_ID,
        CgalSurfaceRemeshTool,
    )
    from alphaapollo.common.execution.tools.math import (
        PYTHON_EXECUTE_TOOL_ID,
        REGINA_INSPECT_TOOL_ID,
        REGINA_PROPOSE_OR_APPLY_TOOL_ID,
        PythonExecuteTool,
        ReginaToolExecutor,
    )
    from alphaapollo.common.execution.tools.matlab import (
        MATLAB_EXECUTE_TOOL_ID,
        MatlabExecuteTool,
    )
    from alphaapollo.common.execution.tools.sage import SAGE_EXECUTE_TOOL_ID, SageExecuteTool
    from alphaapollo.common.execution.tools.web import WEB_TOOL_IDS, WebToolExecutor

    workspace = Path.cwd() if workspace is None else workspace
    with ExitStack() as cleanup:
        routes: dict[str, ToolBridge] = {}
        gateway_ids = tuple(
            tool_id
            for tool_id in tool_ids
            if tool_id in PUBLIC_TOOL_IDS or tool_id == PYTHON_EXECUTE_TOOL_ID
        )
        if gateway_ids:
            runtime = ExecutionRuntime(
                catalog=ToolCatalog(tuple(spec for spec in specs if spec.tool_id in gateway_ids)),
                additional_tools=(PythonExecuteTool(),)
                if PYTHON_EXECUTE_TOOL_ID in gateway_ids
                else (),
            )
            gateway = GatewayToolBridge(
                ToolGateway(runtime=runtime),
                allowed_tool_ids=gateway_ids,
                cancellation=cancellation,
            )
            cleanup.callback(gateway.close)
            routes.update({tool_id: gateway for tool_id in gateway_ids})

        if CGAL_SURFACE_REMESH_TOOL_ID in tool_ids:
            bridge = ExecutorToolBridge(
                CgalSurfaceRemeshTool(working_directory=workspace),
                allowed_tool_ids=(CGAL_SURFACE_REMESH_TOOL_ID,),
            )
            cleanup.callback(bridge.close)
            routes[CGAL_SURFACE_REMESH_TOOL_ID] = bridge

        if MATLAB_EXECUTE_TOOL_ID in tool_ids:
            bridge = ExecutorToolBridge(
                MatlabExecuteTool(working_directory=workspace),
                allowed_tool_ids=(MATLAB_EXECUTE_TOOL_ID,),
            )
            cleanup.callback(bridge.close)
            routes[MATLAB_EXECUTE_TOOL_ID] = bridge

        if SAGE_EXECUTE_TOOL_ID in tool_ids:
            bridge = ExecutorToolBridge(
                SageExecuteTool(
                    sage_command=os.environ.get("ALPHAAPOLLO_SAGE_COMMAND", "sage"),
                    working_directory=workspace,
                ),
                allowed_tool_ids=(SAGE_EXECUTE_TOOL_ID,),
            )
            cleanup.callback(bridge.close)
            routes[SAGE_EXECUTE_TOOL_ID] = bridge

        regina_ids = tuple(
            tool_id
            for tool_id in tool_ids
            if tool_id in {REGINA_INSPECT_TOOL_ID, REGINA_PROPOSE_OR_APPLY_TOOL_ID}
        )
        if regina_ids:
            bridge = ExecutorToolBridge(
                ReginaToolExecutor(),
                allowed_tool_ids=regina_ids,
            )
            cleanup.callback(bridge.close)
            routes.update({tool_id: bridge for tool_id in regina_ids})

        web_ids = tuple(tool_id for tool_id in tool_ids if tool_id in WEB_TOOL_IDS)
        if web_ids:
            bridge = ExecutorToolBridge(
                WebToolExecutor.from_environment(web_ids),
                allowed_tool_ids=web_ids,
            )
            cleanup.callback(bridge.close)
            routes.update({tool_id: bridge for tool_id in web_ids})

        routed = RoutedToolBridge(
            routes,
            catalog=ToolCatalog(specs),
            max_tool_calls=max_tool_calls,
        )
        cleanup.pop_all()
        return routed


def tool_specs(tool_ids: Sequence[str]) -> tuple[ToolSpec, ...]:
    """Resolve direct tool grants through the same catalog used by MCP preflight."""
    from alphaapollo.reasoning.runtime.external.bridge.mcp_config import resolve_bridge_tool_specs

    return resolve_bridge_tool_specs(tool_ids)
