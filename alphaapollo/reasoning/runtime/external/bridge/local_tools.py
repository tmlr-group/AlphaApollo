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
from pathlib import Path

from alphaapollo.common.environment.default import RoutedToolBridge, ToolBridge
from alphaapollo.common.execution.sandbox.base import CancellationToken
from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS, ToolSpec, list_tool_specs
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
        PYTHON_EXECUTE_SPEC,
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

    workspace = Path.cwd() if workspace is None else workspace
    routes: dict[str, ToolBridge] = {}
    gateway_ids = tuple(
        tool_id
        for tool_id in tool_ids
        if tool_id in PUBLIC_TOOL_IDS or tool_id == PYTHON_EXECUTE_TOOL_ID
    )
    if gateway_ids:
        if PYTHON_EXECUTE_TOOL_ID in gateway_ids:
            runtime = ExecutionRuntime(
                catalog=ToolCatalog((*list_tool_specs(include_internal=True), PYTHON_EXECUTE_SPEC)),
                additional_tools=(PythonExecuteTool(),),
            )
        else:
            runtime = ExecutionRuntime()
        gateway = GatewayToolBridge(
            ToolGateway(runtime=runtime),
            allowed_tool_ids=gateway_ids,
            cancellation=cancellation,
        )
        routes.update({tool_id: gateway for tool_id in gateway_ids})

    if CGAL_SURFACE_REMESH_TOOL_ID in tool_ids:
        bridge = ExecutorToolBridge(
            CgalSurfaceRemeshTool(working_directory=workspace),
            allowed_tool_ids=(CGAL_SURFACE_REMESH_TOOL_ID,),
        )
        routes[CGAL_SURFACE_REMESH_TOOL_ID] = bridge

    if MATLAB_EXECUTE_TOOL_ID in tool_ids:
        bridge = ExecutorToolBridge(
            MatlabExecuteTool(working_directory=workspace),
            allowed_tool_ids=(MATLAB_EXECUTE_TOOL_ID,),
        )
        routes[MATLAB_EXECUTE_TOOL_ID] = bridge

    if SAGE_EXECUTE_TOOL_ID in tool_ids:
        bridge = ExecutorToolBridge(
            SageExecuteTool(
                sage_command=os.environ.get("ALPHAAPOLLO_SAGE_COMMAND", "sage"),
                working_directory=workspace,
            ),
            allowed_tool_ids=(SAGE_EXECUTE_TOOL_ID,),
        )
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
        routes.update({tool_id: bridge for tool_id in regina_ids})

    return RoutedToolBridge(
        routes,
        catalog=ToolCatalog(specs),
        max_tool_calls=max_tool_calls,
    )


def tool_specs(tool_ids: Sequence[str]) -> tuple[ToolSpec, ...]:
    """Resolve built-ins and every public Math tool through one catalog."""

    from alphaapollo.common.execution.tools.math import MATH_TOOL_SPECS

    catalog = ToolCatalog((*list_tool_specs(include_internal=True), *MATH_TOOL_SPECS))
    return tuple(catalog.get(tool_id) for tool_id in tool_ids)
