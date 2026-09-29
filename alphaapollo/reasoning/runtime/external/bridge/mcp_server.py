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

"""Serve AlphaApollo's tools to an external coding agent over MCP stdio.

An external agent cannot be handed a Python object, so the only way to give it
*our* tools instead of its own is a protocol it already speaks.

This adds no tool semantics.  A call becomes the same function-call action a
model would emit and goes to the same ``ToolBridge`` a ``DefaultEnvironment``
uses, so catalog, policy, sandbox, budget, allowlist, and observation payload
stay one implementation.  MCP's own input validation is switched off for the
same reason: a second validator could accept or reject differently and quietly
turn "the same tools" into "similar tools".

Built-in file/shell calls and public ``python_execute`` run in the configured
execution sandbox. CGAL owns a separate networkless container. MATLAB,
SageMath, and Regina use their bounded host-runtime or child-process adapters in
the Agent workspace. A routed bridge lets one Agent discover several tool types
without flattening these execution boundaries. Deploy host-engine tools under a
dedicated account with appropriately limited filesystem permissions. See
``docs/reasoning/math-tools.md`` and
``docs/reasoning/external-agent-tool-bridge.md``.

``mcp`` is an optional extra; nothing imports this module eagerly.  Run it
directly to serve one client on stdio::

    python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server --tools read,bash
"""

from __future__ import annotations

import argparse
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

import anyio
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from alphaapollo.common.environment.default import RoutedToolBridge, ToolBridge
from alphaapollo.common.execution.tools.base import (
    PUBLIC_TOOL_IDS,
    ExecutionContext,
    ToolSpec,
    list_tool_specs,
)
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)

__all__ = ["SERVER_NAME", "build_server", "main"]


def _resolve_tool_spec(tool_id: str, *, environment_owned: bool) -> ToolSpec:
    """Resolve one bridged tool id, including tools an Environment owns.

    ``tools/base.py`` holds the fixed workspace catalog. An Environment may own
    tools that are not in it: ``RobotEnvironment`` executes
    ``ROBOTICS_EXECUTABLE_SPECS``, which is why the native runtime can call
    ``vla_act`` while this bridge could not. Without this an Environment-backed
    external agent can never be granted the tools its Environment exists to
    serve, and the failure only appears when the agent spawns this process.

    The Environment catalog is consulted only for an Environment-backed run,
    because nothing else can execute those tools.
    """

    try:
        # Legacy Environments have no catalog endpoint. Keep the same canonical
        # workspace + Math fallback used by standalone MCP sessions.
        return _tool_specs((tool_id,))[0]
    except KeyError as workspace_miss:
        if not environment_owned:
            raise
        # Kept so the second miss can name the first. Without it the
        # Environment-backed path -- the one that looked in *more* places --
        # would report less than the workspace-only path does.
        missed_in_workspace = workspace_miss

    # ROBOTICS_TOOL_SPECS, not a hand-rebuilt union: workflows/resources.py
    # resolves a robotics run against the same constant, and rebuilding it here
    # would let the two layers disagree about which tools exist -- the same
    # class of drift this function exists to fix.
    from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

    for spec in ROBOTICS_TOOL_SPECS:
        if spec.tool_id == tool_id:
            return spec
    raise KeyError(
        f"unknown tool id: {tool_id}; it is in neither the workspace catalog nor "
        "the Environment-owned catalog"
    ) from missed_in_workspace


def build_server(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    name: str = SERVER_NAME,
    environment_owned: bool = False,
    specs: Sequence[ToolSpec] | None = None,
    failure_guidance: Mapping[str, str] | None = None,
) -> Server:
    """Build an MCP server that dispatches ``tool_ids`` through ``bridge``.

    ``tool_ids`` is resolved against the canonical catalog here, so an unknown or
    internal id fails at construction instead of at the first call.  It only
    decides what is advertised; whether a call is permitted remains the bridge's
    own allowlist, which the caller is expected to set to the same ids.
    """

    from alphaapollo.common.execution.tools.mcp import build_mcp_server

    if isinstance(tool_ids, (str, bytes)) or not tool_ids:
        raise ValueError("tool_ids must be a non-empty sequence of tool ids")
    describe = getattr(bridge, "tool_specs", None) if environment_owned else None
    environment_specs = describe() if callable(describe) else None
    if environment_specs is not None:
        specs = environment_specs
    if specs is None:
        specs = tuple(
            _resolve_tool_spec(str(tool_id), environment_owned=environment_owned)
            for tool_id in tool_ids
        )
    return build_mcp_server(
        bridge,
        context,
        tool_ids=tool_ids,
        specs=specs,
        name=name,
        failure_guidance=failure_guidance,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Serve on stdio with one sandbox shared by every call in this process."""

    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server",
        description="Serve AlphaApollo workspace tools to an MCP client over stdio.",
    )
    parser.add_argument(
        "--tools",
        default=",".join(PUBLIC_TOOL_IDS),
        help=(
            "comma-separated tool ids or preset-math-* names to advertise and permit "
            "(default: every public built-in tool)"
        ),
    )
    parser.add_argument("--session-id", default=None, help="execution session id")
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="system-owned per-call limit; a tool may request less, never more",
    )
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        default=None,
        help="tool-call budget for this session (default: unbounded)",
    )
    parser.add_argument(
        "--environment-socket",
        default=None,
        help="forward calls using this Runtime-owned Environment endpoint file",
    )
    args = parser.parse_args(argv)

    from alphaapollo.common.execution.tools.math import (
        expand_math_tool_ids,
        math_tool_failure_guidance,
    )

    tool_ids = expand_math_tool_ids(
        tuple(part.strip() for part in args.tools.split(",") if part.strip())
    )
    specs = _tool_specs(tool_ids) if args.environment_socket is None else None
    context = ExecutionContext(
        session_id=args.session_id or f"mcp-bridge-{uuid.uuid4().hex[:12]}",
        timeout_s=args.timeout_s,
    )
    if args.environment_socket is None:
        bridge = _local_tool_bridge(
            tool_ids,
            specs=specs,
            max_tool_calls=args.max_tool_calls,
        )
    else:
        from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
            EnvironmentSocketToolBridge,
        )

        bridge = EnvironmentSocketToolBridge(args.environment_socket)
    server = build_server(
        bridge,
        context,
        tool_ids=tool_ids,
        environment_owned=args.environment_socket is not None,
        specs=specs,
        failure_guidance=math_tool_failure_guidance(tool_ids),
    )

    async def serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        bridge.close()


def _local_tool_bridge(
    tool_ids: Sequence[str],
    *,
    specs: Sequence[ToolSpec],
    max_tool_calls: int | None,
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
        )
        routes.update({tool_id: gateway for tool_id in gateway_ids})

    if CGAL_SURFACE_REMESH_TOOL_ID in tool_ids:
        bridge = ExecutorToolBridge(
            CgalSurfaceRemeshTool(working_directory=Path.cwd()),
            allowed_tool_ids=(CGAL_SURFACE_REMESH_TOOL_ID,),
        )
        routes[CGAL_SURFACE_REMESH_TOOL_ID] = bridge

    if MATLAB_EXECUTE_TOOL_ID in tool_ids:
        _clear_proxy_environment()
        bridge = ExecutorToolBridge(
            MatlabExecuteTool(working_directory=Path.cwd()),
            allowed_tool_ids=(MATLAB_EXECUTE_TOOL_ID,),
        )
        routes[MATLAB_EXECUTE_TOOL_ID] = bridge

    if SAGE_EXECUTE_TOOL_ID in tool_ids:
        bridge = ExecutorToolBridge(
            SageExecuteTool(
                sage_command=os.environ.get("ALPHAAPOLLO_SAGE_COMMAND", "sage"),
                working_directory=Path.cwd(),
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


def _clear_proxy_environment() -> None:
    """Keep Codex's network proxy away from the local MATLAB Engine process."""

    for name in (
        "ALL_PROXY",
        "HTTPS_PROXY",
        "HTTP_PROXY",
        "all_proxy",
        "https_proxy",
        "http_proxy",
    ):
        os.environ.pop(name, None)


def _tool_specs(tool_ids: Sequence[str]) -> tuple[ToolSpec, ...]:
    """Resolve built-ins and every public Math tool through one catalog."""

    from alphaapollo.common.execution.tools.math import MATH_TOOL_SPECS

    catalog = ToolCatalog((*list_tool_specs(include_internal=True), *MATH_TOOL_SPECS))
    return tuple(catalog.get(tool_id) for tool_id in tool_ids)


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
