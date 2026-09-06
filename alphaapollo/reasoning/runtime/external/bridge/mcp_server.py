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

Built-in file and shell calls run in the configured execution sandbox. Optional
CGAL, MATLAB, and SageMath calls instead run under the MCP server's
operating-system account in the Agent workspace, because those external
runtimes are not part of the execution sandbox. Deploy them under a dedicated
account with appropriately limited filesystem permissions. See
``docs/reasoning/external-agent-tool-bridge.md``.

``mcp`` is an optional extra; nothing imports this module eagerly.  Run it
directly to serve one client on stdio::

    python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server --tools read,bash
"""

from __future__ import annotations

import argparse
import os
import uuid
from collections.abc import Sequence
from pathlib import Path

import anyio
from mcp.server.stdio import stdio_server

from alphaapollo.common.execution.tools.base import (
    PUBLIC_TOOL_IDS,
    ExecutionContext,
    ToolSpec,
    get_tool_spec,
)
from alphaapollo.common.execution.tools.mcp import build_mcp_server as build_server
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)

__all__ = ["SERVER_NAME", "build_server", "main"]


def main(argv: Sequence[str] | None = None) -> None:
    """Serve on stdio with one sandbox shared by every call in this process."""

    from alphaapollo.common.environment.default.environment import GatewayToolBridge
    from alphaapollo.common.execution.session import ToolGateway

    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server",
        description="Serve AlphaApollo workspace tools to an MCP client over stdio.",
    )
    parser.add_argument(
        "--tools",
        default=",".join(PUBLIC_TOOL_IDS),
        help="comma-separated tool ids to advertise and permit (default: every public tool)",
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

    tool_ids = tuple(part.strip() for part in args.tools.split(",") if part.strip())
    context = ExecutionContext(
        session_id=args.session_id or f"mcp-bridge-{uuid.uuid4().hex[:12]}",
        timeout_s=args.timeout_s,
    )
    if args.environment_socket is None:
        from alphaapollo.common.execution.tools.cgal import CGAL_SURFACE_REMESH_TOOL_ID
        from alphaapollo.common.execution.tools.matlab import MATLAB_EXECUTE_TOOL_ID
        from alphaapollo.common.execution.tools.sage import SAGE_EXECUTE_TOOL_ID

        direct_tool_ids = {
            CGAL_SURFACE_REMESH_TOOL_ID,
            MATLAB_EXECUTE_TOOL_ID,
            SAGE_EXECUTE_TOOL_ID,
        }
        if direct_tool_ids.intersection(tool_ids):
            if len(tool_ids) != 1:
                raise ValueError(
                    "direct math-runtime bridge cannot mix an engine tool with other tools"
                )
            from alphaapollo.common.environment.default import ExecutorToolBridge

            if tool_ids == (CGAL_SURFACE_REMESH_TOOL_ID,):
                from alphaapollo.common.execution.tools.cgal import CgalSurfaceRemeshTool

                executor = CgalSurfaceRemeshTool(working_directory=Path.cwd())
            elif tool_ids == (MATLAB_EXECUTE_TOOL_ID,):
                from alphaapollo.common.execution.tools.matlab import MatlabExecuteTool

                _clear_proxy_environment()
                executor = MatlabExecuteTool(working_directory=Path.cwd())
            else:
                from alphaapollo.common.execution.tools.sage import SageExecuteTool

                executor = SageExecuteTool(
                    sage_command=os.environ.get("ALPHAAPOLLO_SAGE_COMMAND", "sage"),
                    working_directory=Path.cwd(),
                )

            bridge = ExecutorToolBridge(
                executor,
                max_tool_calls=args.max_tool_calls,
                allowed_tool_ids=tool_ids,
            )
        else:
            bridge = GatewayToolBridge(
                ToolGateway(), max_tool_calls=args.max_tool_calls, allowed_tool_ids=tool_ids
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
        specs=_tool_specs(tool_ids),
    )

    async def serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        bridge.close()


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
    """Resolve built-ins plus optional math-runtime tools for MCP advertisement."""

    from alphaapollo.common.execution.tools.cgal import (
        CGAL_SURFACE_REMESH_SPEC,
        CGAL_SURFACE_REMESH_TOOL_ID,
    )
    from alphaapollo.common.execution.tools.matlab import (
        MATLAB_EXECUTE_SPEC,
        MATLAB_EXECUTE_TOOL_ID,
    )
    from alphaapollo.common.execution.tools.sage import SAGE_EXECUTE_SPEC, SAGE_EXECUTE_TOOL_ID

    return tuple(
        CGAL_SURFACE_REMESH_SPEC
        if tool_id == CGAL_SURFACE_REMESH_TOOL_ID
        else MATLAB_EXECUTE_SPEC
        if tool_id == MATLAB_EXECUTE_TOOL_ID
        else SAGE_EXECUTE_SPEC
        if tool_id == SAGE_EXECUTE_TOOL_ID
        else get_tool_spec(tool_id)
        for tool_id in tool_ids
    )


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
