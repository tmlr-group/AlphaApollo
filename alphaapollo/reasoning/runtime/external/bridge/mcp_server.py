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
import signal
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import anyio
from mcp.server.stdio import stdio_server

from alphaapollo.common.environment.default import RoutedToolBridge, ToolBridge
from alphaapollo.common.execution.tools.base import (
    PUBLIC_TOOL_IDS,
    TOOL_RESULT_FEEDBACK_MODES,
    ExecutionContext,
    ToolSpec,
    list_tool_specs,
)
from alphaapollo.common.execution.tools.mcp import build_mcp_server as build_server
from alphaapollo.common.execution.tools.registry import ToolCatalog
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)

__all__ = ["SERVER_NAME", "build_server", "main"]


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
    parser.add_argument(
        "--tool-result-feedback",
        choices=TOOL_RESULT_FEEDBACK_MODES,
        default="guided",
        help=(
            "raw returns only canonical execution fields; guided adds bounded deterministic "
            "recovery guidance on failures (default: guided)"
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
    specs = _tool_specs(tool_ids)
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
        specs=specs,
        failure_guidance=(
            math_tool_failure_guidance(tool_ids) if args.tool_result_feedback == "guided" else None
        ),
        tool_result_feedback=args.tool_result_feedback,
    )

    async def serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    termination_signals: list[int] = []
    try:
        with _interrupt_on_sigterm() as termination_signals:
            anyio.run(serve)
    except KeyboardInterrupt:
        if not termination_signals:
            raise
    finally:
        bridge.close()
    if termination_signals:
        raise SystemExit(128 + termination_signals[-1])


@contextmanager
def _interrupt_on_sigterm() -> Iterator[list[int]]:
    """Turn client SIGTERM into stack unwinding so owned tools are released."""

    received: list[int] = []
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum: int, _frame: object) -> None:
        received.append(signum)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield received
    finally:
        signal.signal(signal.SIGTERM, previous)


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
