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
``docs/guides/reasoning/math-tools.md`` and
``docs/guides/reasoning/external-agent-tool-bridge.md``.

``mcp`` is an optional extra; nothing imports this module eagerly.  Run it
directly to serve one client on stdio::

    python -m alphaapollo.reasoning.agents.external.bridge.mcp_server --tools read,bash
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import os
import signal
import stat
import sys
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

import anyio
from alphacore.execution.output import DEFAULT_MAX_BYTES
from alphacore.execution.tools.builtins.files import ReadTool
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from alphaapollo.reasoning.agents.external.bridge.local_tools import (
    build_tool_bridge as _local_tool_bridge,
)
from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)
from alphaapollo.tool_execution.environments.default import MAX_OBSERVATION_STREAM_BYTES, ToolBridge
from alphaapollo.tool_execution.tools.base import (
    PUBLIC_TOOL_IDS,
    TOOL_RESULT_FEEDBACK_MODES,
    ExecutionContext,
    ToolSpec,
)
from alphaapollo.tool_execution.tools.mcp import ResolvedMCPTools, build_resolved_mcp_server

__all__ = ["SERVER_NAME", "build_server", "main"]


def build_server(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    tool_result_feedback: str = "guided",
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

    server = build_resolved_mcp_server(
        bridge,
        context,
        tools=_resolve_tools(
            tool_ids, bridge=bridge, environment_owned=environment_owned, specs=specs
        ),
        name=name,
        failure_guidance=failure_guidance,
        tool_result_feedback=tool_result_feedback,
    )
    if environment_owned and getattr(bridge, "supports_tool_rejections", False):
        _register_tool_rejections(server, bridge)
    return server


_REJECTION_META = "alphaapollo/rejected-tool-call"


def _register_tool_rejections(server: Server, bridge: Any) -> None:
    """Expose a refusal-only transport, never a second execution route."""

    list_tools = server.request_handlers[types.ListToolsRequest]
    call_tool = server.request_handlers[types.CallToolRequest]

    async def advertised(request):
        result = await list_tools(request)
        for tool in result.root.tools:
            tool.meta = {**(tool.meta or {}), _REJECTION_META: True}
        return result

    async def dispatch(request):
        meta = request.params.meta
        if meta is None or meta.model_dump().get(_REJECTION_META) is not True:
            return await call_tool(request)
        action = {
            "id": f"mcp-{uuid.uuid4().hex[:12]}",
            "function": {"name": request.params.name, "arguments": request.params.arguments or {}},
        }
        # Use the same serial worker as ordinary calls; refusal accounting must
        # never race a physical action or another refusal.
        result = await asyncio.get_running_loop().run_in_executor(
            server.request_context.lifespan_context,
            functools.partial(bridge.reject_tool_call, action),
        )
        return types.ServerResult(
            types.CallToolResult(
                content=[
                    types.TextContent(**block)
                    if block["type"] == "text"
                    else types.ImageContent(**block)
                    for block in result.content_blocks()
                ],
                structuredContent=result.observation_payload(),
                isError=True,
            )
        )

    server.request_handlers[types.ListToolsRequest] = advertised
    server.request_handlers[types.CallToolRequest] = dispatch


def _resolve_tools(
    tool_ids: Sequence[str],
    *,
    bridge: ToolBridge | None = None,
    environment_owned: bool = False,
    specs: Sequence[ToolSpec] | None = None,
) -> ResolvedMCPTools:
    """Select this entry point's catalog once, preserving its legacy defaults."""

    if isinstance(tool_ids, (str, bytes)) or not tool_ids:
        raise ValueError("tool_ids must be a non-empty sequence of tool ids")
    describe = getattr(bridge, "tool_specs", None) if environment_owned else None
    environment_specs = describe() if callable(describe) else None
    if environment_specs is not None:
        # The executor's catalog is authoritative, including an empty grant.
        specs = environment_specs
    if specs is None:
        from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
            bridge_tool_catalog,
        )

        # Legacy Environment bridges may serve Bio without publishing a catalog.
        # An advertised catalog, including an empty one, remains authoritative.
        specs = bridge_tool_catalog(include_bio=environment_owned).list_specs(include_internal=True)
    return ResolvedMCPTools(tool_ids, specs=specs)


def main(argv: Sequence[str] | None = None) -> None:
    """Serve on stdio with one sandbox shared by every call in this process."""

    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.reasoning.agents.external.bridge.mcp_server",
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
        "--max-observation-stream-bytes",
        type=int,
        default=None,
        help=(
            "per-stream observation limit for direct tools "
            f"(default: {MAX_OBSERVATION_STREAM_BYTES})"
        ),
    )
    endpoints = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--workspace-tool-image",
        help="local digest-pinned Podman image bound to this task's workspace",
    )
    endpoints.add_argument(
        "--environment-socket",
        default=None,
        help="forward calls using this Runtime-owned Environment endpoint file",
    )
    endpoints.add_argument(
        "--tool-socket",
        default=None,
        help="forward calls using this Runtime-owned tool endpoint file",
    )
    parser.add_argument(
        "--record-events",
        default=None,
        help="append each Environment-stepping call to this JSONL file (environment socket only)",
    )
    args = parser.parse_args(argv)
    if args.record_events is not None and args.environment_socket is None:
        parser.error("--record-events requires --environment-socket")
    if args.max_observation_stream_bytes is not None and args.max_observation_stream_bytes <= 0:
        parser.error("--max-observation-stream-bytes must be a positive integer")
    endpoint = args.environment_socket or args.tool_socket
    if endpoint is not None and args.workspace_tool_image is not None:
        parser.error("--workspace-tool-image requires a direct MCP bridge")
    if endpoint is not None and (
        args.timeout_s is not None
        or args.max_tool_calls is not None
        or args.max_observation_stream_bytes is not None
    ):
        parser.error("Runtime-owned limits cannot also be declared on the MCP bridge")

    from alphaapollo.domains.math.tools import (
        expand_math_tool_ids,
        math_tool_failure_guidance,
    )

    tool_ids = expand_math_tool_ids(
        tuple(part.strip() for part in args.tools.split(",") if part.strip())
    )
    context = ExecutionContext(
        session_id=args.session_id or f"mcp-bridge-{uuid.uuid4().hex[:12]}",
        timeout_s=args.timeout_s,
    )
    if endpoint is None:
        resolved = _resolve_tools(tool_ids)
        stream_bytes = args.max_observation_stream_bytes or MAX_OBSERVATION_STREAM_BYTES
        if stream_bytes < DEFAULT_MAX_BYTES and getattr(
            ReadTool, "supports_read_page_metadata", False
        ):
            specs = tuple(
                replace(
                    spec,
                    description=(
                        "Read a text file starting at the requested 1-indexed offset. "
                        f"Displays up to {stream_bytes:,} UTF-8 bytes per observation "
                        "including the notice, and at most 2,000 lines. Use offset/limit "
                        "for large files and follow the next offset in the response."
                    ),
                )
                if spec.tool_id == "read"
                else spec
                for spec in resolved.specs
            )
            resolved = ResolvedMCPTools(tool_ids, specs=specs)
        if "matlab_execute" in tool_ids:
            _clear_proxy_environment()
        bridge = _local_tool_bridge(
            tool_ids,
            specs=resolved.specs,
            max_tool_calls=args.max_tool_calls,
            **(
                {"workspace_tool_image": args.workspace_tool_image}
                if args.workspace_tool_image is not None
                else {}
            ),
        )
    else:
        from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
            EnvironmentSocketToolBridge,
        )

        bridge = EnvironmentSocketToolBridge(endpoint, record_events=args.record_events)
        resolved = _resolve_tools(
            tool_ids, bridge=bridge, environment_owned=args.environment_socket is not None
        )
    server = build_resolved_mcp_server(
        bridge,
        context,
        tools=resolved,
        failure_guidance=(
            math_tool_failure_guidance(tool_ids) if args.tool_result_feedback == "guided" else None
        ),
        tool_result_feedback=args.tool_result_feedback,
        max_stream_bytes=(
            MAX_OBSERVATION_STREAM_BYTES
            if args.max_observation_stream_bytes is None
            else args.max_observation_stream_bytes
        ),
    )
    if args.environment_socket is not None and bridge.supports_tool_rejections:
        _register_tool_rejections(server, bridge)

    async def serve() -> None:
        # The SDK's default pipe reader blocks an AnyIO worker on readline.
        # Cancellation leaves that thread waiting for client EOF at process exit.
        # Borrow the pipe without closing it, so SIGTERM can finish independently.
        stdin = None
        if os.name == "posix" and stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode):
            stdin = _pipe_lines(sys.stdin.fileno())
        async with stdio_server(stdin=stdin) as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    termination_signals: list[int] = []

    async def serve_until_sigterm() -> None:
        # Cancel within the event loop: raising KeyboardInterrupt directly from
        # a signal handler can interrupt task-group cleanup and strand the loop.
        with anyio.open_signal_receiver(signal.SIGTERM) as signals:
            async with anyio.create_task_group() as tasks:

                async def watch_signals() -> None:
                    async for signum in signals:
                        termination_signals.append(signum)
                        tasks.cancel_scope.cancel()
                        return

                tasks.start_soon(watch_signals)
                try:
                    await serve()
                finally:
                    tasks.cancel_scope.cancel()

    try:
        if os.name == "posix":
            anyio.run(serve_until_sigterm)
        else:
            with _interrupt_on_sigterm() as termination_signals:
                try:
                    anyio.run(serve)
                except KeyboardInterrupt:
                    if not termination_signals:
                        raise
    finally:
        bridge.close()
    if termination_signals:
        raise SystemExit(128 + termination_signals[-1])


async def _pipe_lines(fd: int) -> AsyncIterator[str]:
    """Read UTF-8 protocol lines without retaining a blocked worker thread."""
    pending = b""
    while True:
        await anyio.wait_readable(fd)
        chunk = os.read(fd, 65536)
        if not chunk:
            if pending:
                yield pending.decode("utf-8", errors="replace")
            return
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            yield (line + b"\n").decode("utf-8", errors="replace")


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


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
