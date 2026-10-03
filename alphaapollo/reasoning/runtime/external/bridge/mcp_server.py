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
import stat
import sys
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager

import anyio
from mcp.server.stdio import stdio_server

from alphaapollo.common.execution.tools.base import (
    PUBLIC_TOOL_IDS,
    TOOL_RESULT_FEEDBACK_MODES,
    ExecutionContext,
)
from alphaapollo.common.execution.tools.mcp import build_mcp_server as build_server
from alphaapollo.reasoning.runtime.external.bridge.local_tools import (
    build_tool_bridge as _local_tool_bridge,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    resolve_bridge_tool_specs as _tool_specs,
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
    endpoints = parser.add_mutually_exclusive_group()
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
    args = parser.parse_args(argv)
    endpoint = args.environment_socket or args.tool_socket
    if endpoint is not None and (args.timeout_s is not None or args.max_tool_calls is not None):
        parser.error("Runtime-owned limits cannot also be declared on the MCP bridge")

    from alphaapollo.common.execution.tools.math import (
        expand_math_tool_ids,
        math_tool_failure_guidance,
    )

    tool_ids = expand_math_tool_ids(
        tuple(part.strip() for part in args.tools.split(",") if part.strip())
    )
    specs = _tool_specs(tool_ids, include_bio=args.environment_socket is not None)
    context = ExecutionContext(
        session_id=args.session_id or f"mcp-bridge-{uuid.uuid4().hex[:12]}",
        timeout_s=args.timeout_s,
    )
    if endpoint is None:
        if "matlab_execute" in tool_ids:
            _clear_proxy_environment()
        bridge = _local_tool_bridge(
            tool_ids,
            specs=specs,
            max_tool_calls=args.max_tool_calls,
        )
    else:
        from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
            EnvironmentSocketToolBridge,
        )

        bridge = EnvironmentSocketToolBridge(endpoint)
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
        # The SDK's default pipe reader blocks an AnyIO worker on readline.
        # Cancellation leaves that thread waiting for client EOF at process exit.
        # Borrow the pipe without closing it, so SIGTERM can finish independently.
        stdin = None
        if os.name == "posix" and stat.S_ISFIFO(os.fstat(sys.stdin.fileno()).st_mode):
            stdin = _pipe_lines(sys.stdin.fileno())
        async with stdio_server(stdin=stdin) as (read_stream, write_stream):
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
