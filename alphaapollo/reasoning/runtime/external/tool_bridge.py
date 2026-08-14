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
*our* tools instead of its own is a protocol it already speaks.  MCP is that
protocol, and this module is the server half.

It deliberately adds no tool semantics.  A call is turned into the same
function-call action a model would emit and handed to the same
:class:`~alphaapollo.common.environment.default.environment.ToolBridge` a
``DefaultEnvironment`` uses, so the catalog, the execution policy, the sandbox,
the tool-call budget, the allowlist, and the observation payload are one
implementation rather than two that have to be kept in agreement.  What the
agent reads back is byte-for-byte the payload the native path puts inside
``<tool_response>``; only the envelope differs, because MCP has a structured
result channel and the native transcript does not.

Two consequences are worth stating plainly.

*MCP's own input validation is switched off.*  The catalog and the policy decide
what is a valid call.  A second validator could accept or reject differently and
quietly turn "the same tools" into "similar tools".

*The sandbox is not the agent's working directory.*  Calls execute in the
rootless Podman workspace at ``/workspace``, isolated from wherever the CLI was
launched, and files written through the bridge are invisible to the agent's own
native shell.  That separation is the point: it is what makes the bridged tool
surface reproducible.

The ``mcp`` package is an optional dependency (``pip install -e ".[mcp]"``);
nothing imports this module eagerly, so a run that never bridges never needs it.
It lives under Reasoning rather than beside the tools it serves because the
Common tree is the #186 contract surface and is asserted file-by-file; if that
issue later wants to own the server, moving it is a rename.

Run it directly to serve one client on stdio::

    python -m alphaapollo.reasoning.runtime.external.tool_bridge --tools read,bash
"""

from __future__ import annotations

import argparse
import json
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from alphaapollo.common.environment.default.environment import ToolBridge, ToolBridgeResult
from alphaapollo.common.execution.tools.base import (
    PUBLIC_TOOL_IDS,
    ExecutionContext,
    get_tool_spec,
)

__all__ = ["SERVER_NAME", "build_server", "main", "render_result", "serve_stdio"]

#: The name an MCP client sees, and the prefix in ``mcp__alphaapollo__<tool>``.
SERVER_NAME = "alphaapollo"

_INSTRUCTIONS = (
    "AlphaApollo workspace tools. They run in an isolated sandbox rooted at /workspace, "
    "not in your own working directory, and that sandbox persists for this session."
)


def build_server(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    name: str = SERVER_NAME,
) -> Server:
    """Build an MCP server that dispatches ``tool_ids`` through ``bridge``.

    ``tool_ids`` is resolved against the canonical catalog here, so an unknown or
    internal id fails at construction instead of at the first call.  It only
    decides what is advertised; whether a call is permitted remains the bridge's
    own allowlist, which the caller is expected to set to the same ids.
    """

    if not isinstance(bridge, ToolBridge):
        raise TypeError("bridge must implement dispatch(action, context)")
    if not isinstance(context, ExecutionContext):
        raise TypeError("context must be an ExecutionContext")
    if isinstance(tool_ids, (str, bytes)) or not isinstance(tool_ids, Sequence):
        raise TypeError("tool_ids must be a sequence of tool ids")
    specs = tuple(get_tool_spec(str(tool_id)) for tool_id in tool_ids)
    if not specs:
        raise ValueError("tool_ids must not be empty")
    for spec in specs:
        if not spec.model_visible:
            raise ValueError(f"tool {spec.tool_id!r} is internal and must not be bridged")

    server: Server = Server(name, instructions=_INSTRUCTIONS)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=spec.tool_id,
                description=spec.description,
                inputSchema=_thaw(spec.parameters),
            )
            for spec in specs
        ]

    # validate_input=False: see the module docstring -- catalog and policy decide.
    @server.call_tool(validate_input=False)
    async def call_tool(tool_id: str, arguments: dict[str, Any]) -> types.CallToolResult:
        action = {
            "id": f"mcp-{uuid.uuid4().hex[:12]}",
            "function": {"name": tool_id, "arguments": dict(arguments or {})},
        }
        # ``dispatch`` spawns and waits on a container, so it must not block the
        # event loop that is still serving this client.
        result = await anyio.to_thread.run_sync(bridge.dispatch, action, context)
        return render_result(result)

    return server


def render_result(result: ToolBridgeResult) -> types.CallToolResult:
    """Wrap the canonical observation payload in an MCP result."""

    if not isinstance(result, ToolBridgeResult):
        raise TypeError("result must be a ToolBridgeResult")
    payload = result.observation_payload()
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload, sort_keys=True))],
        structuredContent=payload,
        isError=not payload["ok"],
    )


async def serve_stdio(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    name: str = SERVER_NAME,
) -> None:
    """Serve one MCP client over stdin/stdout until it disconnects."""

    server = build_server(bridge, context, tool_ids=tool_ids, name=name)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.reasoning.runtime.external.tool_bridge",
        description="Serve AlphaApollo workspace tools to an MCP client over stdio.",
    )
    parser.add_argument(
        "--tools",
        default=",".join(PUBLIC_TOOL_IDS),
        help="comma-separated tool ids to advertise and permit (default: every public tool)",
    )
    parser.add_argument("--session-id", default=None, help="execution session id")
    parser.add_argument("--actor", default="solver", help="execution actor")
    parser.add_argument("--mode", default="default", help="execution mode")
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Serve on stdio with one sandbox shared by every call in this process."""

    from alphaapollo.common.environment.default.environment import GatewayToolBridge
    from alphaapollo.common.execution.session import ToolGateway

    args = _parse_args(argv)
    tool_ids = tuple(part.strip() for part in args.tools.split(",") if part.strip())
    context = ExecutionContext(
        session_id=args.session_id or f"mcp-bridge-{uuid.uuid4().hex[:12]}",
        actor=args.actor,
        mode=args.mode,
        timeout_s=args.timeout_s,
    )
    bridge = GatewayToolBridge(
        ToolGateway(),
        max_tool_calls=args.max_tool_calls,
        allowed_tool_ids=tool_ids,
    )
    try:
        anyio.run(lambda: serve_stdio(bridge, context, tool_ids=tool_ids))
    finally:
        bridge.close()


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
