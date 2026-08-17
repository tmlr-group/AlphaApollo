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

Calls run in the Podman workspace at ``/workspace``, not the agent's working
directory, and that sandbox persists for the process.  See
``docs/reasoning/external-agent-tool-bridge.md``.

``mcp`` is an optional extra; nothing imports this module eagerly.  Run it
directly to serve one client on stdio::

    python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server --tools read,bash
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from alphaapollo.common.environment.default.environment import ToolBridge
from alphaapollo.common.execution.tools.base import (
    PUBLIC_TOOL_IDS,
    ExecutionContext,
    ToolSpec,
    get_tool_spec,
)
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)

__all__ = ["SERVER_NAME", "build_server", "main"]

_INSTRUCTIONS = (
    "AlphaApollo workspace tools. They run in an isolated sandbox rooted at /workspace, "
    "not in your own working directory, and that sandbox persists for this session."
)


def build_server(
    bridge: ToolBridge,
    context: ExecutionContext,
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    specs: Sequence[ToolSpec] | None = None,
    name: str = SERVER_NAME,
) -> Server:
    """Build an MCP server that dispatches ``tool_ids`` through ``bridge``.

    ``tool_ids`` is resolved against the canonical catalog, or against explicitly
    injected runtime-local ``specs``.  An unknown or internal id therefore fails
    at construction instead of at the first call.  The selection only decides
    what is advertised; whether a call is permitted remains the bridge's own
    allowlist, which the caller is expected to set to the same ids.
    """

    if isinstance(tool_ids, (str, bytes)) or not tool_ids:
        raise ValueError("tool_ids must be a non-empty sequence of tool ids")
    requested_ids = tuple(str(tool_id) for tool_id in tool_ids)
    if specs is None:
        selected_specs = tuple(get_tool_spec(tool_id) for tool_id in requested_ids)
    else:
        if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
            raise TypeError("specs must be a sequence of ToolSpec records")
        supplied = tuple(specs)
        if any(not isinstance(spec, ToolSpec) for spec in supplied):
            raise TypeError("specs must contain ToolSpec records")
        by_id = {spec.tool_id: spec for spec in supplied}
        if len(by_id) != len(supplied):
            raise ValueError("specs must have unique tool ids")
        try:
            selected_specs = tuple(by_id[tool_id] for tool_id in requested_ids)
        except KeyError as exc:
            raise KeyError(f"unknown injected tool id: {exc.args[0]}") from exc
    for spec in selected_specs:
        if not spec.model_visible:
            raise ValueError(f"tool {spec.tool_id!r} is internal and must not be bridged")

    @asynccontextmanager
    async def bridge_lifespan(
        _: Server,
    ) -> AsyncIterator[concurrent.futures.ThreadPoolExecutor]:
        # A single worker preserves Environment's one-action-at-a-time contract.
        # A dedicated executor also avoids copying MCP's request context into an
        # AnyIO worker, which can prevent in-memory and stdio sessions from closing.
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="alphaapollo-mcp"
        ) as executor:
            yield executor

    server: Server = Server(name, instructions=_INSTRUCTIONS, lifespan=bridge_lifespan)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=spec.tool_id,
                description=spec.description,
                inputSchema=_thaw(spec.parameters),
            )
            for spec in selected_specs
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
        result = await _dispatch_in_worker(
            server.request_context.lifespan_context, bridge, action, context
        )
        payload = result.observation_payload()
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(payload, sort_keys=True))],
            structuredContent=payload,
            isError=not payload["ok"],
        )

    return server


async def _dispatch_in_worker(
    executor: concurrent.futures.ThreadPoolExecutor,
    bridge: ToolBridge,
    action: dict[str, Any],
    context: ExecutionContext,
) -> Any:
    """Run blocking dispatch without inheriting or depending on MCP context state."""

    future = executor.submit(bridge.dispatch, action, context)
    # Artifact persistence calls fsync. On some supported Python/filesystem
    # combinations that can delay the cross-thread wakeup used by wrap_future,
    # even though the worker has completed. Polling keeps the protocol responsive.
    while not future.done():
        await anyio.sleep(0.01)
    return future.result()


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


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
        bridge: ToolBridge = GatewayToolBridge(
            ToolGateway(), max_tool_calls=args.max_tool_calls, allowed_tool_ids=tool_ids
        )
    else:
        from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
            EnvironmentSocketToolBridge,
        )

        bridge = EnvironmentSocketToolBridge(args.environment_socket)
    server = build_server(bridge, context, tool_ids=tool_ids)

    async def serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        bridge.close()


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
