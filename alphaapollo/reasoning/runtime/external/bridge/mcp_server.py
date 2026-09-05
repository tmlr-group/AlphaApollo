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
import json
import uuid
from collections.abc import Mapping, Sequence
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
from alphaapollo.reasoning.runtime.external.bridge.content import mcp_content_blocks
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    BRIDGE_SERVER_NAME as SERVER_NAME,
)

__all__ = ["SERVER_NAME", "build_server", "main"]

_INSTRUCTIONS = (
    "AlphaApollo workspace tools. They run in an isolated sandbox rooted at /workspace, "
    "not in your own working directory, and that sandbox persists for this session."
)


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
        return get_tool_spec(tool_id)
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
) -> Server:
    """Build an MCP server that dispatches ``tool_ids`` through ``bridge``.

    ``tool_ids`` is resolved against the canonical catalog here, so an unknown or
    internal id fails at construction instead of at the first call.  It only
    decides what is advertised; whether a call is permitted remains the bridge's
    own allowlist, which the caller is expected to set to the same ids.
    """

    if isinstance(tool_ids, (str, bytes)) or not tool_ids:
        raise ValueError("tool_ids must be a non-empty sequence of tool ids")
    specs = tuple(
        _resolve_tool_spec(str(tool_id), environment_owned=environment_owned)
        for tool_id in tool_ids
    )
    for spec in specs:
        if not spec.model_visible:
            raise ValueError(f"tool {spec.tool_id!r} is internal and must not be bridged")

    server: Server = Server(name, instructions=_INSTRUCTIONS)
    # One sandbox serves the whole session, and an Environment steps exactly one
    # action at a time. Agents do issue parallel tool calls -- pi does it by
    # default -- so without this they race for the same backend and lose calls
    # to `sandbox_unavailable`.
    one_at_a_time = anyio.Lock()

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
        async with one_at_a_time:
            result = await anyio.to_thread.run_sync(bridge.dispatch, action, context)
        payload = result.observation_payload()
        return types.CallToolResult(
            content=_result_content(result, payload),
            structuredContent=payload,
            isError=not payload["ok"],
        )

    return server


def _result_content(
    result: Any, payload: Mapping[str, Any]
) -> list[types.TextContent | types.ImageContent]:
    """Map protocol-neutral bridge blocks onto the MCP SDK's content records."""

    content_blocks = getattr(result, "content_blocks", None)
    raw_blocks = (
        content_blocks()
        if callable(content_blocks)
        else ({"type": "text", "text": json.dumps(dict(payload), sort_keys=True)},)
    )
    projected: list[types.TextContent | types.ImageContent] = []
    for block in mcp_content_blocks(raw_blocks):
        if block["type"] == "text":
            projected.append(types.TextContent(type="text", text=block["text"]))
        else:
            projected.append(
                types.ImageContent(
                    type="image",
                    data=block["data"],
                    mimeType=block["mimeType"],
                )
            )
    return projected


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
    server = build_server(
        bridge,
        context,
        tool_ids=tool_ids,
        environment_owned=args.environment_socket is not None,
    )

    async def serve() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        bridge.close()


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
