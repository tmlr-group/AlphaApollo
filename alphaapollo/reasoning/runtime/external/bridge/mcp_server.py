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

"""Serve AlphaApollo-owned tools over standard MCP JSON-RPC.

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

The canonical isolated path terminates MCP on the trusted host over an
authenticated task socket. A small stdio relay lets an upstream agent use its
ordinary MCP stdio client without moving Environment semantics into the
sandbox. The original in-process/stdio SDK server remains available for host
and Podman compatibility.

``mcp`` is an optional extra. The task-socket endpoint and relay use only the
base package; the legacy SDK server imports ``mcp`` only when it is built. Run
that compatibility server directly::

    python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server --tools read,bash
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, BinaryIO

if TYPE_CHECKING:
    from mcp.server.lowlevel import Server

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
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    mcp_tool_schema_sha256,
)
from alphaapollo.reasoning.runtime.external.bridge.task_socket import (
    MAX_TASK_SOCKET_MESSAGE_BYTES,
    AuthenticatedTaskSocketClient,
)

__all__ = [
    "MCP_PROTOCOL_VERSION",
    "SERVER_NAME",
    "MCPTaskSocketEndpoint",
    "build_server",
    "main",
    "serve_stdio_task_socket",
]

# Must match the latest version supported by the repository's bounded
# ``mcp>=1.27,<2`` line (1.29.1 in requirements/robotics/uv.lock).
MCP_PROTOCOL_VERSION = "2025-11-25"
_JSON_RPC_VERSION = "2.0"
_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602
_TOOL_TRANSACTION_BUSY = -32000
_DELIVERY_ACK_METHOD = "alphaapollo/tool-result-delivered"
_DELIVERY_ACK_OK = "ok"
_DELIVERY_ACK_FAILED = "failed"

_INSTRUCTIONS = (
    "AlphaApollo workspace tools. They run in an isolated sandbox rooted at /workspace, "
    "not in your own working directory, and that sandbox persists for this session."
)


@dataclass
class _MCPToolTransaction:
    """One Episode action from dispatch admission through delivery settlement."""

    token: object
    request_id: Any
    action_attempted: bool | None = None
    response_sent: bool = False
    settling: bool = False


class MCPTaskSocketEndpoint:
    """Connection factory for the trusted MCP endpoint on one task socket.

    Tool schemas are resolved once and exposed byte-for-byte on every
    connection. One endpoint-wide transaction remains owned from dispatch
    admission through the matching delivery acknowledgement because one
    Environment owns one Episode and a retry before settlement may repeat a
    physical action.
    """

    def __init__(
        self,
        bridge: ToolBridge,
        context: ExecutionContext,
        *,
        tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
        name: str = SERVER_NAME,
        environment_owned: bool = False,
    ) -> None:
        if not callable(getattr(bridge, "dispatch", None)):
            raise TypeError("MCP task socket bridge must expose dispatch()")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("MCP task socket server name must be non-empty")
        self._bridge = bridge
        self._context = context
        self._name = name
        self._specs = _resolve_tool_specs(
            tool_ids,
            environment_owned=environment_owned,
        )
        self._tool_ids = frozenset(spec.tool_id for spec in self._specs)
        self._tools = tuple(_tool_record(spec) for spec in self._specs)
        self._schema_sha256 = mcp_tool_schema_sha256(self._tools)
        self._transaction_lock = threading.Lock()
        self._active_transaction: _MCPToolTransaction | None = None

    @property
    def tools(self) -> tuple[dict[str, Any], ...]:
        return tuple(_thaw(tool) for tool in self._tools)

    @property
    def schema_sha256(self) -> str:
        return self._schema_sha256

    def open_connection(self) -> _MCPTaskSocketSession:
        """Return a fresh MCP initialization state machine for one client."""

        return _MCPTaskSocketSession(self)

    def _call_tool(
        self,
        transaction_token: object,
        tool_id: str,
        arguments: Mapping[str, Any],
    ) -> dict[str, Any]:
        action = {
            "id": f"mcp-{uuid.uuid4().hex[:12]}",
            "function": {"name": tool_id, "arguments": dict(arguments)},
        }
        # Once dispatch starts, a backend may move the robot before raising.
        # Mark that uncertainty first; a normal result replaces it with the
        # bridge's authoritative action_attempted value.
        self._record_action_attempted(transaction_token, True)
        result = self._bridge.dispatch(action, self._context)
        attempted = bool(getattr(result, "action_attempted", False))
        self._record_action_attempted(transaction_token, attempted)
        payload = result.observation_payload()
        if not isinstance(payload, Mapping):
            raise TypeError("MCP tool bridge returned a non-mapping observation payload")
        payload_record = dict(payload)
        return {
            "content": _json_result_content(result, payload_record),
            "structuredContent": payload_record,
            "isError": not bool(payload_record.get("ok", False)),
        }

    def _begin_tool_transaction(self, request_id: Any) -> object | None:
        """Claim the Episode action boundary, or reject an overlapping call.

        Waiting here would let a disconnected peer remain queued without any
        transport thread available to cancel it. Fail fast so no action can be
        dispatched later for a peer that is no longer receiving results.
        """

        with self._transaction_lock:
            if self._active_transaction is not None:
                return None
            token = object()
            self._active_transaction = _MCPToolTransaction(
                token=token,
                request_id=request_id,
            )
            return token

    def _record_action_attempted(self, token: object, attempted: bool) -> None:
        with self._transaction_lock:
            transaction = self._owned_transaction_locked(token)
            if transaction.settling:
                raise RuntimeError("MCP tool transaction is already settling")
            transaction.action_attempted = attempted

    def _mark_tool_response_sent(self, token: object) -> None:
        with self._transaction_lock:
            transaction = self._owned_transaction_locked(token)
            if transaction.action_attempted is None:
                raise RuntimeError("MCP tool response was sent before dispatch completed")
            if transaction.settling:
                raise RuntimeError("MCP tool transaction is already settling")
            transaction.response_sent = True

    def _transaction_request_id(self, token: object) -> Any:
        with self._transaction_lock:
            return self._owned_transaction_locked(token).request_id

    def _finish_tool_transaction(
        self,
        token: object,
        *,
        delivered: bool,
        failure: BaseException | None = None,
    ) -> None:
        """Settle one owned transaction, releasing it after bridge callbacks.

        The transaction remains visible while a callback latches terminal
        Environment state. An overlapping connection therefore cannot dispatch
        between a delivery failure and the fail-closed latch it causes.
        """

        if delivered == (failure is not None):
            raise ValueError("exactly one MCP delivery outcome must be provided")
        with self._transaction_lock:
            transaction = self._owned_transaction_locked(token)
            if transaction.settling:
                raise RuntimeError("MCP tool transaction is already settling")
            if delivered and not transaction.response_sent:
                raise RuntimeError("MCP tool delivery was acknowledged before its response")
            transaction.settling = True
            attempted = transaction.action_attempted
        try:
            if delivered:
                if attempted is None:
                    raise RuntimeError("MCP tool delivery completed before dispatch")
                self._response_sent(action_attempted=attempted)
            elif attempted is not None:
                assert failure is not None
                self._delivery_failed(failure, action_attempted=attempted)
        finally:
            with self._transaction_lock:
                if self._active_transaction is transaction:
                    self._active_transaction = None

    def _owned_transaction_locked(self, token: object) -> _MCPToolTransaction:
        transaction = self._active_transaction
        if transaction is None or transaction.token is not token:
            raise RuntimeError("MCP tool transaction is not owned by this connection")
        return transaction

    def _response_sent(self, *, action_attempted: bool) -> None:
        method = getattr(self._bridge, "task_response_sent", None)
        if callable(method):
            method(action_attempted=action_attempted)

    def _delivery_failed(self, exc: BaseException, *, action_attempted: bool) -> None:
        method = getattr(self._bridge, "task_delivery_failed", None)
        if callable(method):
            method(exc, action_attempted=action_attempted)


class _MCPTaskSocketSession:
    """The standard MCP JSON-RPC state belonging to one authenticated peer."""

    def __init__(self, endpoint: MCPTaskSocketEndpoint) -> None:
        self._endpoint = endpoint
        self._initialized = False
        self._client_ready = False
        self._tool_transaction: object | None = None

    def handle_message(self, message: Mapping[str, Any]) -> Mapping[str, Any] | None:
        request_id = _request_id(message)
        if message.get("jsonrpc") != _JSON_RPC_VERSION:
            return _json_rpc_error(request_id, _INVALID_REQUEST, "Invalid JSON-RPC request")
        if "id" in message and not _valid_request_id(message.get("id")):
            return _json_rpc_error(None, _INVALID_REQUEST, "Invalid JSON-RPC request id")
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _json_rpc_error(request_id, _INVALID_REQUEST, "Invalid JSON-RPC method")
        params = message.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return _json_rpc_error(request_id, _INVALID_PARAMS, "MCP params must be an object")
        is_notification = "id" not in message

        if method == "initialize":
            if is_notification:
                raise ValueError("MCP initialize must be a JSON-RPC request")
            if self._initialized:
                return _json_rpc_error(request_id, _INVALID_REQUEST, "MCP is already initialized")
            invalid_initialize = _invalid_initialize_params(params)
            if invalid_initialize is not None:
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    invalid_initialize,
                )
            self._initialized = True
            return _json_rpc_result(
                request_id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self._endpoint._name, "version": "1"},
                    "instructions": _INSTRUCTIONS,
                },
            )

        if method == "notifications/initialized":
            if not is_notification:
                return _json_rpc_error(
                    request_id,
                    _INVALID_REQUEST,
                    "notifications/initialized must not carry an id",
                )
            if not self._initialized or self._client_ready:
                raise ValueError("MCP initialized notification is out of sequence")
            if set(params) - {"_meta"}:
                raise ValueError("MCP initialized notification has unknown params")
            metadata = params.get("_meta")
            if "_meta" in params and not isinstance(metadata, Mapping):
                raise ValueError("MCP initialized notification _meta must be an object")
            self._client_ready = True
            return None

        if not self._client_ready:
            if is_notification:
                raise ValueError("MCP notification arrived before initialization completed")
            return _json_rpc_error(request_id, _INVALID_REQUEST, "MCP is not initialized")

        if self._tool_transaction is not None and method != _DELIVERY_ACK_METHOD:
            self._fail_pending_delivery(
                RuntimeError(
                    "MCP relay sent another message before acknowledging tool-result delivery"
                )
            )
            raise ValueError("MCP tool-result delivery acknowledgement is missing")

        if method == _DELIVERY_ACK_METHOD:
            return self._handle_delivery_ack(
                is_notification=is_notification,
                params=params,
                ack_request_id=request_id,
            )

        if method == "ping":
            if is_notification:
                raise ValueError("MCP ping must be a JSON-RPC request")
            if params:
                return _json_rpc_error(request_id, _INVALID_PARAMS, "MCP ping params must be empty")
            return _json_rpc_result(request_id, {})

        if method == "tools/list":
            if is_notification:
                raise ValueError("MCP tools/list must be a JSON-RPC request")
            if set(params) - {"cursor", "_meta"}:
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    "MCP tools/list has unknown params",
                )
            metadata = params.get("_meta")
            if "_meta" in params and not isinstance(metadata, Mapping):
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    "MCP tools/list _meta must be an object",
                )
            cursor = params.get("cursor")
            if cursor is not None:
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    "MCP tool catalog is not paginated",
                )
            return _json_rpc_result(
                request_id,
                {
                    "tools": self._endpoint.tools,
                    "_meta": {
                        "alphaapollo/schema_sha256": self._endpoint.schema_sha256,
                    },
                },
            )

        if method == "tools/call":
            if is_notification:
                raise ValueError("MCP tools/call must be a JSON-RPC request")
            unknown = set(params) - {"name", "arguments", "_meta"}
            if unknown:
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    f"MCP tools/call has unknown params: {sorted(unknown)}",
                )
            tool_id = params.get("name")
            arguments = params.get("arguments", {})
            metadata = params.get("_meta")
            if not isinstance(tool_id, str) or not tool_id:
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    "MCP tools/call requires a non-empty name",
                )
            if not isinstance(arguments, Mapping):
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    "MCP tools/call arguments must be an object",
                )
            if metadata is not None and not isinstance(metadata, Mapping):
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    "MCP tools/call _meta must be an object",
                )
            if tool_id not in self._endpoint._tool_ids:
                return _json_rpc_error(
                    request_id,
                    _INVALID_PARAMS,
                    f"MCP tool {tool_id!r} is not in this Episode catalog",
                )
            transaction = self._endpoint._begin_tool_transaction(request_id)
            if transaction is None:
                return _json_rpc_error(
                    request_id,
                    _TOOL_TRANSACTION_BUSY,
                    "Another MCP tool result is awaiting delivery acknowledgement",
                )
            self._tool_transaction = transaction
            try:
                result = self._endpoint._call_tool(transaction, tool_id, arguments)
            except BaseException as exc:  # noqa: BLE001 - release the Episode boundary
                self._fail_pending_delivery(exc)
                raise
            return _json_rpc_result(request_id, result)

        if is_notification:
            raise ValueError(f"unknown MCP notification {method!r}")
        return _json_rpc_error(request_id, _METHOD_NOT_FOUND, f"Unknown MCP method {method!r}")

    def response_sent(
        self,
        request: Mapping[str, Any],
        _response: Mapping[str, Any],
    ) -> None:
        transaction = self._tool_transaction
        if request.get("method") != "tools/call" or transaction is None:
            return
        self._endpoint._mark_tool_response_sent(transaction)

    def delivery_failed(
        self,
        request: Mapping[str, Any],
        _response: Mapping[str, Any],
        exc: BaseException,
    ) -> None:
        if request.get("method") != "tools/call":
            return
        self._fail_pending_delivery(exc)

    def close(self) -> None:
        self._fail_pending_delivery(
            RuntimeError("MCP relay closed before confirming tool-result delivery")
        )

    def _handle_delivery_ack(
        self,
        *,
        is_notification: bool,
        params: Mapping[str, Any],
        ack_request_id: Any,
    ) -> Mapping[str, Any]:
        if is_notification:
            self._fail_pending_delivery(
                RuntimeError("MCP relay sent an unconfirmed delivery acknowledgement")
            )
            raise ValueError("MCP tool-result delivery acknowledgement must be a request")
        if set(params) != {"requestId", "status"}:
            self._fail_pending_delivery(
                RuntimeError("MCP relay sent a malformed delivery acknowledgement")
            )
            raise ValueError("MCP tool-result delivery acknowledgement is malformed")
        acknowledged_id = params.get("requestId")
        status = params.get("status")
        if not _valid_request_id(acknowledged_id) or status not in {
            _DELIVERY_ACK_OK,
            _DELIVERY_ACK_FAILED,
        }:
            self._fail_pending_delivery(
                RuntimeError("MCP relay sent an invalid delivery acknowledgement")
            )
            raise ValueError("MCP tool-result delivery acknowledgement is invalid")
        transaction = self._tool_transaction
        if transaction is None:
            # A tools/call rejected before dispatch has no action boundary to
            # acknowledge. The relay cannot know that from the standard MCP
            # response alone, so its otherwise-valid private ACK is harmless.
            return _json_rpc_result(ack_request_id, {})
        if acknowledged_id != self._endpoint._transaction_request_id(transaction):
            self._fail_pending_delivery(
                RuntimeError("MCP relay acknowledged the wrong tool result")
            )
            raise ValueError("MCP tool-result delivery acknowledgement id does not match")
        self._tool_transaction = None
        if status == _DELIVERY_ACK_OK:
            self._endpoint._finish_tool_transaction(transaction, delivered=True)
        else:
            self._endpoint._finish_tool_transaction(
                transaction,
                delivered=False,
                failure=RuntimeError(
                    "MCP relay could not deliver the tool result to its stdio client"
                ),
            )
        return _json_rpc_result(ack_request_id, {})

    def _fail_pending_delivery(self, exc: BaseException) -> None:
        transaction = self._tool_transaction
        self._tool_transaction = None
        if transaction is not None:
            self._endpoint._finish_tool_transaction(
                transaction,
                delivered=False,
                failure=exc,
            )


def _json_rpc_result(request_id: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": _JSON_RPC_VERSION, "id": request_id, "result": dict(result)}


def _json_rpc_error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": _JSON_RPC_VERSION,
        "id": request_id,
        "error": {"code": code, "message": message},
    }


def _request_id(message: Mapping[str, Any]) -> Any:
    request_id = message.get("id")
    return request_id if _valid_request_id(request_id) else None


def _valid_request_id(value: Any) -> bool:
    return (
        isinstance(value, str)
        or (isinstance(value, int) and not isinstance(value, bool))
        or (isinstance(value, float) and math.isfinite(value) and value.is_integer())
    )


def _invalid_initialize_params(params: Mapping[str, Any]) -> str | None:
    """Return the first MCP initialize schema violation, if any.

    ``ClientCapabilities`` is intentionally extensible, so unknown capability
    names remain valid. Known fields still need their 2025-11-25 schema types;
    otherwise a malformed peer could complete the handshake and reach an
    Environment action before the protocol error was noticed.
    """

    protocol_version = params.get("protocolVersion")
    if not isinstance(protocol_version, str) or not protocol_version:
        return "MCP initialize requires protocolVersion"

    capabilities = params.get("capabilities")
    if not isinstance(capabilities, Mapping):
        return "MCP initialize capabilities must be an object"
    if not _valid_client_capabilities(capabilities):
        return "MCP initialize capabilities do not match the MCP schema"

    client_info = params.get("clientInfo")
    if not isinstance(client_info, Mapping):
        return "MCP initialize clientInfo must be an object"
    if not _valid_implementation(client_info):
        return "MCP initialize clientInfo does not match the MCP schema"

    if "_meta" in params:
        metadata = params.get("_meta")
        if not isinstance(metadata, Mapping):
            return "MCP initialize _meta must be an object"
        progress_token = metadata.get("progressToken")
        if "progressToken" in metadata and not _valid_request_id(progress_token):
            return "MCP initialize _meta progressToken must be a string or integer"
    return None


def _valid_client_capabilities(capabilities: Mapping[str, Any]) -> bool:
    experimental = capabilities.get("experimental")
    if "experimental" in capabilities and (
        not isinstance(experimental, Mapping)
        or any(not isinstance(value, Mapping) for value in experimental.values())
    ):
        return False

    roots = capabilities.get("roots")
    if "roots" in capabilities and not _mapping_with_optional_types(
        roots,
        {"listChanged": bool},
    ):
        return False

    for name, fields in (
        ("sampling", {"context": Mapping, "tools": Mapping}),
        ("elicitation", {"form": Mapping, "url": Mapping}),
    ):
        value = capabilities.get(name)
        if name in capabilities and not _mapping_with_optional_types(value, fields):
            return False

    tasks = capabilities.get("tasks")
    if "tasks" not in capabilities:
        return True
    if not _mapping_with_optional_types(
        tasks,
        {"list": Mapping, "cancel": Mapping, "requests": Mapping},
    ):
        return False
    requests = tasks.get("requests")
    if "requests" not in tasks:
        return True
    if not _mapping_with_optional_types(
        requests,
        {"sampling": Mapping, "elicitation": Mapping},
    ):
        return False
    sampling = requests.get("sampling")
    if "sampling" in requests and not _mapping_with_optional_types(
        sampling,
        {"createMessage": Mapping},
    ):
        return False
    elicitation = requests.get("elicitation")
    return "elicitation" not in requests or _mapping_with_optional_types(
        elicitation,
        {"create": Mapping},
    )


def _mapping_with_optional_types(
    value: Any,
    fields: Mapping[str, type],
) -> bool:
    if not isinstance(value, Mapping):
        return False
    return all(
        name not in value or isinstance(value[name], expected) for name, expected in fields.items()
    )


def _valid_implementation(client_info: Mapping[str, Any]) -> bool:
    if not all(isinstance(client_info.get(name), str) for name in ("name", "version")):
        return False
    if any(
        name in client_info and not isinstance(client_info[name], str)
        for name in ("title", "description", "websiteUrl")
    ):
        return False
    icons = client_info.get("icons")
    if "icons" not in client_info:
        return True
    if isinstance(icons, (str, bytes)) or not isinstance(icons, Sequence):
        return False
    return all(_valid_icon(icon) for icon in icons)


def _valid_icon(icon: Any) -> bool:
    if not isinstance(icon, Mapping) or not isinstance(icon.get("src"), str):
        return False
    if "mimeType" in icon and not isinstance(icon["mimeType"], str):
        return False
    sizes = icon.get("sizes")
    if "sizes" in icon and (
        isinstance(sizes, (str, bytes))
        or not isinstance(sizes, Sequence)
        or any(not isinstance(size, str) for size in sizes)
    ):
        return False
    theme = icon.get("theme")
    return "theme" not in icon or (isinstance(theme, str) and theme in {"light", "dark"})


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


def _resolve_tool_specs(
    tool_ids: Sequence[str],
    *,
    environment_owned: bool,
) -> tuple[ToolSpec, ...]:
    if isinstance(tool_ids, (str, bytes)) or not tool_ids:
        raise ValueError("tool_ids must be a non-empty sequence of tool ids")
    specs = tuple(
        _resolve_tool_spec(str(tool_id), environment_owned=environment_owned)
        for tool_id in tool_ids
    )
    seen: set[str] = set()
    for spec in specs:
        if not spec.model_visible:
            raise ValueError(f"tool {spec.tool_id!r} is internal and must not be bridged")
        if spec.tool_id in seen:
            raise ValueError(f"tool_ids contains duplicate id {spec.tool_id!r}")
        seen.add(spec.tool_id)
    return specs


def _tool_record(spec: ToolSpec) -> dict[str, Any]:
    return {
        "name": spec.tool_id,
        "description": spec.description,
        "inputSchema": _thaw(spec.parameters),
    }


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

    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server

    specs = _resolve_tool_specs(tool_ids, environment_owned=environment_owned)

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


def _result_content(result: Any, payload: Mapping[str, Any]) -> list[Any]:
    """Map protocol-neutral bridge blocks onto the MCP SDK's content records."""

    from mcp import types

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


def _json_result_content(result: Any, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Map bridge blocks to their standard MCP JSON representation."""

    content_blocks = getattr(result, "content_blocks", None)
    raw_blocks = (
        content_blocks()
        if callable(content_blocks)
        else (
            {
                "type": "text",
                "text": json.dumps(dict(payload), sort_keys=True),
            },
        )
    )
    return [dict(block) for block in mcp_content_blocks(raw_blocks)]


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw(item) for item in value]
    return value


def serve_stdio_task_socket(
    descriptor_path: str,
    *,
    episode_id: str,
    input_stream: BinaryIO | None = None,
    output_stream: BinaryIO | None = None,
) -> None:
    """Relay standard MCP JSON-RPC lines between stdio and a task socket.

    The relay neither wraps nor dispatches agent-facing MCP messages.
    Authentication is completed before the loop starts, and ordinary requests
    and responses are forwarded unchanged. After a tool result is flushed to
    stdio, the relay completes one private request on the task UDS so the host
    can distinguish final-hop delivery from a relay crash. That receipt never
    reaches the MCP stdio client.
    """

    source = sys.stdin.buffer if input_stream is None else input_stream
    destination = sys.stdout.buffer if output_stream is None else output_stream
    with AuthenticatedTaskSocketClient(
        descriptor_path,
        expected_episode_id=episode_id,
    ) as client:
        while True:
            raw = source.readline(MAX_TASK_SOCKET_MESSAGE_BYTES + 1)
            if not raw:
                return
            if len(raw) > MAX_TASK_SOCKET_MESSAGE_BYTES or not raw.endswith(b"\n"):
                _write_stdio_message(
                    destination,
                    _json_rpc_error(None, _PARSE_ERROR, "MCP stdio frame is malformed"),
                )
                raise ValueError("MCP stdio frame exceeds its limit or is truncated")
            try:
                message = json.loads(
                    raw,
                    parse_constant=_reject_json_constant,
                    object_pairs_hook=_reject_duplicate_object_keys,
                )
            except (UnicodeDecodeError, ValueError) as exc:
                _write_stdio_message(
                    destination,
                    _json_rpc_error(None, _PARSE_ERROR, "MCP stdio frame is not valid JSON"),
                )
                raise ValueError("MCP stdio frame is not valid JSON") from exc
            if not isinstance(message, dict):
                _write_stdio_message(
                    destination,
                    _json_rpc_error(None, _INVALID_REQUEST, "MCP message must be an object"),
                )
                raise TypeError("MCP stdio message must be a JSON object")
            client.send_message(message)
            if "id" not in message:
                continue
            response = client.receive_message()
            if response.get("jsonrpc") != _JSON_RPC_VERSION:
                raise RuntimeError("task socket returned a non-JSON-RPC MCP response")
            if response.get("id") != message.get("id"):
                raise RuntimeError("task socket MCP response id does not match its request")
            try:
                _write_stdio_message(destination, response)
            except BaseException:  # noqa: BLE001 - preserve the final-hop failure
                if message.get("method") == "tools/call":
                    try:
                        _send_delivery_ack(
                            client,
                            message.get("id"),
                            status=_DELIVERY_ACK_FAILED,
                        )
                    except BaseException:
                        # Closing the authenticated connection is itself a
                        # negative acknowledgement for any pending action.
                        pass
                raise
            if message.get("method") == "tools/call":
                _send_delivery_ack(
                    client,
                    message.get("id"),
                    status=_DELIVERY_ACK_OK,
                )


def _write_stdio_message(destination: BinaryIO, message: Mapping[str, Any]) -> None:
    encoded = json.dumps(
        dict(message),
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(encoded) + 1 > MAX_TASK_SOCKET_MESSAGE_BYTES:
        raise ValueError("MCP stdio response exceeds the task-socket byte limit")
    payload = encoded + b"\n"
    written = destination.write(payload)
    if written != len(payload):
        raise OSError("MCP stdio client accepted only part of a response")
    destination.flush()


def _send_delivery_ack(
    client: AuthenticatedTaskSocketClient,
    request_id: Any,
    *,
    status: str,
) -> None:
    acknowledgement = _delivery_ack_record(request_id, status=status)
    response = client.request(acknowledgement)
    if (
        response.get("jsonrpc") != _JSON_RPC_VERSION
        or response.get("id") != acknowledgement["id"]
        or response.get("result") != {}
    ):
        raise RuntimeError("task socket rejected the MCP delivery acknowledgement")


def _delivery_ack_record(request_id: Any, *, status: str) -> dict[str, Any]:
    """Return the task-UDS-only acknowledgement for one stdio delivery."""

    if status not in {_DELIVERY_ACK_OK, _DELIVERY_ACK_FAILED}:
        raise ValueError("unsupported MCP delivery acknowledgement status")
    return {
        "jsonrpc": _JSON_RPC_VERSION,
        "id": f"alphaapollo-delivery-{uuid.uuid4().hex}",
        "method": _DELIVERY_ACK_METHOD,
        "params": {"requestId": request_id, "status": status},
    }


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _reject_duplicate_object_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record: dict[str, Any] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate JSON object key {key!r}")
        record[key] = value
    return record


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
    parser.add_argument(
        "--task-socket",
        default=None,
        help="relay stdio to this authenticated Runtime-owned task socket descriptor",
    )
    parser.add_argument(
        "--episode-id",
        default=None,
        help="expected Episode owner for --task-socket authentication",
    )
    args = parser.parse_args(argv)

    if (args.task_socket is None) != (args.episode_id is None):
        parser.error("--task-socket and --episode-id must be provided together")
    if args.task_socket is not None:
        if args.environment_socket is not None:
            parser.error("--task-socket and --environment-socket are mutually exclusive")
        if args.timeout_s is not None or args.max_tool_calls is not None:
            parser.error("task-socket limits belong to the Runtime-owned Environment")
        serve_stdio_task_socket(args.task_socket, episode_id=args.episode_id)
        return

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
        from mcp.server.stdio import stdio_server

        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        import anyio

        anyio.run(serve)
    finally:
        bridge.close()


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()
