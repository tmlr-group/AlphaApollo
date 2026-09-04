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

"""Declare MCP servers once, hand them to whichever agent CLI is running.

The three agents reach MCP three different ways -- Claude Code takes a JSON
document, Codex takes dotted TOML overrides, and pi has no client at all -- so
one declaration here saves writing the same wiring three times and keeping the
copies honest.  It is the canonical ``mcpServers`` shape used across the MCP
ecosystem, so a third-party server joins a run with no code change; AlphaApollo's
own tool bridge is one entry produced by :func:`alphaapollo_bridge`.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS

__all__ = [
    "BRIDGE_INSTRUCTIONS",
    "BRIDGE_MODULE",
    "BRIDGE_SERVER_NAME",
    "alphaapollo_bridge",
    "canonical_mcp_tool_catalog",
    "claude_mcp_config",
    "codex_config_overrides",
    "mcp_tool_schema_sha256",
    "normalize_mcp_servers",
]

#: The module a bridged agent spawns; kept here so the wiring names it once.
BRIDGE_MODULE = "alphaapollo.reasoning.runtime.external.bridge.mcp_server"

#: The server name an MCP client sees, and the prefix in ``mcp__alphaapollo__*``.
#: Declared here rather than in the server so composition can name it without
#: importing the optional ``mcp`` dependency.
BRIDGE_SERVER_NAME = "alphaapollo"

#: The trusted description advertised during MCP initialize. Codex preserves
#: this text as the model-visible namespace description, so the model proxy
#: validates this same canonical value.
BRIDGE_INSTRUCTIONS = (
    "AlphaApollo workspace tools. They run in an isolated sandbox rooted at /workspace, "
    "not in your own working directory, and that sandbox persists for this session."
)

_STDIO_KEYS = frozenset({"command", "args", "env"})
_HTTP_KEYS = frozenset({"url", "headers"})


def alphaapollo_bridge(
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    timeout_s: float | None = None,
    max_tool_calls: int | None = None,
    environment_socket: str | None = None,
    task_socket: str | None = None,
    episode_id: str | None = None,
) -> dict[str, Any]:
    """Return the stdio server declaration for AlphaApollo's own tool bridge.

    ``sys.executable`` is the interpreter because the agent CLI inherits the
    operator's ``PATH``, not this process's virtualenv; a bare ``python`` there
    can easily be one without AlphaApollo installed.
    """

    if isinstance(tool_ids, (str, bytes)) or not tool_ids:
        raise ValueError("tool_ids must be a non-empty sequence of tool ids")
    if (task_socket is None) != (episode_id is None):
        raise ValueError("task_socket and episode_id must be provided together")
    if task_socket is not None:
        if not isinstance(task_socket, str) or not task_socket.strip():
            raise ValueError("task_socket must be a non-empty string when provided")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string when task_socket is provided")
        if environment_socket is not None:
            raise ValueError("task_socket and environment_socket are mutually exclusive")
        if timeout_s is not None or max_tool_calls is not None:
            raise ValueError("task-socket limits belong to the Runtime-owned Environment")
        return {
            "command": sys.executable,
            "args": [
                "-m",
                BRIDGE_MODULE,
                "--task-socket",
                task_socket,
                "--episode-id",
                episode_id,
            ],
        }
    args = ["-m", BRIDGE_MODULE, "--tools", ",".join(str(name) for name in tool_ids)]
    if timeout_s is not None:
        args.extend(("--timeout-s", str(float(timeout_s))))
    if max_tool_calls is not None:
        args.extend(("--max-tool-calls", str(int(max_tool_calls))))
    if environment_socket is not None:
        if not isinstance(environment_socket, str) or not environment_socket.strip():
            raise ValueError("environment_socket must be a non-empty string when provided")
        if timeout_s is not None or max_tool_calls is not None:
            raise ValueError("Environment-owned limits cannot also be declared on the MCP bridge")
        args.extend(("--environment-socket", environment_socket))
    return {"command": sys.executable, "args": args}


def canonical_mcp_tool_catalog(tools: Sequence[Mapping[str, Any]]) -> bytes:
    """Return a canonical JSON projection of one MCP tool catalog.

    MCP treats the tool array as a catalog rather than an ordered program, so
    names are sorted before hashing. Mapping key order, immutable mapping
    wrappers, and tuple/list representation therefore cannot change identity;
    every result-affecting field still remains in the digest.
    """

    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise TypeError("MCP tools must be a sequence of mappings")
    normalized: list[dict[str, Any]] = []
    names: set[str] = set()
    for index, tool in enumerate(tools):
        if not isinstance(tool, Mapping):
            raise TypeError(f"MCP tool {index} must be a mapping")
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"MCP tool {index} has no non-empty name")
        if name in names:
            raise ValueError(f"MCP tool catalog contains duplicate name {name!r}")
        names.add(name)
        normalized.append(_canonical_json_mapping(tool, where=f"MCP tool {name!r}"))
    normalized.sort(key=lambda tool: tool["name"])
    return json.dumps(
        normalized,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def mcp_tool_schema_sha256(tools: Sequence[Mapping[str, Any]]) -> str:
    """Return the stable SHA-256 identity of an exact MCP tool catalog."""

    return hashlib.sha256(canonical_mcp_tool_catalog(tools)).hexdigest()


def normalize_mcp_servers(servers: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Validate a declaration map so a typo fails here, not inside the agent.

    Each entry is either stdio (``command`` plus optional ``args`` / ``env``) or
    HTTP (``url`` plus optional ``headers``).  Mixing the two is rejected rather
    than resolved by precedence, because which transport was meant is exactly
    what a reader would have to guess.
    """

    if servers is None:
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for name, spec in servers.items():
        unknown = set(spec) - _STDIO_KEYS - _HTTP_KEYS
        if unknown:
            raise ValueError(f"mcp_servers[{name!r}] has unknown keys: {sorted(unknown)}")
        if ("command" in spec) == ("url" in spec):
            raise ValueError(f"mcp_servers[{name!r}] must declare exactly one of command, url")
        normalized[name] = {
            key: _leaf(value, f"mcp_servers[{name!r}].{key}")
            for key, value in spec.items()
            if value is not None
        }
    return normalized


def claude_mcp_config(servers: Mapping[str, Mapping[str, Any]]) -> str:
    """Render the JSON document Claude Code's ``--mcp-config`` accepts inline."""

    return json.dumps({"mcpServers": dict(servers)}, sort_keys=True)


def codex_config_overrides(servers: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Render Codex ``-c key=value`` overrides for the same declarations.

    Every leaf is emitted as its own dotted override with a JSON-encoded value.
    JSON scalars and string arrays are valid TOML, which is what Codex parses,
    and flattening maps this way avoids hand-writing TOML inline tables.
    """

    overrides: list[str] = []
    for name, spec in servers.items():
        for key, value in spec.items():
            if isinstance(value, Mapping):
                for inner, item in value.items():
                    overrides.append(f"mcp_servers.{name}.{key}.{inner}={json.dumps(item)}")
            else:
                overrides.append(f"mcp_servers.{name}.{key}={json.dumps(value)}")
    return overrides


def _leaf(value: object, where: str) -> Any:
    """Accept only what every MCP client config allows, so YAML noise fails here."""

    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return {str(key): _leaf(item, where) for key, item in value.items()}
    if isinstance(value, Sequence):
        return [_leaf(item, where) for item in value]
    raise TypeError(f"{where} must be a string, a list of strings, or a mapping of them")


def _canonical_json_mapping(value: Mapping[str, Any], *, where: str) -> dict[str, Any]:
    projected = _canonical_json_value(value, where=where)
    assert isinstance(projected, dict)
    return projected


def _canonical_json_value(value: Any, *, where: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        projected: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{where} contains a non-string mapping key")
            projected[key] = _canonical_json_value(item, where=f"{where}.{key}")
        return projected
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [
            _canonical_json_value(item, where=f"{where}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{where} contains non-JSON value {type(value).__name__}")
