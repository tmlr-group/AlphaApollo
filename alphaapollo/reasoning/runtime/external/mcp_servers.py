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

Claude Code and Codex both speak MCP but configure it differently -- one takes a
JSON document, the other takes dotted TOML overrides -- so a run that wants the
same tool surface from both would otherwise have to write the wiring twice and
keep the two copies honest.  A server declaration here is the canonical
``mcpServers`` shape used across the MCP ecosystem, so an arbitrary third-party
server can be pointed at an experiment with no code change; AlphaApollo's own
tool bridge is just one entry produced by :func:`alphaapollo_bridge`.

pi is absent on purpose: it has no MCP client, and bridging it needs a
TypeScript extension instead.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS

__all__ = [
    "BRIDGE_MODULE",
    "alphaapollo_bridge",
    "claude_mcp_config",
    "codex_config_overrides",
    "normalize_mcp_servers",
]

#: The module a bridged agent spawns; kept here so the wiring names it once.
BRIDGE_MODULE = "alphaapollo.reasoning.runtime.external.tool_bridge"

_STDIO_KEYS = frozenset({"command", "args", "env"})
_HTTP_KEYS = frozenset({"url", "headers"})


def alphaapollo_bridge(
    *,
    tool_ids: Sequence[str] = PUBLIC_TOOL_IDS,
    python: str | None = None,
    timeout_s: float | None = None,
    max_tool_calls: int | None = None,
) -> dict[str, Any]:
    """Return the stdio server declaration for AlphaApollo's own tool bridge.

    ``sys.executable`` is the default interpreter because the agent CLI inherits
    the operator's ``PATH``, not this process's virtualenv; a bare ``python``
    there can easily be one without AlphaApollo installed.
    """

    if isinstance(tool_ids, (str, bytes)) or not isinstance(tool_ids, Sequence):
        raise TypeError("tool_ids must be a sequence of tool ids")
    names = tuple(str(tool_id) for tool_id in tool_ids)
    if not names:
        raise ValueError("tool_ids must not be empty")
    args = ["-m", BRIDGE_MODULE, "--tools", ",".join(names)]
    if timeout_s is not None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
            raise ValueError("timeout_s must be a positive number when provided")
        args.extend(("--timeout-s", str(float(timeout_s))))
    if max_tool_calls is not None:
        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int):
            raise TypeError("max_tool_calls must be an int when provided")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive when provided")
        args.extend(("--max-tool-calls", str(max_tool_calls)))
    return {"command": python or sys.executable, "args": args}


def normalize_mcp_servers(servers: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Validate a declaration map so a typo fails here, not inside the agent.

    Each entry is either stdio (``command`` plus optional ``args`` / ``env``) or
    HTTP (``url`` plus optional ``headers``).  Mixing the two is rejected rather
    than resolved by precedence, because which transport was meant is exactly
    what a reader would have to guess.
    """

    if servers is None:
        return {}
    if not isinstance(servers, Mapping):
        raise TypeError("mcp_servers must be a mapping of name to server declaration")
    normalized: dict[str, dict[str, Any]] = {}
    for name, spec in servers.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("mcp_servers keys must be non-empty names")
        if not isinstance(spec, Mapping):
            raise TypeError(f"mcp_servers[{name!r}] must be a mapping")
        keys = set(spec)
        unknown = keys - _STDIO_KEYS - _HTTP_KEYS
        if unknown:
            raise ValueError(f"mcp_servers[{name!r}] has unknown keys: {sorted(unknown)}")
        if "command" in keys and "url" in keys:
            raise ValueError(f"mcp_servers[{name!r}] must declare either command or url, not both")
        if "command" in keys:
            entry: dict[str, Any] = {"command": _text(spec["command"], name, "command")}
            if spec.get("args") is not None:
                entry["args"] = _text_list(spec["args"], name, "args")
            if spec.get("env") is not None:
                entry["env"] = _text_map(spec["env"], name, "env")
        elif "url" in keys:
            entry = {"url": _text(spec["url"], name, "url")}
            if spec.get("headers") is not None:
                entry["headers"] = _text_map(spec["headers"], name, "headers")
        else:
            raise ValueError(f"mcp_servers[{name!r}] must declare a command or a url")
        normalized[name] = entry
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


def _text(value: object, name: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"mcp_servers[{name!r}].{field} must be a non-empty string")
    return value


def _text_list(value: object, name: str, field: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"mcp_servers[{name!r}].{field} must be a sequence of strings")
    return [_text(item, name, field) for item in value]


def _text_map(value: object, name: str, field: str) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"mcp_servers[{name!r}].{field} must be a mapping")
    return {_text(key, name, field): _text(item, name, field) for key, item in value.items()}
