"""Expose Apollo-Bio scientific tools to external agents over MCP stdio.

ExternalAgentRuntime delegates the reasoning loop to an agent CLI.  The CLI
therefore reaches AlphaApollo tools through a child MCP server, rather than by
receiving the in-process executor object used by the native runtime.

The operator supplies a trusted ``module:function`` factory and a JSON config.
The model never controls either value.  The factory reconstructs the STATE and
validation adapters in the MCP process and returns a BioScientificToolExecutor.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.bio import build_bio_tool_bridge
from alphaapollo.common.execution import ExecutionContext
from alphaapollo.common.execution.tools.bio import (
    BIO_TOOL_IDS,
    CORE_BIO_TOOL_IDS,
    BioScientificToolExecutor,
)

BIO_BRIDGE_MODULE = "alphaapollo.common.execution.tools.bio.mcp"
BIO_BRIDGE_SERVER_NAME = "apollo_bio"


def bio_external_bridge(
    *,
    factory: str,
    config: Path | str,
    tool_ids: Sequence[str] = CORE_BIO_TOOL_IDS,
    timeout_s: float | None = None,
    max_tool_calls: int | None = None,
) -> dict[str, Any]:
    """Return the stdio declaration consumed by Codex, Claude Code, or pi."""

    _factory_parts(factory)
    selected = _tool_ids(tool_ids)
    config_path = Path(config).resolve()
    if not config_path.is_file():
        raise ValueError("Bio external bridge config must be an existing file")
    if max_tool_calls is not None:
        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int):
            raise TypeError("max_tool_calls must be an int or None")
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least one")
    args = [
        "-m",
        BIO_BRIDGE_MODULE,
        "--factory",
        factory,
        "--config",
        str(config_path),
        "--tools",
        ",".join(selected),
    ]
    if max_tool_calls is not None:
        args.extend(("--max-tool-calls", str(max_tool_calls)))
    if timeout_s is not None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError("timeout_s must be a number")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        args.extend(("--timeout-s", str(float(timeout_s))))
    return {"command": sys.executable, "args": args}


def build_bio_mcp_server(
    executor: BioScientificToolExecutor,
    *,
    tool_ids: Sequence[str] | None = None,
    session_id: str | None = None,
    timeout_s: float | None = None,
    max_tool_calls: int | None = None,
) -> tuple[Any, Any]:
    """Build one MCP server and its owned bridge for a scientific tool run."""

    if not isinstance(executor, BioScientificToolExecutor):
        raise TypeError("executor must be a BioScientificToolExecutor")
    from alphaapollo.common.execution.tools.mcp import build_mcp_server

    selected = _tool_ids(
        tuple(tool_id for tool_id in BIO_TOOL_IDS if tool_id in executor.allowed_tool_ids)
        if tool_ids is None
        else tool_ids
    )
    if not set(selected).issubset(executor.allowed_tool_ids):
        raise ValueError("MCP tools must be granted by the Bio executor")
    context = ExecutionContext(
        session_id=session_id or f"bio-external-{uuid.uuid4().hex[:12]}",
        timeout_s=timeout_s,
    )
    bridge = build_bio_tool_bridge(
        executor,
        max_tool_calls=max_tool_calls,
        allowed_tool_ids=selected,
    )
    server = build_mcp_server(
        bridge,
        context,
        tool_ids=selected,
        specs=executor.catalog.list_specs(),
        name=BIO_BRIDGE_SERVER_NAME,
        max_stream_bytes=None,
    )
    return server, bridge


def load_bio_executor(factory: str, config: Path | str) -> BioScientificToolExecutor:
    """Load the trusted operator composition used by the stdio child process."""

    module_name, attribute = _factory_parts(factory)
    module = importlib.import_module(module_name)
    creator = getattr(module, attribute, None)
    if not callable(creator):
        raise TypeError("Bio bridge factory must resolve to a callable")
    config_path = Path(config)
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Bio bridge config must be a readable JSON object") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Bio bridge config must contain a JSON object")
    executor = creator(dict(payload))
    if not isinstance(executor, BioScientificToolExecutor):
        raise TypeError("Bio bridge factory must return BioScientificToolExecutor")
    return executor


SERVING_API_VERSION = 1


def serve_bio_mcp(
    *,
    factory: str,
    config: Path | str,
    tool_ids: Sequence[str] | None = None,
    session_id: str | None = None,
    timeout_s: float | None = None,
    max_tool_calls: int | None = None,
) -> None:
    """Run one operator-configured stdio bridge and close its owned resources."""
    import anyio
    from mcp.server.stdio import stdio_server

    selected = _tool_ids(CORE_BIO_TOOL_IDS if tool_ids is None else tool_ids)
    executor = load_bio_executor(factory, config)
    server, bridge = build_bio_mcp_server(
        executor,
        tool_ids=selected,
        session_id=session_id,
        timeout_s=timeout_s,
        max_tool_calls=max_tool_calls,
    )

    async def run_stdio() -> None:
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    try:
        anyio.run(run_stdio)
    finally:
        bridge.close()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve Apollo-Bio tools over MCP stdio")
    parser.add_argument("--factory", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tools", default=",".join(CORE_BIO_TOOL_IDS))
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--timeout-s", type=float, default=None)
    parser.add_argument("--max-tool-calls", type=int, default=None)
    args = parser.parse_args(argv)
    serve_bio_mcp(
        factory=args.factory,
        config=args.config,
        tool_ids=tuple(part.strip() for part in args.tools.split(",") if part.strip()),
        session_id=args.session_id,
        timeout_s=args.timeout_s,
        max_tool_calls=args.max_tool_calls,
    )


def _factory_parts(value: str) -> tuple[str, str]:
    if not isinstance(value, str) or value.count(":") != 1:
        raise ValueError("factory must use the form 'module:function'")
    module_name, attribute = value.split(":", 1)
    if not module_name.strip() or not attribute.strip():
        raise ValueError("factory must use the form 'module:function'")
    return module_name, attribute


def _tool_ids(values: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not values:
        raise ValueError("tool_ids must be a non-empty sequence")
    selected = tuple(str(value) for value in values)
    if len(selected) != len(set(selected)) or any(not value.strip() for value in selected):
        raise ValueError("tool_ids must be unique non-empty strings")
    unknown = set(selected).difference(BIO_TOOL_IDS)
    if unknown:
        raise ValueError(f"unknown Apollo-Bio tool ids: {sorted(unknown)}")
    return selected


if __name__ == "__main__":  # pragma: no cover - process entry point
    main()


__all__ = [
    "BIO_BRIDGE_MODULE",
    "BIO_BRIDGE_SERVER_NAME",
    "bio_external_bridge",
    "build_bio_mcp_server",
    "load_bio_executor",
    "serve_bio_mcp",
    "SERVING_API_VERSION",
    "main",
]
