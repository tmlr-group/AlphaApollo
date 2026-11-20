# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Stdio MCP relay from an outside agent to a served Apollo Environment.

The outside evaluator starts this process as its MCP server before the episode
endpoint exists. It waits for ``ServedExternalSession`` to publish the endpoint,
then serves exactly the requested tools through the ordinary environment-socket
bridge and records every Environment-stepping call for Apollo's trajectory.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from alphaapollo.reasoning.agents.external.agents.served import (
    ENDPOINT_FILE,
    SERVED_SCHEMA,
    served_directory,
)


def wait_for_endpoint(directory: Path, *, wait_s: float, poll_s: float = 0.2) -> dict:
    """Return the published endpoint, or fail once the startup budget is spent."""

    path = directory / ENDPOINT_FILE
    deadline = time.monotonic() + wait_s
    while not path.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("served Environment endpoint was not published in time")
        time.sleep(poll_s)
    endpoint = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(endpoint, dict) or endpoint.get("schema") != SERVED_SCHEMA:
        raise ValueError("served Environment endpoint has an unsupported schema")
    return endpoint


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.reasoning.agents.external.bridge.served_relay",
        description="Relay MCP tool calls to a served Apollo Environment.",
    )
    parser.add_argument("--served-dir", required=True, help="evaluator-owned mode-0700 directory")
    parser.add_argument("--tools", required=True, help="comma-separated tool ids to serve")
    parser.add_argument("--wait-s", type=float, default=1800.0, help="endpoint startup budget")
    args = parser.parse_args(argv)
    tools = tuple(part.strip() for part in args.tools.split(",") if part.strip())
    if not tools or len(set(tools)) != len(tools):
        parser.error("--tools must name unique tool ids")
    endpoint = wait_for_endpoint(served_directory(args.served_dir), wait_s=args.wait_s)
    granted = endpoint.get("tools")
    if not isinstance(granted, list) or not set(tools) <= set(granted):
        raise ValueError("requested tools are not granted by the served Environment")

    from alphaapollo.reasoning.agents.external.bridge import mcp_server

    mcp_server.main(
        [
            "--environment-socket",
            endpoint["environment_socket"],
            "--tools",
            ",".join(tools),
            "--tool-result-feedback",
            "raw",
            "--record-events",
            endpoint["events_path"],
        ]
    )


if __name__ == "__main__":
    main()
