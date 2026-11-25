"""Expose only the evidence queries and finalization for one ranking task."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP


def serve(task_path: Path) -> None:
    task = json.loads(task_path.read_text())
    server = FastMCP("apollo_frozen_ranking")
    seen: set[str] = set()
    finalized = False
    attempts = 0
    lock_path = task_path.with_name("tool-receipts.jsonl")

    @server.tool()
    async def apollo_action(action: str) -> str:
        """Query one enabled source or finalize after all source receipts."""
        nonlocal finalized, attempts
        attempts += 1
        if attempts > task["max_tool_attempts"]:
            raise ValueError("Apollo tool attempt budget exhausted")
        sources = task["sources"]
        if finalized:
            raise ValueError("this task is already finalized")
        if action == "finalize":
            if seen != set(sources):
                raise ValueError("query all enabled sources before finalizing")
            result = {"status": "complete", "final": True}
        else:
            source = action.removeprefix("query_")
            if not action.startswith("query_") or source not in sources or source in seen:
                raise ValueError("query an enabled source that has not yet been queried")
            result = sources[source]
        with lock_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"action": action, "result": result}, allow_nan=False) + "\n")
        if action == "finalize":
            finalized = True
        else:
            seen.add(source)
        return json.dumps(result, allow_nan=False)

    server.run()


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
