"""Whitelist dispatch from a tool call to one of the seven implementations.

The whitelist is the security boundary: the reviewer role is kept read-only by
not being handed this function, rather than by asking it not to write
(plan.md 5). An unknown name is refused here, not deeper in.

Scaffold: no dispatch table yet.
"""

from __future__ import annotations

from typing import Any


def run_tool(name: str, arguments: dict) -> Any:
    """Run one whitelisted tool and return its result as a JSON-able value."""
    raise NotImplementedError("tool dispatch is a v2 scaffold; see design.md 4.1")
