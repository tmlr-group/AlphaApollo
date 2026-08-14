"""Report an .h5ad's shape, obs columns, and perturbation labels without modifying it.

Read-only on purpose: this is what an agent uses to find out what it has
before deciding how to preprocess, and design.md 5.4 forbids guessing those
fields.

Scaffold: no implementation. Tool name: ``scanpy.inspect``.
"""

from __future__ import annotations

from typing import Any


def inspect_data(**kwargs: Any) -> Any:
    raise NotImplementedError("scanpy.inspect is a v2 scaffold; see design.md 4.1")
