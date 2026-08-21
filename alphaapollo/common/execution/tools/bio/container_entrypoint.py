"""Fixed in-container entrypoint for Apollo-Bio scientific operations.

Runs inside a digest-pinned scientific-tool image. It reads one strict
``request.json``, dispatches only an allowlisted operation id, and writes one
bounded ``result.json``. It never evaluates source, imports a model-authored
module, invokes a shell, accepts a host path, or exposes backend stderr.

The dispatch table is the only extension point: each operation is a compiled,
allowlisted callable registered at import time. The model can name an operation
only through ``request.tool_id``; an unknown id is refused.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from typing import Any

SCHEMA_VERSION = 1

#: operation id -> callable(request: Mapping[str, Any]) -> result data Mapping.
OPERATIONS: dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = {}


def register(operation_id: str) -> Callable[[Callable], Callable]:
    """Register one allowlisted operation under its dispatch id."""

    def decorator(fn: Callable[[Mapping[str, Any]], Mapping[str, Any]]):
        if operation_id in OPERATIONS:
            raise ValueError(f"operation {operation_id!r} is already registered")
        OPERATIONS[operation_id] = fn
        return fn

    return decorator


def dispatch(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate the request shape and run exactly one allowlisted operation."""

    if not isinstance(request, Mapping):
        raise ValueError("request must be a JSON object")
    operation_id = request.get("tool_id")
    if not isinstance(operation_id, str) or not operation_id.strip():
        raise ValueError("request.tool_id must be a non-empty string")
    if operation_id not in OPERATIONS:
        raise ValueError(f"unknown operation {operation_id!r}")
    arguments = request.get("arguments", {})
    if not isinstance(arguments, Mapping):
        raise ValueError("request.arguments must be an object")
    result = OPERATIONS[operation_id](request)
    if not isinstance(result, Mapping):
        raise ValueError(f"operation {operation_id!r} returned a non-object result")
    return result


def _write_result(request: Mapping[str, Any], data: Mapping[str, Any], result_path: str) -> None:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": request.get("tool_id"),
        "call_id": request.get("call_id"),
        "status": "ok",
        "outputs": [],
        "data": dict(data),
    }
    with open(result_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))


@register("echo")
def _op_echo(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Minimal operation used to exercise the dispatch contract end to end."""

    return {"arguments": request.get("arguments", {})}


def _register_scientific_operations() -> None:
    """Register operations that ship next to this entrypoint inside the image.

    The scientific-tool image places ``response_matrix.py`` beside this file, so a
    bare ``from response_matrix import ...`` resolves at container runtime. On the
    host (where the module lives inside the package) the import fails and the
    operation is simply absent. The host never dispatches it; the container does.
    """

    try:
        from response_matrix import inspect_matrix
    except ImportError:
        return
    register("response_matrix_inspect")(inspect_matrix)


_register_scientific_operations()


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise ValueError("usage: container_entrypoint.py <request.json> <result.json>")
    request_path, result_path = argv[1], argv[2]
    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)
    data = dispatch(request)
    _write_result(request, data, result_path)


if __name__ == "__main__":  # pragma: no cover - container entrypoint
    main(sys.argv)
