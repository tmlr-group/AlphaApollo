"""Fixed in-container dispatch for Apollo-Bio scientific operations."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

SCHEMA_VERSION = 1
WORKSPACE = Path("/workspace")
OPERATIONS: dict[str, Callable[[Mapping[str, Any]], Mapping[str, Any]]] = {}


def register(operation_id: str) -> Callable[[Callable], Callable]:
    """Register one compiled operation under its fixed public tool ID."""

    if not isinstance(operation_id, str) or not operation_id.strip():
        raise ValueError("operation_id must be non-empty")

    def decorator(fn: Callable[[Mapping[str, Any]], Mapping[str, Any]]):
        if operation_id in OPERATIONS:
            raise ValueError(f"operation {operation_id!r} is already registered")
        OPERATIONS[operation_id] = fn
        return fn

    return decorator


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_path(value: Any, *, root: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("artifact relative_path must be non-empty")
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or ".." in path.parts:
        raise ValueError("artifact relative_path must be normalized and relative")
    if len(path.parts) < 2 or path.parts[0] != root:
        raise ValueError(f"artifact relative_path must live below {root!r}")
    return value


def _validate_request(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "tool_id",
        "call_id",
        "inputs",
        "arguments",
    }:
        raise ValueError("request has an invalid shape")
    if value["schema_version"] != SCHEMA_VERSION:
        raise ValueError("request schema_version is unsupported")
    for field in ("tool_id", "call_id"):
        if not isinstance(value[field], str) or not value[field].strip():
            raise ValueError(f"request.{field} must be non-empty")
    if not isinstance(value["arguments"], dict):
        raise ValueError("request.arguments must be an object")
    if not isinstance(value["inputs"], list):
        raise ValueError("request.inputs must be an array")

    logical_names: set[str] = set()
    relative_paths: set[str] = set()
    for item in value["inputs"]:
        if not isinstance(item, dict) or set(item) != {
            "logical_name",
            "relative_path",
            "sha256",
            "media_type",
        }:
            raise ValueError("request input has an invalid shape")
        logical_name = item["logical_name"]
        if not isinstance(logical_name, str) or not logical_name.strip():
            raise ValueError("input logical_name must be non-empty")
        relative_path = _relative_path(item["relative_path"], root="inputs")
        digest = item["sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(ch not in "0123456789abcdef" for ch in digest)
        ):
            raise ValueError("input sha256 is invalid")
        if not isinstance(item["media_type"], str) or not item["media_type"].strip():
            raise ValueError("input media_type must be non-empty")
        if logical_name in logical_names or relative_path in relative_paths:
            raise ValueError("request inputs must have unique names and paths")
        logical_names.add(logical_name)
        relative_paths.add(relative_path)

        path = WORKSPACE / relative_path
        if path.is_symlink() or not path.is_file() or _sha256(path) != digest:
            raise ValueError("staged input failed regular-file or digest validation")
    return value


def _validated_outputs(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("operation outputs must be an array")
    outputs: list[dict[str, Any]] = []
    names: set[str] = set()
    paths: set[str] = set()
    for item in raw:
        if not isinstance(item, Mapping) or set(item) != {
            "logical_name",
            "relative_path",
            "media_type",
        }:
            raise ValueError("operation output has an invalid shape")
        name = item["logical_name"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("output logical_name must be non-empty")
        relative_path = _relative_path(item["relative_path"], root="outputs")
        media_type = item["media_type"]
        if not isinstance(media_type, str) or not media_type.strip():
            raise ValueError("output media_type must be non-empty")
        if name in names or relative_path in paths:
            raise ValueError("operation outputs must have unique names and paths")
        names.add(name)
        paths.add(relative_path)
        path = WORKSPACE / relative_path
        if path.is_symlink() or not path.is_file():
            raise ValueError("operation output must be a regular file")
        outputs.append(
            {
                "logical_name": name,
                "relative_path": relative_path,
                "sha256": _sha256(path),
                "media_type": media_type,
                "size_bytes": path.stat().st_size,
            }
        )
    return outputs


def dispatch(request: Mapping[str, Any]) -> Mapping[str, Any]:
    """Run exactly one allowlisted operation."""

    operation_id = request["tool_id"]
    operation = OPERATIONS.get(operation_id)
    if operation is None:
        raise ValueError(f"unknown operation {operation_id!r}")
    result = operation(request)
    if not isinstance(result, Mapping) or set(result) != {"data", "outputs"}:
        raise ValueError("operation must return exactly data and outputs")
    if not isinstance(result["data"], Mapping):
        raise ValueError("operation data must be an object")
    return {
        "data": dict(result["data"]),
        "outputs": _validated_outputs(result["outputs"]),
    }


@register("echo")
def _op_echo(request: Mapping[str, Any]) -> Mapping[str, Any]:
    return {"data": {"arguments": request["arguments"]}, "outputs": []}


def _register_packaged_operations() -> None:
    try:
        from chemistry_operation import OPERATIONS as chemistry_operations
    except ImportError:
        pass
    else:
        for operation_id, operation in chemistry_operations.items():
            register(operation_id)(operation)

    try:
        from analysis_operation import OPERATIONS as analysis_operations
    except ImportError:
        pass
    else:
        for operation_id, operation in analysis_operations.items():
            register(operation_id)(operation)

    try:
        from retrieval_operation import OPERATIONS as retrieval_operations
    except ImportError:
        pass
    else:
        for operation_id, operation in retrieval_operations.items():
            register(operation_id)(operation)

    try:
        from response_matrix import inspect_matrix
    except ImportError:
        pass
    else:
        register("response_matrix_inspect")(
            lambda request: {"data": inspect_matrix(request), "outputs": []}
        )

    try:
        from state_operation import run_state
    except ImportError:
        pass
    else:
        register("state_predict")(run_state)

    try:
        from state_parity_operation import run_state_parity
    except ImportError:
        pass
    else:
        register("state_parity")(run_state_parity)


_register_packaged_operations()


def main(argv: list[str]) -> None:
    if len(argv) != 3:
        raise ValueError("usage: container_entrypoint.py <request.json> <result.json>")
    request_path, result_path = (Path(argv[1]), Path(argv[2]))
    if request_path != WORKSPACE / "request.json" or result_path != WORKSPACE / "result.json":
        raise ValueError("entrypoint paths must be the fixed workspace request and result")
    request = _validate_request(json.loads(request_path.read_text(encoding="utf-8")))
    result = dispatch(request)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "tool_id": request["tool_id"],
        "call_id": request["call_id"],
        "status": "ok",
        "outputs": result["outputs"],
        "data": result["data"],
    }
    temporary = result_path.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary, result_path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":  # pragma: no cover - container entrypoint
    main(sys.argv)
