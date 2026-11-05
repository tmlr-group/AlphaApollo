"""Bounded native read-only tools over an explicitly authorized file snapshot.

This is a file capability boundary, not a subprocess or unified-memory sandbox.
No model-controlled input reaches a shell, interpreter, network or write API.
"""

from __future__ import annotations

import hashlib
import math
import os
import stat
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from alphaapollo.tool_execution.tools.base import (
    ToolError,
    ToolRequest,
    ToolResponse,
    ToolSpec,
    get_tool_spec,
)
from alphaapollo.tool_execution.tools.gateway import ExecutionPolicy
from alphaapollo.tool_execution.tools.registry import ToolCatalog

READ_ONLY_TOOL_IDS = ("ls", "read", "grep", "calculate")
MAX_FILES, MAX_FILE_BYTES, MAX_TOTAL_BYTES, MAX_OUTPUT_BYTES = 32, 65536, 262144, 1024


def _spec(name, description, properties, required=()):
    source = get_tool_spec(name).source if name != "calculate" else "AlphaApollo bounded calculator"
    return ToolSpec(
        tool_id=name,
        description=description,
        source=source,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(required),
            "additionalProperties": False,
        },
        adaptations=("Explicit read-only manifest; no shell, writes or regular expressions.",),
    )


_PATH = {"type": "string", "description": "Relative approved path; /workspace is the virtual root."}
READ_ONLY_SPECS = (
    _spec("ls", "List approved files beneath path (default '.').", {"path": _PATH}),
    _spec(
        "read",
        "Read approved UTF-8 file; at most 1024 output bytes. Cite its path.",
        {
            "path": _PATH,
            "offset": {"type": "integer", "minimum": 1, "maximum": MAX_FILE_BYTES},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        },
        ("path",),
    ),
    _spec(
        "grep",
        "Search for a literal phrase in approved files. Returns path:line:text.",
        {"pattern": {"type": "string"}, "path": _PATH},
        ("pattern",),
    ),
    _spec(
        "calculate",
        "Calculate one arithmetic operation on two finite numbers.",
        {
            "operation": {"type": "string", "enum": ["add", "subtract", "multiply", "divide"]},
            "left": {"type": "number", "minimum": -1000000000, "maximum": 1000000000},
            "right": {"type": "number", "minimum": -1000000000, "maximum": 1000000000},
        },
        ("operation", "left", "right"),
    ),
)


def validate_workspace(root, files):
    if not isinstance(root, str) or not Path(root).is_absolute():
        raise ValueError("read-only workspace_root must be an operator-registered absolute path")
    if not isinstance(files, Mapping) or not 1 <= len(files) <= MAX_FILES:
        raise ValueError("read-only files must map 1–32 relative paths to SHA-256 checksums")
    for name, digest in files.items():
        if (
            not isinstance(name, str)
            or len(name) > 240
            or "\x00" in name
            or name.startswith("/")
            or any(p in {"", ".", ".."} for p in name.split("/"))
        ):
            raise ValueError("read-only manifest requires normalized relative file paths")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("read-only manifest requires lowercase SHA-256 checksums")


def _read_registered(root_fd, name):
    directory = os.dup(root_fd)
    try:
        parts = name.split("/")
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                raise ValueError("registered file must be regular and at most 65536 bytes")
            data = stream.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise ValueError("registered file exceeds byte limit")
            return data
    finally:
        os.close(directory)


class ReadOnlyWorkspaceExecutor:
    """Own one immutable, verified snapshot for one Environment session."""

    def __init__(self, root, files, control=None):
        validate_workspace(root, files)
        self.catalog = ToolCatalog(READ_ONLY_SPECS)
        self.policy = ExecutionPolicy(allowed_actors=frozenset({"solver"}))
        self._files, self._seen = {}, set()
        self._session, self._closed = None, False
        self.control = control
        total = 0
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for name, checksum in sorted(files.items()):
                data = _read_registered(fd, name)
                total += len(data)
                if total > MAX_TOTAL_BYTES or hashlib.sha256(data).hexdigest() != checksum:
                    raise ValueError(
                        "read-only snapshot byte limit or checksum verification failed"
                    )
                self._files[name] = data.decode("utf-8")
        finally:
            os.close(fd)

    @staticmethod
    def _error(request, code, message):
        return ToolError("policy", code, message, request.call_id, request.tool_id)

    @staticmethod
    def _path(raw):
        path = PurePosixPath(raw)
        if path.is_absolute():
            path = path.relative_to("/workspace")
        return str(path)

    def preflight(self, request, context):
        if self.control is not None and self.control.cancelled:
            return self._error(request, "stopped", "Stop requested; tool was not dispatched.")
        if self._closed:
            return self._error(request, "closed", "Read-only workspace is closed.")
        if self._session is not None and self._session != context:
            return self._error(request, "session_mismatch", "Workspace belongs to another session.")
        # Bound integers before the shared schema validator converts numbers to floats.
        if request.tool_id == "calculate" and any(
            type(value) is int and abs(value) > 1000000000 for value in request.arguments.values()
        ):
            return self._error(request, "invalid_arguments", "Operands must be within ±1000000000.")
        spec = self.catalog.resolve(request)
        if isinstance(spec, ToolError):
            return spec
        error = self.policy.authorize(request, context, spec)
        if error is not None:
            return error
        if request.call_id in self._seen:
            return self._error(
                request,
                "duplicate_call",
                "This call identity was already attempted; not executed again.",
            )
        if request.tool_id in {"ls", "read", "grep"}:
            path = self._path(request.arguments.get("path", "."))
            if len(path) > 240:
                return self._error(request, "path_forbidden", "Path exceeds the approved bound.")
            if (
                path != "."
                and path not in self._files
                and not any(n.startswith(path + "/") for n in self._files)
            ):
                return self._error(
                    request,
                    "path_unavailable",
                    "File is missing or not registered for this workspace.",
                )
        if request.tool_id == "grep" and not 1 <= len(request.arguments["pattern"]) <= 128:
            return self._error(
                request, "invalid_pattern", "Use a literal search phrase of 1–128 characters."
            )
        return None

    def execute(self, request: ToolRequest, context) -> ToolResponse:
        error = self.preflight(request, context)
        if error is not None:
            return ToolResponse(request.call_id, request.tool_id, stderr=error.message, exit_code=1)
        self._session = context
        self._seen.add(request.call_id)
        args = request.arguments
        try:
            if request.tool_id == "calculate":
                left, right = args["left"], args["right"]
                result = {
                    "add": lambda: left + right,
                    "subtract": lambda: left - right,
                    "multiply": lambda: left * right,
                    "divide": lambda: left / right,
                }[args["operation"]]()
                if not math.isfinite(result):
                    raise ValueError("Calculation result is not finite.")
                output = str(result)
            else:
                path = self._path(args.get("path", "."))
                names = [
                    n for n in self._files if path == "." or n == path or n.startswith(path + "/")
                ]
                if request.tool_id == "ls":
                    output = "\n".join(names)
                elif request.tool_id == "read":
                    if path not in self._files:
                        raise ValueError("Choose a registered file, not a directory.")
                    offset = int(args.get("offset", 1)) - 1
                    lines = self._files[path].splitlines()
                    end = min(len(lines), offset + int(args.get("limit", 100)))
                    output = "\n".join(lines[offset:end])
                    if end < len(lines):
                        output += f"\n[More lines available; next offset: {end + 1}.]"
                else:
                    output = (
                        "\n".join(
                            f"{name}:{i}:{line}"
                            for name in names
                            for i, line in enumerate(self._files[name].splitlines(), 1)
                            if args["pattern"] in line
                        )
                        or "No literal matches in approved files."
                    )
            data = output.encode()
            if len(data) > MAX_OUTPUT_BYTES:
                output = (
                    data[: MAX_OUTPUT_BYTES - 80].decode("utf-8", errors="ignore")
                    + "\n[Output truncated; narrow the search or use read offset/limit.]"
                )
            return ToolResponse(request.call_id, request.tool_id, stdout=output)
        except (ValueError, ZeroDivisionError) as exc:
            return ToolResponse(request.call_id, request.tool_id, stderr=str(exc), exit_code=1)

    def close(self):
        self._closed = True
        self._files.clear()
