# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"Shell and Python execution tools with bounded output."

from __future__ import annotations

import ast
import base64
import codecs
import logging
import os
import shlex
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from alphaapollo.common.execution.backends.base import (
    CancellationToken,
    OutputSink,
    SandboxBackend,
    StreamingSandboxBackend,
)
from alphaapollo.common.execution.tools.base import INTERNAL_PYTHON_TOOL_ID, ToolRequest
from alphaapollo.common.execution.tools.schemas import CostProgressRecord, ToolCallRecord
from alphaapollo.common.execution.workspace import ArtifactStore

DEFAULT_MAX_LINES = 2_000
DEFAULT_MAX_BYTES = 50 * 1024


@dataclass(frozen=True, slots=True)
class TruncationResult:
    """Describe a bounded tool-output view and the original output size."""

    content: str
    truncated: bool
    truncated_by: Literal["lines", "bytes"] | None
    total_lines: int
    total_bytes: int
    output_lines: int
    output_bytes: int
    last_line_partial: bool
    max_lines: int
    max_bytes: int


def _split_lines_for_counting(content: str) -> list[str]:
    if not content:
        return []
    lines = content.split("\n")
    if content.endswith("\n"):
        lines.pop()
    return lines


def _truncate_utf8_from_end(value: str, max_bytes: int) -> str:
    raw = value.encode("utf-8")
    if len(raw) <= max_bytes:
        return value
    start = len(raw) - max_bytes
    while start < len(raw) and raw[start] & 0xC0 == 0x80:
        start += 1
    return raw[start:].decode("utf-8")


def truncate_tail(
    content: str,
    *,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> TruncationResult:
    """Keep the last complete lines/bytes of output, matching Pi's bash behavior."""
    if not isinstance(content, str):
        raise TypeError("truncate_tail expects text")
    if not isinstance(max_lines, int) or isinstance(max_lines, bool) or max_lines <= 0:
        raise ValueError("max_lines must be a positive integer")
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer")

    total_bytes = len(content.encode("utf-8"))
    lines = _split_lines_for_counting(content)
    total_lines = len(lines)
    if total_lines <= max_lines and total_bytes <= max_bytes:
        return TruncationResult(
            content=content,
            truncated=False,
            truncated_by=None,
            total_lines=total_lines,
            total_bytes=total_bytes,
            output_lines=total_lines,
            output_bytes=total_bytes,
            last_line_partial=False,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    output_lines: list[str] = []
    output_bytes = 0
    truncated_by: Literal["lines", "bytes"] = "lines"
    last_line_partial = False
    for line in reversed(lines):
        line_bytes = len(line.encode("utf-8")) + (1 if output_lines else 0)
        if output_bytes + line_bytes > max_bytes:
            truncated_by = "bytes"
            if not output_lines:
                partial = _truncate_utf8_from_end(line, max_bytes)
                output_lines.insert(0, partial)
                output_bytes = len(partial.encode("utf-8"))
                last_line_partial = True
            break
        output_lines.insert(0, line)
        output_bytes += line_bytes
        if len(output_lines) >= max_lines:
            truncated_by = "lines"
            break

    output = "\n".join(output_lines)
    return TruncationResult(
        content=output,
        truncated=True,
        truncated_by=truncated_by,
        total_lines=total_lines,
        total_bytes=total_bytes,
        output_lines=len(output_lines),
        output_bytes=len(output.encode("utf-8")),
        last_line_partial=last_line_partial,
        max_lines=max_lines,
        max_bytes=max_bytes,
    )


@dataclass(frozen=True, slots=True)
class OutputSnapshot:
    content: str
    truncation: TruncationResult
    capture_path: Path


class OutputAccumulator:
    """Spool full bytes to disk while retaining a bounded decoded tail in memory."""

    def __init__(
        self,
        *,
        max_lines: int = DEFAULT_MAX_LINES,
        max_bytes: int = DEFAULT_MAX_BYTES,
        temp_file_prefix: str = "apollo-output-",
    ) -> None:
        if max_lines <= 0 or max_bytes <= 0:
            raise ValueError("output accumulator limits must be positive")
        self._max_lines = max_lines
        self._max_bytes = max_bytes
        self._max_rolling_bytes = max(max_bytes * 2, 1)
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        descriptor, path = tempfile.mkstemp(prefix=temp_file_prefix, suffix=".log")
        self._capture_path = Path(path)
        self._capture = os.fdopen(descriptor, "wb")
        self._tail_text = ""
        self._tail_bytes = 0
        self._tail_starts_at_line_boundary = True
        self._total_decoded_bytes = 0
        self._completed_lines = 0
        self._current_line_bytes = 0
        self._has_open_line = False
        self._finished = False

    @property
    def capture_path(self) -> Path:
        return self._capture_path

    def append(self, data: bytes) -> str:
        if self._finished:
            raise RuntimeError("cannot append to a finished output accumulator")
        if not isinstance(data, bytes):
            raise TypeError("output accumulator expects bytes")
        self._capture.write(data)
        decoded = self._decoder.decode(data, final=False)
        self._append_decoded(decoded)
        return decoded

    def finish(self) -> OutputSnapshot:
        if not self._finished:
            self._finished = True
            remainder = self._decoder.decode(b"", final=True)
            self._append_decoded(remainder)
            self._capture.flush()
            os.fsync(self._capture.fileno())
            self._capture.close()
        return self.snapshot()

    def snapshot(self) -> OutputSnapshot:
        snapshot_text = self._snapshot_text()
        tail = truncate_tail(
            snapshot_text,
            max_lines=self._max_lines,
            max_bytes=self._max_bytes,
        )
        total_lines = self._completed_lines + (1 if self._has_open_line else 0)
        truncated = total_lines > self._max_lines or self._total_decoded_bytes > self._max_bytes
        truncated_by = tail.truncated_by
        if truncated and truncated_by is None:
            truncated_by = "bytes" if self._total_decoded_bytes > self._max_bytes else "lines"
        result = TruncationResult(
            content=tail.content,
            truncated=truncated,
            truncated_by=truncated_by,
            total_lines=total_lines,
            total_bytes=self._total_decoded_bytes,
            output_lines=tail.output_lines,
            output_bytes=tail.output_bytes,
            last_line_partial=tail.last_line_partial,
            max_lines=self._max_lines,
            max_bytes=self._max_bytes,
        )
        return OutputSnapshot(
            content=result.content,
            truncation=result,
            capture_path=self._capture_path,
        )

    def discard(self) -> None:
        if not self._capture.closed:
            self._capture.close()
        self._capture_path.unlink(missing_ok=True)

    def _append_decoded(self, text: str) -> None:
        if not text:
            return
        encoded_bytes = len(text.encode("utf-8"))
        self._total_decoded_bytes += encoded_bytes
        self._tail_text += text
        self._tail_bytes += encoded_bytes
        if self._tail_bytes > self._max_rolling_bytes * 2:
            self._trim_tail()

        newline_count = text.count("\n")
        if newline_count == 0:
            self._current_line_bytes += encoded_bytes
            self._has_open_line = True
            return
        self._completed_lines += newline_count
        tail = text.rsplit("\n", maxsplit=1)[1]
        self._current_line_bytes = len(tail.encode("utf-8"))
        self._has_open_line = bool(tail)

    def _trim_tail(self) -> None:
        raw = self._tail_text.encode("utf-8")
        if len(raw) <= self._max_rolling_bytes:
            self._tail_bytes = len(raw)
            return
        start = len(raw) - self._max_rolling_bytes
        while start < len(raw) and raw[start] & 0xC0 == 0x80:
            start += 1
        self._tail_starts_at_line_boundary = (
            self._tail_starts_at_line_boundary if start == 0 else raw[start - 1] == 0x0A
        )
        self._tail_text = raw[start:].decode("utf-8")
        self._tail_bytes = len(self._tail_text.encode("utf-8"))

    def _snapshot_text(self) -> str:
        if self._tail_starts_at_line_boundary:
            return self._tail_text
        first_newline = self._tail_text.find("\n")
        return self._tail_text if first_newline == -1 else self._tail_text[first_newline + 1 :]


def format_truncated_output(
    stream: str,
    result: TruncationResult,
    artifact_id: str | None,
) -> str:
    """Add the model-facing Pi-style truncation footer."""
    if result.last_line_partial:
        shown_bytes = result.output_bytes
        total_bytes = result.total_bytes
        summary = f"showing the last {shown_bytes} bytes of a {total_bytes}-byte line"
    elif result.truncated_by == "lines":
        first = result.total_lines - result.output_lines + 1
        summary = f"showing lines {first}-{result.total_lines} of {result.total_lines}"
    else:
        summary = (
            f"showing the last {result.output_lines} lines "
            f"({result.output_bytes} of {result.total_bytes} bytes)"
        )
    artifact = f"; full output artifact: {artifact_id}" if artifact_id else ""
    separator = "\n\n" if result.content else ""
    return f"{result.content}{separator}[{stream} truncated: {summary}{artifact}]"


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BashTool:
    """Execute a validated bash request through an already-isolated backend."""

    tool_id: str = "bash"

    def validate_request(self, request: ToolRequest) -> str | None:
        command = request.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return "bash command must be a non-empty string"
        return None

    def requested_timeout_s(self, request: ToolRequest) -> float | None:
        return request.arguments.get("timeout")

    def execute(
        self,
        backend: SandboxBackend,
        request: ToolRequest,
        *,
        artifact_store: ArtifactStore | None = None,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolCallRecord:
        """Run the model command without interpreting it on the host."""
        if request.tool_id != self.tool_id:
            raise ValueError(f"BashTool cannot execute {request.tool_id!r}")
        command = request.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("bash command must be a non-empty string")
        if isinstance(backend, StreamingSandboxBackend):
            return backend.exec_stream(
                command,
                on_output=on_output,
                cancellation=cancellation,
                artifact_store=artifact_store,
            )
        record = backend.exec(command)
        return _bounded_output(record, artifact_store)


def _bounded_output(
    record: ToolCallRecord,
    artifact_store: ArtifactStore | None,
) -> ToolCallRecord:
    stdout = truncate_tail(record.stdout)
    stderr = truncate_tail(record.stderr)
    if not stdout.truncated and not stderr.truncated:
        return record

    artifacts = list(record.artifacts)
    metadata: dict[str, object] = {}
    rendered: dict[str, str] = {}
    produced = 0
    for stream_name, original, result in (
        ("stdout", record.stdout, stdout),
        ("stderr", record.stderr, stderr),
    ):
        if not result.truncated:
            rendered[stream_name] = original
            continue
        artifact_id: str | None = None
        if artifact_store is not None:
            try:
                artifact = artifact_store.put(
                    original.encode("utf-8"),
                    type_=f"bash_{stream_name}",
                    created_by="bash",
                )
                ref = artifact_store.ref(artifact)
                artifacts.append(ref)
                artifact_id = ref.id
                produced += 1
            except Exception as exc:  # noqa: BLE001 - output still returns safely
                logger.warning(
                    "bash %s artifact persistence failed with %s",
                    stream_name,
                    type(exc).__name__,
                )
        stream_metadata = asdict(result)
        stream_metadata.pop("content")
        stream_metadata["artifact_id"] = artifact_id
        metadata[stream_name] = stream_metadata
        rendered[stream_name] = format_truncated_output(stream_name, result, artifact_id)

    sandbox = dict(record.sandbox or {})
    sandbox["output_truncation"] = metadata
    cost = record.cost + CostProgressRecord(artifacts_produced=produced)
    return record.model_copy(
        update={
            "stdout": rendered["stdout"],
            "stderr": rendered["stderr"],
            "sandbox": sandbox,
            "artifacts": artifacts,
            "cost": cost,
        }
    )


# Keep v2's convenient standard-library namespace for informal-math programs.
# These are all Python standard-library imports and execute inside the sandbox.
# ``sys``/``io`` are deliberately imported by module, not star-imported: their
# wildcard names (sys.path/argv/exit, io.open) shadow builtins and cause
# surprising user-code failures.
V2_PRE_IMPORTS = """\
from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from json import *
from builtins import *
from typing import *
from io import BytesIO, StringIO

import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
sys.setrecursionlimit(6*10**5)
"""


def wrap_v2_python_code(code: str) -> str:
    """Preserve v2's pre-import and implicit-final-print behavior.

    A final expression is wrapped in ``print(...)``. If the final line is not an
    expression, v2 prints the most recently discovered simple assignment. Syntax
    errors are intentionally left in the source so they become an attempted,
    sandbox-recorded execution failure rather than a host-side parse failure.
    """
    if not isinstance(code, str):
        raise TypeError("python code must be a string")
    if not code.strip():
        raise ValueError("python code must be non-empty")

    lines = code.rstrip().split("\n")
    last_line = lines[-1].strip()
    if not last_line.startswith("print("):
        try:
            ast.parse(last_line, mode="eval")
        except (SyntaxError, ValueError):
            variable = _last_simple_assignment(code)
            if variable is not None:
                lines.append(f"print({variable})")
        else:
            leading = lines[-1][: len(lines[-1]) - len(lines[-1].lstrip())]
            lines[-1] = f"{leading}print({last_line})"

    body = "\n".join(lines)
    return f"{V2_PRE_IMPORTS}\n{body}\n"


def build_python_command(code: str) -> str:
    """Build a shell-safe command that decodes and executes source in-container."""
    wrapped = wrap_v2_python_code(code)
    encoded = base64.b64encode(wrapped.encode("utf-8")).decode("ascii")
    loader = (
        "import base64;"
        f"source=base64.b64decode({encoded!r});"
        "exec(compile(source, '<python_code>', 'exec'))"
    )
    return f"python -c {shlex.quote(loader)}"


def _last_simple_assignment(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    last_name: str | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and node.targets:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                last_name = target.id
    return last_name


@dataclass(frozen=True, slots=True)
class PythonTool:
    """Execute internal v2 Python requests through an isolated backend."""

    tool_id: str = INTERNAL_PYTHON_TOOL_ID
    _bash_tool: BashTool = field(default_factory=BashTool, repr=False)

    def validate_request(self, request: ToolRequest) -> str | None:
        code = request.arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            return "python code must be a non-empty string"
        return None

    def requested_timeout_s(self, request: ToolRequest) -> float | None:
        return None

    def execute(
        self,
        backend: SandboxBackend,
        request: ToolRequest,
        *,
        artifact_store: ArtifactStore | None = None,
        on_output: OutputSink | None = None,
        cancellation: CancellationToken | None = None,
    ) -> ToolCallRecord:
        if request.tool_id != self.tool_id:
            raise ValueError(f"PythonTool cannot execute {request.tool_id!r}")
        if request.source != "python_code":
            raise ValueError("internal Python execution requires <python_code> ingress")
        code = request.arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("python code must be a non-empty string")

        command_request = ToolRequest(
            call_id=request.call_id,
            tool_id=self._bash_tool.tool_id,
            arguments={"command": build_python_command(code)},
            source=request.source,
        )
        record = self._bash_tool.execute(
            backend,
            command_request,
            artifact_store=artifact_store,
            on_output=on_output,
            cancellation=cancellation,
        )
        return record.model_copy(update={"tool_id": self.tool_id})


PythonCompatibilityTool = PythonTool
