"""Streaming, bounded output accumulation adapted from earendil-works/pi.

Original work Copyright (c) 2025 Mario Zechner, licensed under the MIT License.
Python adaptation Copyright 2025-2026 Hong Kong Baptist University (HKBU),
Hong Kong and TMLR Group.
"""

from __future__ import annotations

import codecs
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from alphaapollo.common.execution.tools.truncate import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINES,
    TruncationResult,
    truncate_tail,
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


__all__ = [
    "OutputAccumulator",
    "OutputSnapshot",
    "format_truncated_output",
]
