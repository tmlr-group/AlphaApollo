"""Shared parsing rules for crash-tolerant memory JSONL journals."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO


@dataclass(frozen=True)
class JournalRecord:
    line_number: int
    value: Mapping[str, Any]


class JournalDecodeError(ValueError):
    def __init__(self, line_number: int) -> None:
        self.line_number = line_number
        super().__init__(f"invalid memory journal at line {line_number}")


def read_journal_records(path: Path, *, repair_tail: bool = False) -> tuple[JournalRecord, ...]:
    """Read complete records. A recovering writer can repair the final line."""
    with path.open("r+b" if repair_tail else "rb") as handle:
        if repair_tail:
            fcntl.flock(handle, fcntl.LOCK_EX)
        return _read_records(handle, repair_tail=repair_tail)


def _read_records(handle: BinaryIO, *, repair_tail: bool) -> tuple[JournalRecord, ...]:
    raw_lines = handle.read().splitlines(keepends=True)
    records: list[JournalRecord] = []
    complete_bytes = 0
    for index, raw_line in enumerate(raw_lines):
        terminated = raw_line.endswith((b"\n", b"\r"))
        payload = raw_line.rstrip(b"\r\n")
        try:
            value = json.loads(payload.decode("utf-8"))
            if not isinstance(value, Mapping):
                raise TypeError("journal record must be an object")
        except (UnicodeDecodeError, TypeError, json.JSONDecodeError) as exc:
            if index == len(raw_lines) - 1 and not terminated:
                if repair_tail:
                    handle.truncate(complete_bytes)
                    os.fsync(handle.fileno())
                break
            raise JournalDecodeError(index + 1) from exc
        records.append(JournalRecord(line_number=index + 1, value=value))
        complete_bytes += len(raw_line)
        if repair_tail and not terminated:
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())
    return tuple(records)


__all__ = ["JournalDecodeError", "JournalRecord", "read_journal_records"]
