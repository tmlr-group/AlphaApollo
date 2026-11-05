"""Bounded read-only evidence access and atomic application metadata."""

from __future__ import annotations

import json
from pathlib import Path

from alphacore.storage import atomic_json as atomic_json
from alphacore.storage import read_bytes as _read_bytes

MAX_FILE_BYTES = 2 * 1024 * 1024


def read_bytes(root: Path, name: str, limit: int = MAX_FILE_BYTES) -> bytes:
    """Read evidence using the application ceiling and Core's file boundary."""
    return _read_bytes(root, name, limit=limit)


def read_json(root: Path, name: str):
    try:
        return json.loads(read_bytes(root, name))
    except RecursionError as exc:
        raise ValueError("JSON nesting exceeds the evidence reader limit") from exc


def read_records(root: Path, name: str) -> list[dict]:
    rows = [
        json.loads(line) for line in read_bytes(root, name).decode().splitlines() if line.strip()
    ]
    if len(rows) > 128 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("unsupported evidence records")
    return rows
