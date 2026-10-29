"""Bounded read-only evidence access and atomic application metadata."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

MAX_FILE_BYTES = 2 * 1024 * 1024


def read_bytes(root: Path, name: str, limit: int = MAX_FILE_BYTES) -> bytes:
    """Only registered relative regular files; never follow a symlink component."""
    relative = Path(name)
    if (
        relative.is_absolute()
        or not relative.parts
        or any(p in {"..", "."} for p in relative.parts)
    ):
        raise ValueError("artifact reference is not a relative file")
    # Registry loading canonicalizes roots once. Re-resolving here would allow
    # a later root/ancestor symlink substitution to authorize a different tree.
    absolute = Path(os.path.abspath(root))
    directory = os.open(absolute.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in (*absolute.parts[1:], *relative.parts[:-1]):
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(relative.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
                raise ValueError("artifact must be a regular file no larger than 2 MiB")
            data = stream.read(limit + 1)
            if len(data) > limit:
                raise ValueError("artifact exceeds size limit")
            return data
    finally:
        os.close(directory)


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


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
