"""Host-owned files of an episode workspace, written only by the harness.

The directory is mounted read-only into the episode container, so the agent
can read these files but never change them. Paths come from a fixed layout;
no caller-supplied path escapes it. Whole-file writes are atomic (temporary
file, then rename); jsonl lines are appended in place so a long episode does
not rewrite its receipts on every call. The executor serializes both with the
agent's worker calls, so a reader never observes a partial file or line.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

TEXT_FILES = frozenset(
    {"CONTEXT.md", "receipts.jsonl", "entities.jsonl", "summary.md", "obs/index.jsonl"}
)
MOUNT_POINTS = ("notes", "scripts", "robokit", "skills", "memory")
OBS_FILE = re.compile(r"obs/call_(\d{4,6})/([a-z0-9][a-z0-9_.-]{0,63}\.(?:jpg|jpeg|png|json))\Z")
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_OBS_FILE_BYTES = 2 * 1024 * 1024
MAX_LINE_BYTES = 16 * 1024
MAX_HARNESS_BYTES = 128 * 1024 * 1024
OBS_EVICT_BYTES = 96 * 1024 * 1024
# Observation files kept at once. Small JPEG frames reach this before the byte
# bound; it keeps the harness well below the worker's 4096-entry walk bound,
# past which every workspace call would fail.
MAX_OBS_FILES = 2048
# With key frames kept, eviction removes these last: the initial observation and
# up to this many of the earliest other directories the agent's notes cite.
MAX_CITED_KEY_FRAMES = 16


def harness_path(path: str) -> str:
    """Return ``path`` if the harness may write it, otherwise raise."""

    if isinstance(path, str) and (path in TEXT_FILES or OBS_FILE.fullmatch(path)):
        return path
    raise ValueError(f"harness path is outside the fixed layout: {path!r}")


def is_image(path: str) -> bool:
    return path.endswith(IMAGE_SUFFIXES)


class HarnessArea:
    """Fixed-layout, append-or-replace files owned by one episode."""

    def __init__(
        self, root: Path, *, cited_calls: Callable[[], Iterable[int]] | None = None
    ) -> None:
        """``cited_calls``, when given, keeps key frames: it returns the
        ``obs/call_N`` numbers the agent's notes cite, read at each eviction."""

        self.root = Path(root)
        self.root.mkdir(mode=0o700, exist_ok=False)
        for name in MOUNT_POINTS:
            # Empty directories that the agent and public mounts attach to.
            (self.root / name).mkdir(mode=0o700)
        (self.root / "obs").mkdir(mode=0o700)
        self._lock = threading.RLock()
        self._files: dict[str, dict[str, object]] = {}
        # Running digests of jsonl files, extended by each appended line.
        self._digests: dict[str, Any] = {}
        self._evicted: list[int] = []
        self._cited_calls = cited_calls

    def manifest(self) -> dict[str, dict[str, object]]:
        with self._lock:
            return {path: dict(record) for path, record in self._files.items()}

    @property
    def evicted_calls(self) -> list[int]:
        with self._lock:
            return list(self._evicted)

    def total_bytes(self) -> int:
        with self._lock:
            return sum(int(record["bytes"]) for record in self._files.values())

    def read(self, path: str) -> bytes:
        with self._lock:
            if path not in self._files:
                raise KeyError(path)
            return (self.root / path).read_bytes()

    def put(self, path: str, data: bytes) -> dict[str, object]:
        path = harness_path(path)
        if not isinstance(data, bytes):
            raise TypeError("harness data must be bytes")
        limit = MAX_TEXT_BYTES if path in TEXT_FILES else MAX_OBS_FILE_BYTES
        if len(data) > limit:
            raise ValueError(f"{path} exceeds its {limit}-byte bound")
        if path in TEXT_FILES or path.endswith(".json"):
            data.decode("utf-8")
        with self._lock:
            previous = int(self._files.get(path, {}).get("bytes", 0))
            if self.total_bytes() - previous + len(data) > MAX_HARNESS_BYTES:
                self._evict(len(data) - previous)
                if self.total_bytes() - previous + len(data) > MAX_HARNESS_BYTES:
                    raise ValueError("harness area exceeds its total bound")
            self._write(path, data)
            record = self._record(path, data)
            if path.startswith("obs/call_"):
                self._evict(0)
            return dict(record)

    def append(self, path: str, record: object) -> dict[str, object]:
        """Append one JSON line to a ``*.jsonl`` harness file."""

        path = harness_path(path)
        if not path.endswith(".jsonl"):
            raise ValueError("append is only for .jsonl harness files")
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
        encoded = line.encode("utf-8")
        if len(encoded) > MAX_LINE_BYTES or "\n" in line:
            raise ValueError(f"{path} line exceeds {MAX_LINE_BYTES} bytes")
        data = encoded + b"\n"
        with self._lock:
            if path not in self._files:
                return self.put(path, data)
            if self.total_bytes() + len(data) > MAX_HARNESS_BYTES:
                self._evict(len(data))
                if self.total_bytes() + len(data) > MAX_HARNESS_BYTES:
                    raise ValueError("harness area exceeds its total bound")
            # Read after any eviction: it may have rewritten obs/index.jsonl.
            previous = int(self._files[path]["bytes"])
            if previous + len(data) > MAX_TEXT_BYTES:
                raise ValueError(f"{path} exceeds its {MAX_TEXT_BYTES}-byte bound")
            self._append(path, data, previous)
            digest = self._digests[path]
            digest.update(data)
            self._files[path] = {"sha256": digest.hexdigest(), "bytes": previous + len(data)}
            return dict(self._files[path])

    def export(self, destination: Path) -> str:
        """Copy every harness file to ``destination``; return the manifest digest."""

        destination = Path(destination)
        with self._lock:
            manifest = self.manifest()
            for path in sorted(manifest):
                target = destination / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.root / path, target)
            return hashlib.sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()

    def _record(self, path: str, data: bytes) -> dict[str, object]:
        digest = hashlib.sha256(data)
        if path.endswith(".jsonl"):
            self._digests[path] = digest
        self._files[path] = {"sha256": digest.hexdigest(), "bytes": len(data)}
        return self._files[path]

    def _obs_usage(self) -> dict[int, tuple[int, int]]:
        """Bytes and file count of each ``obs/call_N`` directory."""

        calls: dict[int, tuple[int, int]] = {}
        for path, record in self._files.items():
            match = OBS_FILE.fullmatch(path)
            if match:
                call = int(match.group(1))
                size, count = calls.get(call, (0, 0))
                calls[call] = (size + int(record["bytes"]), count + 1)
        return calls

    def _key_frames(self, calls: Iterable[int]) -> set[int]:
        """The initial observation and the earliest cited directories still present."""

        if self._cited_calls is None:
            return set()
        present = set(calls)
        cited = sorted(present.intersection(self._cited_calls()) - {0})
        return (present & {0}) | set(cited[:MAX_CITED_KEY_FRAMES])

    def _evict(self, incoming: int) -> None:
        # Drop the oldest observation directories first; text files stay.
        calls = self._obs_usage()
        keep = self._key_frames(calls)
        newest = max(calls, default=None)
        evicted: set[str] = set()
        while calls and (
            sum(size for size, _ in calls.values()) + incoming > OBS_EVICT_BYTES
            or sum(count for _, count in calls.values()) > MAX_OBS_FILES
        ):
            # Key frames, then the frames just written, go last; the bounds
            # above hold whatever the notes cite.
            oldest = min(calls, key=lambda call: (call == newest, call in keep, call))
            for path in [p for p in self._files if p.startswith(f"obs/call_{oldest:04d}/")]:
                (self.root / path).unlink(missing_ok=True)
                del self._files[path]
            directory = self.root / f"obs/call_{oldest:04d}"
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
            del calls[oldest]
            self._evicted.append(oldest)
            evicted.add(f"obs/call_{oldest:04d}")
        if evicted and "obs/index.jsonl" in self._files:
            # The index lists only directories that still exist.
            lines = self.read("obs/index.jsonl").splitlines(keepends=True)
            kept = b"".join(line for line in lines if json.loads(line).get("dir") not in evicted)
            self._write("obs/index.jsonl", kept)
            self._record("obs/index.jsonl", kept)

    def _append(self, path: str, data: bytes, previous: int) -> None:
        target = self.root / path
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            descriptor = os.open(
                target.name, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW, dir_fd=directory
            )
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(descriptor, view) :]
                os.fsync(descriptor)
            except BaseException:
                # Keep the file equal to its manifest record if the line is cut short.
                os.ftruncate(descriptor, previous)
                raise
            finally:
                os.close(descriptor)
        finally:
            os.close(directory)

    def _write(self, path: str, data: bytes) -> None:
        target = self.root / path
        parent = target.parent
        if not parent.exists():
            # Only obs/call_N is created here; a missing root stays missing.
            parent.mkdir(mode=0o700)
        directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        temporary = f".harness-{os.getpid()}-{threading.get_ident()}.tmp"
        try:
            descriptor = os.open(
                temporary,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory,
            )
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target.name, src_dir_fd=directory, dst_dir_fd=directory)
            os.fsync(directory)
        finally:
            try:
                os.unlink(temporary, dir_fd=directory)
            except FileNotFoundError:
                pass
            os.close(directory)
