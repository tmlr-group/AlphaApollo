"""Runtime-owned recall of public observations already delivered to the model."""

from __future__ import annotations

import base64
import json
import os
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.tools.mcp_content import mcp_content_blocks

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_IMAGE_SUFFIXES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/svg+xml": ".svg",
}


def _identity(fd: int) -> tuple[int, int]:
    value = os.fstat(fd)
    return value.st_dev, value.st_ino


def _write_new(directory: int, name: str, content: bytes) -> None:
    fd = os.open(
        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory
    )
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")


class ObservationHistory:
    """Store exact public feedback under a fresh, runtime-owned workspace.

    The runtime owns this instance and its workspace lifecycle, and calls
    ``record`` serially. Records contain public feedback rather than model
    conclusions; this class never deletes a completed observation.
    Directory descriptors and identities prevent agent-created symlinks or
    replacement files from redirecting later writes outside this history.
    """

    def __init__(self, workspace: Path) -> None:
        workspace = Path(workspace)
        if workspace.is_symlink():
            raise ValueError("observation workspace must not be a symlink")
        self._workspace = workspace.resolve(strict=True)
        self._next_index = 0
        workspace_fd = os.open(self._workspace, _DIRECTORY_FLAGS)
        try:
            if os.fstat(workspace_fd).st_uid != os.getuid():
                raise ValueError("observation workspace must belong to the current user")
            self._workspace_identity = _identity(workspace_fd)
            os.mkdir("observations", mode=0o700, dir_fd=workspace_fd)
            history_fd = os.open("observations", _DIRECTORY_FLAGS, dir_fd=workspace_fd)
            try:
                self._history_identity = _identity(history_fd)
                _write_new(history_fd, "history.jsonl", b"")
                index_fd = os.open(
                    "history.jsonl", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=history_fd
                )
                try:
                    self._index_identity = _identity(index_fd)
                finally:
                    os.close(index_fd)
            finally:
                os.close(history_fd)
        finally:
            os.close(workspace_fd)

    def record(self, blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Save validated content and append relative paths to the returned feedback."""

        content = list(mcp_content_blocks(blocks))
        index = self._next_index
        record_name = f"{index:06d}"
        relative_dir = f"observations/{record_name}"
        stored_blocks = []
        images: list[tuple[str, bytes]] = []
        for block in content:
            if block["type"] == "text":
                stored_blocks.append(block)
                continue
            mime_type = block["mimeType"]
            filename = f"image-{len(images)}{_IMAGE_SUFFIXES.get(mime_type, '.img')}"
            image = base64.b64decode(block["data"], validate=True)
            images.append((filename, image))
            stored_blocks.append(
                {
                    "type": "image",
                    "mimeType": mime_type,
                    "path": f"{relative_dir}/{filename}",
                    "bytes": len(image),
                }
            )
        recall = {
            "observation_index": index,
            "index_path": "observations/history.jsonl",
            "record_path": f"{relative_dir}/observation.json",
            "image_paths": [f"{relative_dir}/{name}" for name, _ in images],
        }
        record = {"observation_index": index, "content": stored_blocks}
        outgoing = list(
            mcp_content_blocks(
                [
                    *content,
                    {"type": "text", "text": _json_bytes({"observation_recall": recall}).decode()},
                ]
            )
        )
        workspace_fd = os.open(self._workspace, _DIRECTORY_FLAGS)
        try:
            if _identity(workspace_fd) != self._workspace_identity:
                raise ValueError("observation workspace was replaced")
            history_fd = os.open("observations", _DIRECTORY_FLAGS, dir_fd=workspace_fd)
            try:
                if _identity(history_fd) != self._history_identity:
                    raise ValueError("observation directory was replaced")
                index_fd = os.open(
                    "history.jsonl",
                    os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=history_fd,
                )
                try:
                    if _identity(index_fd) != self._index_identity or not stat.S_ISREG(
                        os.fstat(index_fd).st_mode
                    ):
                        raise ValueError("observation index was replaced")
                    os.mkdir(record_name, mode=0o700, dir_fd=history_fd)
                    record_fd = os.open(record_name, _DIRECTORY_FLAGS, dir_fd=history_fd)
                    try:
                        for filename, image in images:
                            _write_new(record_fd, filename, image)
                        _write_new(record_fd, "observation.json", _json_bytes(record))
                    finally:
                        os.close(record_fd)
                    with os.fdopen(index_fd, "ab", closefd=False) as stream:
                        stream.write(_json_bytes(recall))
                finally:
                    os.close(index_fd)
            finally:
                os.close(history_fd)
        finally:
            os.close(workspace_fd)
        self._next_index += 1
        return outgoing
