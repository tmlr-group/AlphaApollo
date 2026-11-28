"""Read bounded images from the explicitly granted task workspace for MCP."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from alphacore.execution.tools.schemas import ToolCallRecord

from alphaapollo.reasoning.agents.external.bridge.workspace_tools import WorkspaceToolSandbox
from alphaapollo.tool_execution import ToolResponse
from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult
from alphaapollo.tool_execution.environments.default.projection import normalize

_MAX_BYTES = 6 * 1024 * 1024
_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


@dataclass(frozen=True, slots=True)
class _ImageResult(ToolBridgeResult):
    image: dict = field(default_factory=dict, repr=False)

    def content_blocks(self):
        return (
            {"type": "text", "text": json.dumps(self.observation_payload(), sort_keys=True)},
            self.image,
        )


class WorkspaceImageReadBridge:
    """Keep text reads in Core; attach image bytes only from the task grant."""

    def __init__(self, workspace: WorkspaceToolSandbox, text_bridge):
        self.workspace = workspace
        self.text_bridge = text_bridge

    def dispatch(self, action, context):
        request = normalize(action)
        path = getattr(request, "arguments", {}).get("path")
        if (
            getattr(request, "tool_id", None) != "read"
            or not isinstance(path, str)
            or PurePosixPath(path).suffix.lower() not in _SUFFIXES
        ):
            return self.text_bridge.dispatch(action, context)
        return self.text_bridge._dispatch_granted(request, context, self._read)

    def _read(self, request, context):
        path = request.arguments["path"]
        started = time.monotonic()
        try:
            if "offset" in request.arguments or "limit" in request.arguments:
                raise ValueError("Image reads do not accept text pagination")
            payload = _read_image(self.workspace, path)
            mime = _image_mime(payload)
        except (OSError, ValueError) as error:
            response = ToolResponse(
                call_id=request.call_id,
                tool_id="read",
                stderr=f"Image read failed: {error}",
                exit_code=2,
            )
            image = None
        else:
            response = ToolResponse(
                call_id=request.call_id,
                tool_id="read",
                stdout=json.dumps(
                    {
                        "path": path,
                        "mime_type": mime,
                        "size_bytes": len(payload),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                    },
                    sort_keys=True,
                ),
            )
            image = {
                "type": "image",
                "mimeType": mime,
                "data": base64.b64encode(payload).decode("ascii"),
            }
        fields = {
            "request": request,
            "response": response,
            "record": ToolCallRecord(
                tool_id="read",
                args=dict(request.arguments),
                stdout=response.stdout,
                stderr=response.stderr,
                exit_code=response.exit_code,
                sandbox={
                    "kind": "granted-task-image",
                    "session_id": context.session_id,
                    "branch_id": context.branch_id,
                    "actor": context.actor,
                    "mode": context.mode,
                    **(
                        {"workspace_snapshot_ref": context.workspace_snapshot_ref}
                        if context.workspace_snapshot_ref is not None
                        else {}
                    ),
                },
                cost={"tool_calls": 1, "wall_clock_s": time.monotonic() - started},
            ),
        }
        return ToolBridgeResult(**fields) if image is None else _ImageResult(**fields, image=image)

    def close(self):
        self.text_bridge.close()


def _read_image(workspace: WorkspaceToolSandbox, value: str) -> bytes:
    path = PurePosixPath(value)
    if path.is_absolute():
        try:
            path = path.relative_to("/workspace")
        except ValueError as error:
            raise ValueError("Image path must stay within /workspace") from error
    if ".." in path.parts or not path.parts:
        raise ValueError("Image path must stay within /workspace")
    # Traverse with dir_fd and O_NOFOLLOW so an agent cannot swap a symlink
    # between a containment check and the actual host file read.
    descriptor = workspace.open_workspace()
    try:
        for index, part in enumerate(path.parts):
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            if index < len(path.parts) - 1:
                flags |= os.O_DIRECTORY
            child = os.open(part, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode) or status.st_size > _MAX_BYTES:
            raise ValueError("Image must be a regular file of at most 6 MiB")
        with os.fdopen(os.dup(descriptor), "rb") as stream:
            payload = stream.read(_MAX_BYTES + 1)
        if not payload or len(payload) > _MAX_BYTES:
            raise ValueError("Image must contain between 1 byte and 6 MiB")
        return payload
    finally:
        os.close(descriptor)


def _image_mime(payload: bytes) -> str:
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if payload.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("File is not a supported PNG, JPEG, GIF or WebP image")
