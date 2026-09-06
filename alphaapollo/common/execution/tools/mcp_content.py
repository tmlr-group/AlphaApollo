# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert canonical model content into MCP-compatible text/image blocks.

This module has no Environment or MCP dependency. Both the Runtime-owned socket
and external-agent startup projection can therefore use the same strict media
boundary without teaching either transport about robotics or camera roles.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping, Sequence
from typing import Any

from alphaapollo.common.environment.model_content import (
    MAX_MODEL_CONTENT_BLOCKS,
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    MAX_MODEL_PROJECTED_CONTENT_CHARS,
)

__all__ = ["mcp_content_block", "mcp_content_blocks"]

_IMAGE_MIME_PATTERN = re.compile(r"image/[A-Za-z0-9.+-]+")
_MAX_INLINE_IMAGE_DATA_CHARS = MAX_MODEL_INLINE_IMAGE_DATA_CHARS
_MAX_CONTENT_BLOCKS = MAX_MODEL_CONTENT_BLOCKS
_MAX_PROJECTED_CONTENT_CHARS = MAX_MODEL_PROJECTED_CONTENT_CHARS


def mcp_content_block(value: Any) -> dict[str, Any]:
    """Return one validated MCP-shaped text or inline-image block."""

    if not isinstance(value, Mapping):
        raise TypeError("content block must be a mapping")
    block_type = value.get("type")
    if block_type == "text":
        text = value.get("text")
        if not isinstance(text, str):
            raise TypeError("text content block must contain text")
        return {"type": "text", "text": text}
    if block_type == "image":
        return _image_content_block(value.get("data"), value.get("mimeType"))
    if block_type == "image_url":
        image_url = value.get("image_url")
        url = image_url.get("url") if isinstance(image_url, Mapping) else None
        return _data_url_content_block(url)
    if block_type == "input_image":
        return _data_url_content_block(value.get("image_url"))
    raise ValueError(f"unsupported content block type: {block_type!r}")


def mcp_content_blocks(value: Any) -> tuple[dict[str, Any], ...]:
    """Return a non-empty sequence of validated MCP-shaped content blocks."""

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("content blocks must be a sequence")
    if not value:
        raise ValueError("content blocks must not be empty")
    if len(value) > _MAX_CONTENT_BLOCKS:
        raise ValueError("content blocks exceed the block-count limit")

    projected: list[dict[str, Any]] = []
    content_chars = 0
    for raw_block in value:
        block = mcp_content_block(raw_block)
        content_chars += len(block["text"] if block["type"] == "text" else block["data"])
        if content_chars > _MAX_PROJECTED_CONTENT_CHARS:
            raise ValueError("content blocks exceed the aggregate size limit")
        projected.append(block)
    return tuple(projected)


def _data_url_content_block(value: Any) -> dict[str, Any]:
    if not isinstance(value, str) or not value.startswith("data:"):
        raise ValueError("image content must use an inline data URL")
    header, separator, data = value.partition(",")
    if not separator or not header.endswith(";base64"):
        raise ValueError("image data URL must be base64 encoded")
    mime_type = header[len("data:") : -len(";base64")]
    return _image_content_block(data, mime_type)


def _image_content_block(data: Any, mime_type: Any) -> dict[str, Any]:
    if not isinstance(mime_type, str) or _IMAGE_MIME_PATTERN.fullmatch(mime_type) is None:
        raise ValueError("image content must have an image MIME type")
    if not isinstance(data, str) or not data:
        raise ValueError("image content must contain base64 data")
    if len(data) > _MAX_INLINE_IMAGE_DATA_CHARS:
        raise ValueError("image content exceeds the inline size limit")
    try:
        decoded = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image content contains invalid base64 data") from exc
    if not decoded:
        raise ValueError("image content is empty")
    return {"type": "image", "data": data, "mimeType": mime_type}
