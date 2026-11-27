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

"""Initial multimodal observation staging and public lifecycle deadline handoff."""

from __future__ import annotations

import json
import math
import os
import secrets
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphacore.execution.tools.mcp_content import mcp_content_blocks

from alphaapollo.reasoning.agents.external.agents._pi.config import _INITIAL_CONTENT_VERSION

_DEFAULT_MAX_INITIAL_CONTENT_BYTES = 8 * 1024 * 1024
_MAX_INITIAL_CONTENT_BYTES = _DEFAULT_MAX_INITIAL_CONTENT_BYTES
_DEFAULT_TIME = time

_BRIDGED_IMAGE_GUIDANCE = (
    "\n\nObservation images are attached directly to the model input. "
    "Subsequent observation images arrive in tool results. "
    "Artifact references are identifiers, not local image filenames. "
    "Use the supplied image content; do not search the host filesystem "
    "for these observation images or run recursive searches from / "
    "or shared mount roots. "
    "If an image is unavailable, report the missing observation instead "
    "of searching for a replacement or inventing visual evidence."
)


def _effective_binding(name: str, local_value: Any, initial_value: Any) -> Any:
    """Honor monkeypatches applied either here or on the sibling facade module."""
    if local_value is not initial_value:
        return local_value
    facade_name = __package__.removesuffix("._pi") + ".pi" if __package__ else ""
    facade = sys.modules.get(facade_name)
    if facade is not None:
        facade_value = getattr(facade, name, initial_value)
        if facade_value is not initial_value:
            return facade_value
    return local_value


def _initial_content_document(blocks: Sequence[Mapping[str, Any]]) -> bytes:
    """Encode one bounded sidecar without first duplicating the whole JSON string."""

    max_bytes = _effective_binding(
        "_MAX_INITIAL_CONTENT_BYTES",
        _MAX_INITIAL_CONTENT_BYTES,
        _DEFAULT_MAX_INITIAL_CONTENT_BYTES,
    )
    document = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
    envelope = {"version": _INITIAL_CONTENT_VERSION, "content": blocks}
    for chunk in encoder.iterencode(envelope):
        encoded = chunk.encode("utf-8")
        if len(document) + len(encoded) > max_bytes:
            raise ValueError("initial multimodal observation exceeds the size limit")
        document.extend(encoded)
    return bytes(document)


def _build_public_lifecycle_context(
    environment_metadata: Mapping[str, Any] | None,
) -> dict[str, Any]:
    metadata = environment_metadata or {}
    if metadata.get("exclude_model_time") is True:
        raise ValueError("public lifecycle continuation requires wall time including model calls")
    deadline = metadata.get("deadline_monotonic")
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("public lifecycle continuation requires the original wall-time deadline")
    receipt = metadata.get("public_lifecycle_receipt")
    if not isinstance(receipt, Mapping):
        raise ValueError(
            "public lifecycle continuation requires a public Environment lifecycle receipt"
        )
    # Python and the Pi process share Unix time, not a monotonic clock origin.
    clock = _effective_binding("time", time, _DEFAULT_TIME)
    return {
        "deadline_unix_s": clock.time() + (deadline - clock.monotonic()),
        "receipt": dict(receipt),
    }


def stage_initial_observation(
    observation: Any,
    *,
    prompt: str,
    workspace: Path,
    bridged: bool,
    tool_mode: str,
    public_lifecycle_enabled: bool,
    environment_metadata: Mapping[str, Any] | None = None,
) -> tuple[str, Path | None, dict[str, Any] | None]:
    """Build the initial prompt, optional sidecar file, and optional lifecycle context."""
    blocks = (
        [{"type": "text", "text": observation}]
        if isinstance(observation, str)
        else list(mcp_content_blocks(observation))
    )
    lifecycle_context = (
        _build_public_lifecycle_context(environment_metadata) if public_lifecycle_enabled else None
    )
    initial_prompt = prompt
    if blocks[0]["type"] == "text" and blocks[0]["text"].strip():
        initial_prompt = blocks.pop(0)["text"]
    if not blocks:
        return initial_prompt, None, lifecycle_context

    if bridged and tool_mode == "no_builtin" and any(block["type"] == "image" for block in blocks):
        initial_prompt += _BRIDGED_IMAGE_GUIDANCE

    document = _initial_content_document(blocks)
    resolved_workspace = workspace.resolve()
    resolved_workspace.mkdir(parents=True, exist_ok=True)
    path = resolved_workspace / f".alphaapollo-initial-content-{secrets.token_hex(12)}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as sidecar:
            sidecar.write(document)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return initial_prompt, path, lifecycle_context
