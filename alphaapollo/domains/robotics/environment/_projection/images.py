# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Model-visible image loading, orientation correction, cropping, and frame budgets."""

from __future__ import annotations

import base64
import math
import sys
from collections.abc import Callable, Mapping
from typing import Any

from alphacore.artifacts.schemas import ArtifactRef
from alphacore.media import (
    MAX_MODEL_CONTENT_BLOCKS,
    MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    MAX_MODEL_PROJECTED_CONTENT_CHARS,
)

from alphaapollo.domains.robotics.runtime import (
    PlannerImageTransform,
    PublicRobotObservation,
    RobotImageOrientation,
    planner_image_transform,
)

_DEFAULT_MEDIA_LIMITS: dict[str, int] = {
    "MAX_MODEL_CONTENT_BLOCKS": MAX_MODEL_CONTENT_BLOCKS,
    "MAX_MODEL_INLINE_IMAGE_DATA_CHARS": MAX_MODEL_INLINE_IMAGE_DATA_CHARS,
    "MAX_MODEL_PROJECTED_CONTENT_CHARS": MAX_MODEL_PROJECTED_CONTENT_CHARS,
}


def _media_limit(name: str) -> int:
    """Resolve a media limit, honoring monkeypatches on either this module or the facade."""

    local = globals()[name]
    if local != _DEFAULT_MEDIA_LIMITS[name]:
        return local
    facade = sys.modules.get("alphaapollo.domains.robotics.environment.projection")
    if facade is not None:
        return getattr(facade, name, local)
    return local


def load_observation_image_blocks(
    observation: PublicRobotObservation,
    load_artifact: Callable[[Any], bytes],
    *,
    bbox: list[float] | None = None,
    overlay: Mapping[str, Any] | None = None,
    image_frame: str = "upright",
) -> tuple[Mapping[str, Any], ...]:
    """Resolve image artifacts while the environment can isolate failures.

    Artifact loading is intentionally separate from continuation assembly. A
    missing mid-episode frame must fail the owning environment step instead of
    escaping later from the Runtime's batch-wide transcript projection.
    Final encoded blocks are checked against the shared model-content budget,
    including the aggregate across every camera view.
    """

    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    if not callable(load_artifact):
        raise TypeError("load_artifact must be callable")
    if image_frame not in {"upright", "libero_policy"}:
        raise ValueError("image_frame must be 'upright' or 'libero_policy'")
    if image_frame == "libero_policy" and (bbox is not None or overlay is not None):
        raise ValueError("libero_policy feedback does not support pixel crops or overlays")
    if overlay is not None and not any(
        v.name == overlay.get("camera") and v.artifact_ref.id == overlay.get("source_artifact_id")
        for v in observation.rgb_views
    ):
        raise ValueError("perception overlay does not match the current camera frame")
    max_content_blocks = _media_limit("MAX_MODEL_CONTENT_BLOCKS")
    max_inline_image_chars = _media_limit("MAX_MODEL_INLINE_IMAGE_DATA_CHARS")
    max_projected_chars = _media_limit("MAX_MODEL_PROJECTED_CONTENT_CHARS")
    block_count = 2 * len(observation.rgb_views)
    if block_count > max_content_blocks:
        raise ValueError(
            f"model-visible image content requires {block_count} blocks, over the "
            f"{max_content_blocks} block limit"
        )
    blocks: list[dict[str, Any]] = []
    projected_chars = 0
    for view in observation.rgb_views:
        ref = view.artifact_ref
        role = view.name
        orientation = view.orientation
        if overlay is not None and role == overlay["camera"]:
            ref = ArtifactRef(
                id=overlay["artifact_id"], hash=overlay["artifact_id"], type="image/png"
            )
            orientation = None  # SAM3 already drew on the planner-visible raster.
            role += " (SEGMENTATION OVERLAY; NUMBERS ARE INSTANCE_ID)"
        media_type = ref.type or ""
        data = load_artifact(ref)
        if not isinstance(data, bytes):
            raise TypeError(f"image artifact {ref.id!r} loader must return bytes")
        if not data:
            raise ValueError(f"image artifact {ref.id!r} is empty")
        corrected = (
            _libero_policy_png(data, orientation)
            if image_frame == "libero_policy"
            else _upright_png(data, orientation)
        )
        if corrected is not None:
            # The corrected copy is a PNG regardless of what was stored, so the
            # data URL has to say so rather than repeat the artifact's type.
            data, media_type = corrected, "image/png"
        if bbox is not None:
            data, media_type = _crop_png(data, bbox), "image/png"
        role_label = role.upper()
        encoded = base64.b64encode(data).decode("ascii")
        if len(encoded) > max_inline_image_chars:
            raise ValueError(
                f"model-visible frame {role!r} is {len(encoded)} base64 characters after "
                "orientation correction, over the inline size limit"
            )
        projected_chars += len(role_label) + len(encoded)
        if projected_chars > max_projected_chars:
            raise ValueError(
                "model-visible image blocks exceed the aggregate size limit after encoding"
            )
        blocks.append({"type": "text", "text": role_label})
        blocks.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{encoded}"},
            }
        )
    return tuple(blocks)


def _libero_policy_png(data: bytes, orientation: RobotImageOrientation | None) -> bytes:
    """Match the standalone GPT Direct script: raw[::-1, ::-1] on both cameras.

    This opt-in model feedback frame is distinct from the upright calibration
    frame used by pixel-based perception tools. Never relabel stored artifacts.
    """
    import io

    from PIL import Image

    if orientation != RobotImageOrientation.RAW:
        raise ValueError("libero_policy feedback requires explicitly raw LIBERO frames")
    _reject_oversized_frame(data)
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        result = image.transpose(Image.Transpose.ROTATE_180).convert("RGB")
        buffer = io.BytesIO()
        result.save(buffer, format="PNG")
    return buffer.getvalue()


def _crop_png(data: bytes, bbox: list[float]) -> bytes:
    """Crop the already upright frame; normalized bounds round outwards."""
    import io

    from PIL import Image

    from alphaapollo.domains.robotics.tools._shared import ToolArgumentError

    if (
        not isinstance(bbox, list)
        or len(bbox) != 4
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for v in bbox
        )
        or bbox[0] >= bbox[2]
        or bbox[1] >= bbox[3]
    ):
        raise ToolArgumentError(
            "bbox must be [left, top, right, bottom] with "
            "0 <= left < right <= 1 and 0 <= top < bottom <= 1"
        )
    _reject_oversized_frame(data)
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        width, height = image.size
        cropped = image.crop(
            (
                math.floor(bbox[0] * width),
                math.floor(bbox[1] * height),
                math.ceil(bbox[2] * width),
                math.ceil(bbox[3] * height),
            )
        )
        scale = 512 / max(cropped.size)
        cropped = cropped.convert("RGB").resize(
            tuple(max(1, round(edge * scale)) for edge in cropped.size),
            Image.Resampling.BICUBIC,
        )
        output = io.BytesIO()
        cropped.save(output, format="PNG")
    return output.getvalue()


#: Bounds on a model-visible frame this projection will decode. A camera frame
#: is small; these exist because decoding is the one step whose cost is set by
#: the file's contents rather than its size. A solid 8000x8000 PNG is under
#: 200 KB encoded and over 350 MB decoded and transposed.
_MAX_FRAME_BYTES = 32 * 1024 * 1024
_MAX_FRAME_PIXELS = 8 * 1024 * 1024
_MAX_FRAME_EDGE = 8192


def _reject_oversized_frame(data: bytes, *, size: tuple[int, int] | None = None) -> None:
    """Bound a frame before it is materialized, by bytes and then by pixels."""

    if size is None:
        if len(data) > _MAX_FRAME_BYTES:
            raise ValueError(
                f"model-visible frame is {len(data)} bytes, over the {_MAX_FRAME_BYTES} byte limit"
            )
        return
    width, height = size
    if width > _MAX_FRAME_EDGE or height > _MAX_FRAME_EDGE:
        raise ValueError(
            f"model-visible frame is {width}x{height}, over the {_MAX_FRAME_EDGE} pixel edge limit"
        )
    if width * height > _MAX_FRAME_PIXELS:
        raise ValueError(
            f"model-visible frame is {width * height} pixels, over the "
            f"{_MAX_FRAME_PIXELS} pixel limit"
        )


def _upright_png(
    data: bytes,
    orientation: RobotImageOrientation | str | None,
) -> bytes | None:
    """Return an upright PNG, or None when the original bytes need no correction.

    OpenGL ``raw`` frames have bottom-up rows: flip vertically, without
    mirroring left and right. Frames stored as ``rotate_180`` instead need a
    horizontal flip. ``planner_image_transform`` owns this orientation mapping.

    Keep this separate from the VLA's training-specific image transform: the
    planner needs the scene's true spatial layout. Re-encode corrections as PNG
    to avoid introducing lossy defaults from the original codec (such as WebP).
    """

    transform = planner_image_transform(orientation)
    if transform is PlannerImageTransform.IDENTITY:
        return None
    try:
        import io

        from PIL import Image
    except ImportError as exc:  # pragma: no cover - Pillow ships with the image path
        raise RuntimeError("model-visible image orientation requires Pillow") from exc
    _reject_oversized_frame(data)
    with Image.open(io.BytesIO(data)) as image:
        _reject_oversized_frame(data, size=image.size)
        if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
            corrected = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        else:  # FLIP_LEFT_RIGHT
            corrected = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        buffer = io.BytesIO()
        corrected.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()
