"""MCP perception service backed by the transformers-native SAM3 model.

Serves the same ``segment`` / ``detect_objects`` wire contract as the
deterministic fixture, running facebook/sam3 through ``transformers`` from a
local checkout. The service reads camera frames from the shared artifact store
(``root/<digest[:2]>/<digest>``) named by the public view's image handle,
then applies the public view's orientation before inference. Model inputs and
all returned pixel coordinates therefore use the same frame the planner sees;
a provider that supports point prompts must interpret them in that
planner-visible frame too.

Mask pixels are bounded internal grounding inputs; PerceptionTools removes
them from planner text. Numbered overlays are stored beside the source RGB.
"""

from __future__ import annotations

import argparse
import io
import re
import time
import uuid
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.orientation import (
    PlannerImageTransform,
    planner_image_transform,
)

# Artifact ids arrive in an unauthenticated request body and are joined onto
# the artifact root, so only the store's own identifier shape is accepted: a
# lowercase 64-character sha256 digest (see ArtifactStore._validate_sha256_digest).
_ARTIFACT_ID = re.compile(r"[0-9a-f]{64}")


def _artifact_path(artifact_root: Path, artifact_id: str) -> Path:
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
        raise ValueError(f"artifact id {artifact_id!r} is not a sha256 hex digest")
    return artifact_root / artifact_id[:2] / artifact_id


def _camera_frame_reference(
    observation: dict | None,
    camera: str = "fixed_camera",
) -> tuple[str, str | None]:
    """Return the stored artifact and orientation for the selected public view."""

    if not isinstance(observation, dict):
        raise ValueError("SAM3 requires a public observation payload")
    views = observation.get("rgb_views") or []
    if not isinstance(views, list):
        raise ValueError("observation rgb_views must be a list")
    view = next(
        (
            candidate
            for candidate in views
            if isinstance(candidate, dict)
            and candidate.get("name", candidate.get("role")) == camera
        ),
        None,
    )
    handle = view.get("image_handle") if view is not None else None
    artifact_id = handle.get("artifact_id") if isinstance(handle, dict) else None
    if not isinstance(artifact_id, str) or not artifact_id:
        raise ValueError(f"observation has no {camera} artifact")
    orientation = view.get("orientation")
    if orientation is not None and not isinstance(orientation, str):
        raise ValueError(f"image orientation is unsupported: {orientation!r}")
    # Validate the untrusted transport value before reading the artifact or
    # invoking the model. The same decision is applied to the decoded raster.
    planner_image_transform(orientation)
    return artifact_id, orientation


def _decode_rgb_image(data: bytes):
    """Decode one stored artifact without importing imageio at module import."""

    import imageio.v3 as iio
    import numpy as np

    return np.asarray(iio.imread(io.BytesIO(data)))


def _planner_visible_frame(image, orientation):
    """Apply the shared stored-to-visible orientation decision to an RGB array."""

    import numpy as np

    transform = planner_image_transform(orientation)
    if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
        image = np.flip(image, axis=0)
    elif transform is PlannerImageTransform.FLIP_LEFT_RIGHT:
        image = np.flip(image, axis=1)
    # np.flip returns a negative-stride view that torch-backed processors may
    # reject. Always return ordinary contiguous storage, including identity.
    return np.ascontiguousarray(image)


def _load_visible_frame(
    artifact_root: Path,
    artifact_id: str,
    orientation: str | None,
):
    """Load and orient one stored artifact into planner-visible RGB pixels."""

    path = _artifact_path(artifact_root, artifact_id)
    if not path.is_file():
        raise ValueError(f"artifact {artifact_id!r} not found under {artifact_root}")
    image = _decode_rgb_image(path.read_bytes())
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"artifact {artifact_id!r} must decode to HxWx3 RGB")
    return _planner_visible_frame(image, orientation)


def _load_model(model_path: str, device: str):
    import torch
    from transformers import Sam3Model, Sam3Processor

    start = time.time()
    processor = Sam3Processor.from_pretrained(model_path)
    model = Sam3Model.from_pretrained(model_path).to(device).eval()
    print(f"sam3 ready in {time.time() - start:.1f}s ({model_path}, {device})", flush=True)
    return model, processor, torch


def _mask_pixels(mask) -> list[list[int]]:
    """Bound transport and depth queries to 64 distinct mask-interior pixels.

    Sampling the row-major foreground at even intervals covers its full extent
    and never substitutes a centroid that might lie in a hole or background.
    """
    import numpy as np

    if mask.ndim != 2:
        raise ValueError("SAM3 mask must be two dimensional")
    ys, xs = np.nonzero(mask)
    indices = np.linspace(0, len(xs) - 1, min(64, len(xs)), dtype=int)
    return [[int(xs[i]), int(ys[i])] for i in indices]


def _store_overlay(frame, instances, artifact_root: Path) -> str:
    """Store an upright numbered overlay, leaving the source RGB untouched."""
    import numpy as np
    from PIL import Image, ImageDraw

    from alphaapollo.common.execution.workspace import ArtifactStore

    rgb = frame.copy()
    colors = ((255, 80, 80), (70, 220, 110), (80, 140, 255), (255, 210, 40))
    for number, (_item, mask) in enumerate(instances, 1):
        if mask is not None:
            rgb[mask] = (0.65 * rgb[mask] + 0.35 * np.array(colors[(number - 1) % 4])).astype(
                np.uint8
            )
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    occupied = []
    for number, (item, _mask) in enumerate(instances, 1):
        pixels = item.get("grounding_pixels", [])
        if pixels:
            anchor_x, anchor_y = pixels[len(pixels) // 2]
            label_width, label_height = min(22, image.width), min(16, image.height)
            max_x, max_y = image.width - label_width, image.height - label_height
            preferred = (min(anchor_x, max_x), min(anchor_y, max_y))
            candidates = [preferred] + [
                (x, y)
                for y in range(0, max_y + 1, label_height)
                for x in range(0, max_x + 1, label_width)
            ]
            candidates.sort(key=lambda p: (p[0] - anchor_x) ** 2 + (p[1] - anchor_y) ** 2)
            x, y = preferred
            for candidate_x, candidate_y in candidates:
                if all(
                    candidate_x + label_width <= left
                    or candidate_x >= right
                    or candidate_y + label_height <= top
                    or candidate_y >= bottom
                    for left, top, right, bottom in occupied
                ):
                    x, y = candidate_x, candidate_y
                    break
            occupied.append((x, y, x + label_width, y + label_height))
            draw.line(
                (anchor_x, anchor_y, x + label_width // 2, y + label_height // 2),
                fill="white",
                width=1,
            )
            draw.rectangle((x, y, x + label_width - 1, y + label_height - 1), fill="black")
            draw.text((x + 2, y + 1), str(number), fill="white")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return (
        ArtifactStore(artifact_root)
        .put(stream.getvalue(), type_="image/png", created_by="sam3-hf")
        .id
    )


def build_server(
    *,
    host: str,
    port: int,
    model_path: str,
    artifact_root: Path,
    device: str,
):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit(
            "install AlphaApollo with the [robotics-services] extra to serve SAM3"
        ) from exc
    import numpy as np

    model, processor, torch = _load_model(model_path, device)
    server = FastMCP("alphaapollo-sam3-hf", host=host, port=port)
    model_name = Path(model_path).name or "sam3"

    def _inspect(observation: dict | None, query: str, min_score: float, camera: str) -> dict:
        fixed_id, orientation = _camera_frame_reference(observation, camera)
        frame = _load_visible_frame(artifact_root, fixed_id, orientation)
        height, width = frame.shape[:2]
        inputs = processor(images=frame, text=query, return_tensors="pt").to(model.device)
        inference_id = str(uuid.uuid4())
        started = time.monotonic()
        with torch.no_grad():
            outputs = model(**inputs)
        model_seconds = time.monotonic() - started
        threshold = max(0.05, float(min_score))
        result = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            target_sizes=[(height, width)],
        )[0]
        boxes = result.get("boxes")
        scores = result.get("scores")
        masks = result.get("masks")
        instances: list[tuple[dict[str, Any], Any]] = []
        count = 0 if scores is None else len(scores)
        for index in range(count):
            score = float(scores[index])
            box = [float(v) for v in boxes[index].tolist()] if boxes is not None else None
            item: dict[str, Any] = {
                "label": query,
                "score": round(score, 4),
                "box": box,
                "camera": camera,
                "grounding_pixels": [],
            }
            mask = None
            if masks is not None:
                mask = np.asarray(masks[index].cpu(), dtype=bool)
                if mask.shape != (height, width):
                    raise ValueError("SAM3 mask shape differs from selected camera frame")
                area = int(mask.sum())
                item["mask_area_fraction"] = round(area / mask.size, 5)
                item["grounding_pixels"] = _mask_pixels(mask)
                if area:
                    ys, xs = np.nonzero(mask)
                    item["centroid"] = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
            instances.append((item, mask))
        instances.sort(key=lambda entry: entry[0]["score"], reverse=True)
        # Bound worst-case depth work to 10 * 64 back projections per call.
        instances = instances[:10]
        items = [item for item, _mask in instances]
        for number, item in enumerate(items, 1):
            item["instance_id"] = number
        return {
            "items": items,
            "provider": "sam3-hf",
            "model": model_name,
            "metadata": {
                "frame": {"height": height, "width": width},
                # The acknowledgment the client requires whenever a stored view
                # declares a non-identity orientation. A server that never
                # learned to apply the orientation cannot emit it, so version
                # skew fails loudly at the client instead of silently returning
                # stored-frame pixels labeled as visible ones.
                "pixel_frame": "planner_visible",
                "input_transform": planner_image_transform(orientation).value,
                "threshold": threshold,
                "instances": len(items),
                "instances_omitted": count - len(items),
                "camera": camera,
                "inference_receipt": {
                    "schema_version": 1,
                    "id": inference_id,
                    "producer": "alphaapollo.sam3",
                    "boundary": "model_forward",
                    "status": "returned",
                    "reported_wall_seconds": model_seconds,
                },
                "source_artifact_id": fixed_id,
                "overlay_artifact_id": _store_overlay(frame, instances, artifact_root),
            },
        }

    @server.tool()
    def segment(
        query: str,
        observation: dict | None = None,
        point: list[float] | None = None,
        min_score: float = 0.2,
        camera: str = "fixed_camera",
    ) -> dict:
        if point is not None:
            raise ValueError("point prompts are not supported; provide a text query")
        return _inspect(observation, query, min_score, camera)

    @server.tool()
    def detect_objects(
        observation: dict | None = None,
        query: str | None = None,
        min_score: float = 0.2,
        camera: str = "fixed_camera",
    ) -> dict:
        return _inspect(observation, query or "object", min_score, camera)

    return server


SERVING_API_VERSION = 1


def serve(*, host: str, port: int, model_path: str, artifact_root: Path, device: str) -> None:
    """Run the existing perception service over its explicit HTTP transport."""
    build_server(
        host=host, port=port, model_path=model_path, artifact_root=artifact_root, device=device
    ).run(transport="streamable-http")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    serve(
        host=args.host,
        port=args.port,
        model_path=args.model_path,
        artifact_root=args.artifact_root,
        device=args.device,
    )


if __name__ == "__main__":
    main()
