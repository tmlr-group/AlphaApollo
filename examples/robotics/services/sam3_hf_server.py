"""MCP perception service backed by the transformers-native SAM3 model.

Serves the same ``segment`` / ``detect_objects`` wire contract as the
deterministic fixture, running facebook/sam3 through ``transformers`` from a
local checkout. The service reads camera frames from the shared artifact store
(``root/<digest[:2]>/<digest>``) named by the observation's ``artifact_roles``,
so results are in the same pixel coordinates as the frames the planner sees.

Items are planner-facing: box, score, and mask statistics only — no mask
payloads, which would flood the planner context.
"""

from __future__ import annotations

import argparse
import io
import re
import time
from pathlib import Path
from typing import Any

# Artifact ids arrive in an unauthenticated request body and are joined onto
# the artifact root, so only the store's own identifier shape is accepted: a
# lowercase 64-character sha256 digest (see ArtifactStore._validate_sha256_digest).
_ARTIFACT_ID = re.compile(r"[0-9a-f]{64}")


def _artifact_path(artifact_root: Path, artifact_id: str) -> Path:
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
        raise ValueError(f"artifact id {artifact_id!r} is not a sha256 hex digest")
    return artifact_root / artifact_id[:2] / artifact_id


def _load_model(model_path: str, device: str):
    import torch
    from transformers import Sam3Model, Sam3Processor

    start = time.time()
    processor = Sam3Processor.from_pretrained(model_path)
    model = Sam3Model.from_pretrained(model_path).to(device).eval()
    print(f"sam3 ready in {time.time() - start:.1f}s ({model_path}, {device})", flush=True)
    return model, processor, torch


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
        raise SystemExit("the 'mcp' package is required to serve sam3_hf_server") from exc
    import imageio.v3 as iio
    import numpy as np

    model, processor, torch = _load_model(model_path, device)
    server = FastMCP("alphaapollo-sam3-hf", host=host, port=port)
    model_name = Path(model_path).name or "sam3"

    def _load_frame(artifact_id: str):
        path = _artifact_path(artifact_root, artifact_id)
        if not path.is_file():
            raise ValueError(f"artifact {artifact_id!r} not found under {artifact_root}")
        image = np.asarray(iio.imread(io.BytesIO(path.read_bytes())))
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"artifact {artifact_id!r} must decode to HxWx3 RGB")
        return image

    def _inspect(observation: dict | None, query: str, min_score: float) -> dict:
        if not isinstance(observation, dict):
            raise ValueError("SAM3 requires a public observation payload")
        views = observation.get("rgb_views") or []
        if not isinstance(views, list):
            raise ValueError("observation rgb_views must be a list")
        fixed_id = next(
            (
                (view.get("image_handle") or {}).get("artifact_id")
                for view in views
                if isinstance(view, dict) and view.get("role") == "fixed_camera"
            ),
            None,
        )
        if not fixed_id:
            raise ValueError("observation has no fixed_camera artifact")
        frame = _load_frame(fixed_id)
        height, width = frame.shape[:2]
        inputs = processor(images=frame, text=query, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model(**inputs)
        threshold = max(0.05, float(min_score))
        result = processor.post_process_instance_segmentation(
            outputs,
            threshold=threshold,
            target_sizes=[(height, width)],
        )[0]
        boxes = result.get("boxes")
        scores = result.get("scores")
        masks = result.get("masks")
        items: list[dict[str, Any]] = []
        count = 0 if scores is None else len(scores)
        for index in range(count):
            score = float(scores[index])
            box = [float(v) for v in boxes[index].tolist()] if boxes is not None else None
            item: dict[str, Any] = {"label": query, "score": round(score, 4), "box": box}
            if masks is not None:
                mask = np.asarray(masks[index].cpu(), dtype=bool)
                area = int(mask.sum())
                item["mask_area_fraction"] = round(area / mask.size, 5)
                if area:
                    ys, xs = np.nonzero(mask)
                    item["centroid"] = [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]
            items.append(item)
        items.sort(key=lambda entry: entry["score"], reverse=True)
        return {
            "items": items,
            "provider": "sam3-hf",
            "model": model_name,
            "metadata": {
                "frame": {"height": height, "width": width},
                "threshold": threshold,
                "instances": len(items),
            },
        }

    @server.tool()
    def segment(
        query: str,
        observation: dict | None = None,
        point: list[float] | None = None,
        min_score: float = 0.2,
    ) -> dict:
        if point is not None:
            raise ValueError("point prompts are not supported; provide a text query")
        return _inspect(observation, query, min_score)

    @server.tool()
    def detect_objects(
        observation: dict | None = None,
        query: str | None = None,
        min_score: float = 0.2,
    ) -> dict:
        return _inspect(observation, query or "object", min_score)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    build_server(
        host=args.host,
        port=args.port,
        model_path=args.model_path,
        artifact_root=args.artifact_root,
        device=args.device,
    ).run(transport="streamable-http")


if __name__ == "__main__":
    main()
