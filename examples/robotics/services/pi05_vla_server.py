"""MCP VLA service wrapping the RLinf Pi0.5 LIBERO policy.

Serves the same ``vla_act`` wire contract as the deterministic demo fixture,
backed by a real Pi0.5 checkpoint loaded through ``rlinf``. The service runs on
the same host as the workflow and reads camera frames directly from the shared
artifact store (``root/<digest[:2]>/<digest>``) named by the observation's
``artifact_roles``.

Image orientation: Pi0.5's LIBERO training pipeline rotates the raw MuJoCo
buffer 180 degrees. The canonical Backend contract now stores raw frames, so
``--stored-orientation`` defaults to ``raw`` and this adapter owns the model
transform. The other values remain available only for reading artifacts made
by older deployments.
"""

from __future__ import annotations

import argparse
import io
import re
import time
from pathlib import Path
from typing import Any

_STORED_ORIENTATIONS = ("raw", "upright", "rotate_180")
_DEFAULT_STORED_ORIENTATION = "raw"
# Artifact ids arrive in an unauthenticated request body and are joined onto
# the artifact root, so only the store's own identifier shape is accepted: a
# lowercase 64-character sha256 digest (see ArtifactStore._validate_sha256_digest).
_ARTIFACT_ID = re.compile(r"[0-9a-f]{64}")


def _artifact_path(artifact_root: Path, artifact_id: str) -> Path:
    if not isinstance(artifact_id, str) or not _ARTIFACT_ID.fullmatch(artifact_id):
        raise ValueError(f"artifact id {artifact_id!r} is not a sha256 hex digest")
    return artifact_root / artifact_id[:2] / artifact_id


def _to_pi05_training_orientation(image: Any, *, stored_orientation: str) -> Any:
    """Map a stored LIBERO frame to Pi0.5's 180-degree training view."""

    if stored_orientation == "raw":
        return image[::-1, ::-1]
    if stored_orientation == "upright":
        return image[:, ::-1]
    if stored_orientation == "rotate_180":
        return image
    raise ValueError(f"stored_orientation must be one of {_STORED_ORIENTATIONS}")


def _load_model(model_path: str):
    import torch
    from omegaconf import OmegaConf
    from rlinf.models.embodiment.openpi import get_model as get_openpi_model

    cfg = OmegaConf.create(
        {
            "model_type": "openpi",
            "model_path": model_path,
            "precision": None,
            "num_action_chunks": 5,
            "action_dim": 7,
            "is_lora": False,
            "lora_rank": 32,
            "use_proprio": True,
            "num_steps": 5,
            "add_value_head": False,
            "openpi": {
                "config_name": "pi05_libero",
                "num_images_in_input": 2,
                "noise_level": 0.5,
                "action_chunk": 5,
                "num_steps": 5,
                "train_expert_only": True,
                "action_env_dim": 7,
                "noise_method": "flow_sde",
                "add_value_head": False,
                "value_after_vlm": False,
                "value_vlm_mode": "mean_token",
                "detach_critic_input": None,
                "use_dsrl": False,
            },
        }
    )
    start = time.time()
    model = get_openpi_model(cfg, torch_dtype=None).cuda().eval()
    print(f"pi0.5 ready in {time.time() - start:.1f}s ({model_path})", flush=True)
    return model, torch


def _quat2axisangle(quat):
    import numpy as np

    quat = np.asarray(quat, dtype=np.float64).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(quat[3])) / den


def build_server(
    *,
    host: str,
    port: int,
    model_path: str,
    artifact_root: Path,
    stored_orientation: str,
):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit("the 'mcp' package is required to serve pi05_vla_server") from exc
    import imageio.v2 as imageio
    import numpy as np

    if stored_orientation not in _STORED_ORIENTATIONS:
        raise SystemExit(f"--stored-orientation must be one of {_STORED_ORIENTATIONS}")
    model, torch = _load_model(model_path)
    server = FastMCP("alphaapollo-pi05-vla", host=host, port=port)

    def _load_frame(artifact_id: str):
        path = _artifact_path(artifact_root, artifact_id)
        if not path.is_file():
            raise ValueError(f"artifact {artifact_id!r} not found under {artifact_root}")
        image = np.asarray(imageio.imread(io.BytesIO(path.read_bytes())))
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"artifact {artifact_id!r} must decode to HxWx3 RGB")
        # Recover the policy's training view (raw MuJoCo buffer rotated 180°)
        # from however the artifact was stored.
        image = _to_pi05_training_orientation(
            image,
            stored_orientation=stored_orientation,
        )
        return np.ascontiguousarray(image, dtype=np.uint8)

    @server.tool()
    def vla_act(
        instruction: str,
        observation: dict | None = None,
        max_actions: int = 1,
    ) -> dict:
        if not isinstance(observation, dict):
            raise ValueError("pi0.5 requires a public observation payload")
        views = observation.get("rgb_views") or []
        if not isinstance(views, list):
            raise ValueError("observation rgb_views must be a list")
        handles = {
            view.get("role"): view.get("image_handle")
            for view in views
            if isinstance(view, dict) and isinstance(view.get("image_handle"), dict)
        }
        fixed_id = (handles.get("fixed_camera") or {}).get("artifact_id")
        if not fixed_id:
            raise ValueError("observation has no fixed_camera artifact")
        main = _load_frame(fixed_id)[None]
        wrist = None
        wrist_id = (handles.get("wrist_camera") or {}).get("artifact_id")
        if wrist_id:
            wrist = _load_frame(wrist_id)[None]

        proprio = observation.get("proprioception") or {}
        missing = [
            key
            for key in (
                "end_effector_position_m",
                "end_effector_quaternion_xyzw",
                "gripper_joint_positions_m",
            )
            if key not in proprio
        ]
        if missing:
            raise ValueError(f"observation proprio is missing {missing}")
        state = np.concatenate(
            [
                np.asarray(proprio["end_effector_position_m"], dtype=np.float32),
                _quat2axisangle(proprio["end_effector_quaternion_xyzw"]).astype(np.float32),
                np.asarray(proprio["gripper_joint_positions_m"], dtype=np.float32),
            ]
        )[None]

        env_obs: dict[str, Any] = {
            "main_images": main,
            "wrist_images": wrist,
            "extra_view_images": None,
            "task_descriptions": [str(instruction)],
            "states": state.astype(np.float32),
        }
        with torch.no_grad():
            actions, _ = model.predict_action_batch(env_obs, mode="eval")
        chunk = (
            actions.detach().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions)
        ).astype(np.float32)
        chunk = chunk.reshape(-1, chunk.shape[-1])
        limit = max(1, int(max_actions))
        return {
            "actions": [
                {
                    "kind": "continuous",
                    "arguments": {"values": [float(v) for v in row]},
                    "provenance": {"service": "pi05-vla", "chunk_index": index},
                }
                for index, row in enumerate(chunk[:limit])
            ],
            "provider": "pi05-vla",
            "model": "RLinf-Pi05-LIBERO-130-fullshot-SFT",
            "metadata": {"chunk_size": int(chunk.shape[0]), "state_dim": int(state.shape[-1])},
        }

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--stored-orientation", default=_DEFAULT_STORED_ORIENTATION)
    args = parser.parse_args()
    build_server(
        host=args.host,
        port=args.port,
        model_path=args.model_path,
        artifact_root=args.artifact_root,
        stored_orientation=args.stored_orientation,
    ).run(transport="streamable-http")


if __name__ == "__main__":
    main()
