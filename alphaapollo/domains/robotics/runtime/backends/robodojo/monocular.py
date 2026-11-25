"""Metric depth estimated from one RGB image, for RGB + calibration observation settings.

The estimate uses only the current camera image, its calibration and the robot's
proprioception; no simulator depth or object state. A general monocular metric
depth network (Depth Anything V2, metric head) predicts depth, and its scale is
corrected with points whose depth is known from proprioception and calibration:
the tool-centre points of both grippers when they are in view.
"""

import sys

import numpy as np

_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
}


def gripper_scale(prediction, intrinsics, extrinsics, eef_positions, *, window=3):
    """Median ratio of known to predicted depth at the projected gripper tool centres.

    Returns None when no gripper projects inside the image in front of the camera.
    """
    rotation = np.asarray(extrinsics, dtype=np.float64)[:3, :3]
    origin = np.asarray(extrinsics, dtype=np.float64)[:3, 3]
    k = np.asarray(intrinsics, dtype=np.float64)
    height, width = prediction.shape
    ratios = []
    for point in np.asarray(eef_positions, dtype=np.float64).reshape(-1, 3):
        x, y, z = (point - origin) @ rotation
        if z <= 0.05:
            continue
        u = int(round(k[0, 0] * x / z + k[0, 2]))
        v = int(round(k[1, 1] * y / z + k[1, 2]))
        if not (window <= u < width - window and window <= v < height - window):
            continue
        patch = prediction[v - window : v + window + 1, u - window : u + window + 1]
        patch = patch[np.isfinite(patch) & (patch > 0)]
        if patch.size:
            ratios.append(z / float(np.median(patch)))
    return float(np.median(ratios)) if ratios else None


class MonocularDepth:
    """Lazily loaded estimator; one prediction per camera and native step."""

    def __init__(self, *, code, weights, encoder="vits", device="cuda", input_size=518):
        if encoder not in _CONFIGS:
            raise ValueError(f"unknown monocular depth encoder {encoder!r}")
        self.code, self.weights, self.encoder = code, weights, encoder
        self.device, self.input_size = device, input_size
        self._model = None
        self._cache = {}

    def _load(self):
        import torch

        if self.code not in sys.path:
            sys.path.insert(0, self.code)
        from depth_anything_v2.dpt import DepthAnythingV2

        model = DepthAnythingV2(**{**_CONFIGS[self.encoder], "max_depth": 20})
        model.load_state_dict(torch.load(self.weights, map_location="cpu"))
        self._model = model.to(self.device).eval()

    def predict(self, rgb):
        import torch

        if self._model is None:
            self._load()
        with torch.no_grad():
            # The network's helper expects BGR, as read by OpenCV.
            bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
            return self._model.infer_image(bgr, self.input_size).astype(np.float64)

    def depth(self, key, rgb, calibration, eef_positions):
        """Scale-corrected metric depth for one view; cached under ``key`` (camera, step)."""
        if key not in self._cache:
            self._cache = {k: v for k, v in self._cache.items() if k[1] == key[1]}
            prediction = self.predict(rgb)
            scale = gripper_scale(
                prediction, calibration["intrinsics"], calibration["extrinsics"], eef_positions
            )
            self._cache[key] = prediction * (1.0 if scale is None else scale)
        return self._cache[key]
