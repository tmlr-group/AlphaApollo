"""Single-view locate service for the RoboDojo default toolset ablation (MoGe-2).

POST /locate with JSON {image_png_b64, intrinsics, extrinsics, pixel, table_height_m}
returns {valid, point, depth_m, scale} or {valid: false, reason}. GET /health returns
{ok, model, weights_sha256, code_sha256} (code_sha256: this file); a v1-family run records them in
its method identity and checks them again at every episode start (v0 does not).

Only what the toolset is allowed to use comes in: one RGB image, its calibration
(camera-to-world extrinsics, OpenCV axes), the marked pixel and the table height,
a robot-configuration constant. MoGe-2 predicts metric depth for the image with the
camera's horizontal field of view; the scale is then fixed so that the dominant
horizontal surface (the table top) lies at the given height, which removes the
network's scale error. The point is the marked pixel back-projected at that depth.

Run next to the agent (one process per GPU):
  python single_view_locate.py --moge-code <MoGe checkout>
      --weights <moge-2-vitl/model.pt> --port 18990
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np


def plane_scale(depth, intrinsics, extrinsics, height, stride=8):
    """Scale that puts the dominant horizontal surface of ``depth`` at z = ``height``."""

    k = np.asarray(intrinsics, dtype=np.float64)
    e = np.asarray(extrinsics, dtype=np.float64)
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[vs, us]
    rays = np.stack([(us - k[0, 2]) / k[0, 0], (vs - k[1, 2]) / k[1, 1], np.ones(us.shape)], -1)
    dz = (rays @ e[:3, :3].T)[..., 2] * d
    ok = np.isfinite(dz) & (dz < -1e-6)
    s = (height - e[2, 3]) / dz[ok]
    s = s[(s > 0.05) & (s < 20)]
    if s.size < 50:
        return None
    ls = np.log(s)
    # Fixed log-scale bins (300 bins, ~2% relative depth each) over [0.05, 20], so outlier
    # depth range (near arm or far background) never shrinks bin width and endpoints have no drift.
    edges = np.linspace(math.log(0.05), math.log(20.0), 301)
    hist, _ = np.histogram(ls, bins=edges)
    # Center-weighted 3-bin window (~+-3% relative depth) captures planar table pixels under
    # monocular tilt/noise without shifting a narrow single-bin peak to an adjacent empty bin.
    window = np.convolve(hist, [1, 2, 1], mode="same")
    i = int(np.argmax(window))
    center = 0.5 * (edges[i] + edges[i + 1])
    inliers = np.abs(ls - center) <= 0.03
    if int(inliers.sum()) < max(50, int(0.10 * s.size)):
        return None
    return float(np.median(s[inliers]))


def back_project(intrinsics, extrinsics, u, v, depth):
    k = np.asarray(intrinsics, dtype=np.float64)
    e = np.asarray(extrinsics, dtype=np.float64)
    ray = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.0])
    return e[:3, :3] @ (ray * depth) + e[:3, 3]


class Model:
    def __init__(self, code, weights, device):
        import torch

        sys.path.insert(0, code)
        from moge.model.v2 import MoGeModel

        self.torch = torch
        self.model = MoGeModel.from_pretrained(weights).to(device).eval()
        self.device = device
        self.lock = threading.Lock()
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        with open(weights, "rb") as handle:
            digest = hashlib.sha256()
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        with open(__file__, "rb") as handle:
            code = hashlib.sha256(handle.read()).hexdigest()
        self.identity = {
            "model": "MoGe-2 ViT-L (normal)",
            "weights_sha256": digest.hexdigest(),
            "code_sha256": code,
        }

    def depth(self, png: bytes, fx: float) -> np.ndarray:
        from PIL import Image

        key = hashlib.sha256(png).hexdigest() + f"@{fx:.3f}"
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
            h, w = rgb.shape[:2]
            fov_x = math.degrees(2 * math.atan(w / (2 * fx)))
            image = self.torch.tensor(rgb / 255.0, dtype=self.torch.float32, device=self.device)
            with self.torch.no_grad():
                out = self.model.infer(image.permute(2, 0, 1), fov_x=fov_x)
            depth = out["depth"].float().cpu().numpy().astype(np.float64)
            depth[~np.isfinite(depth)] = np.nan
            self.cache[key] = depth
            while len(self.cache) > 64:
                self.cache.popitem(last=False)
            return depth


def locate(model: Model, request: dict) -> dict:
    png = base64.b64decode(request["image_png_b64"])
    intrinsics = np.asarray(request["intrinsics"], dtype=np.float64)
    extrinsics = np.asarray(request["extrinsics"], dtype=np.float64)
    u, v = (int(value) for value in request["pixel"])
    height = float(request["table_height_m"])
    depth = model.depth(png, float(intrinsics[0, 0]))
    h, w = depth.shape
    if not (0 <= u < w and 0 <= v < h):
        return {"valid": False, "reason": "pixel outside the image"}
    scale = plane_scale(depth, intrinsics, extrinsics, height)
    if scale is None:
        return {
            "valid": False,
            "reason": "no table surface in this view to fix the depth scale; "
            "use two cameras or another camera",
        }
    patch = depth[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    if patch.size == 0:
        return {"valid": False, "reason": "no depth at this pixel"}
    metric = float(np.median(patch)) * scale
    point = back_project(intrinsics, extrinsics, u, v, metric)
    return {"valid": True, "point": [float(x) for x in point], "depth_m": metric, "scale": scale}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--moge-code", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18990)
    args = parser.parse_args()
    model = Model(args.moge_code, args.weights, args.device)

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code, payload):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._reply(200, {"ok": True, **model.identity})
            else:
                self._reply(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/locate":
                self._reply(404, {"error": "not found"})
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._reply(200, locate(model, request))
            except Exception as error:  # noqa: BLE001 - reported to the client
                self._reply(400, {"valid": False, "reason": f"{type(error).__name__}: {error}"})

        def log_message(self, fmt, *values):
            sys.stderr.write("single_view_locate: " + fmt % values + "\n")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"single_view_locate ready on {args.host}:{args.port} {model.identity}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
