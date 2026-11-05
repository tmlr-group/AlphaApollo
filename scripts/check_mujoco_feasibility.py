#!/usr/bin/env python3
"""Measure the upstream CPU scene before implementing the Core robot adapter.

This exercises MuJoCo directly, without an agent, renderer, benchmark, or Alpha
package. It does not establish the model-driven standalone acceptance gate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path


def measure(scene: Path, expected_version: str) -> dict:
    import mujoco

    version = importlib.metadata.version("mujoco")
    if version != expected_version:
        raise ValueError(f"expected mujoco {expected_version}, found {version}")
    unexpected = [
        name
        for name in ("alphaapollo", "alphacore", "alphadiana", "alphahebe")
        if importlib.util.find_spec(name) is not None
    ]
    if unexpected:
        raise ValueError(f"upstream-only preflight requires absent Alpha packages: {unexpected}")
    model = mujoco.MjModel.from_xml_path(str(scene))
    if (model.nq, model.nv, model.nu) != (1, 1, 1):
        raise ValueError("the frozen scene must have one position, velocity, and actuator")
    data = mujoco.MjData(model)
    episodes = []
    for _ in range(2):
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        if float(data.time) != 0 or float(data.qpos[0]) != 0:
            raise AssertionError("reset did not restore the explicit initial state")
        samples = []
        data.ctrl[0] = 0.25
        for step in range(400):
            mujoco.mj_step(model, data)
            if not all(math.isfinite(float(v)) for v in (data.qpos[0], data.qvel[0])):
                raise AssertionError("nonfinite simulator state")
            if step in (0, 99, 199, 399):
                samples.append(
                    {
                        "step": step + 1,
                        "time": float(data.time),
                        "position": float(data.qpos[0]),
                        "velocity": float(data.qvel[0]),
                    }
                )
        if abs(float(data.qpos[0]) - 0.25) > 0.001:
            raise AssertionError("fixed action did not reach the 1 mm target tolerance")
        if not math.isclose(float(data.time), 2.0, abs_tol=1e-10):
            raise AssertionError("unexpected simulator time/horizon")
        episodes.append(samples)
    if episodes[0] != episodes[1]:
        raise AssertionError("the two reset episodes differ")
    # No rendering context, process or server is created; native arrays have
    # Python-owned lifetime. Do not report this as adapter close() coverage.
    del data, model
    return {
        "status": "passed",
        "scope": "upstream_numeric_cpu_only",
        "mujoco_version": version,
        "module": mujoco.__file__,
        "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
        "episodes": episodes,
        "alpha_packages_absent": True,
        "renderer_created": False,
        "model_calls": 0,
        "limitations": [
            "Core adapter not exercised",
            "no model-selected actions",
            "no rendering, benchmark, GPU or server qualification",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; retain the earlier attempt")
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "scene": str(args.scene.resolve()),
    }
    try:
        report.update(measure(args.scene.resolve(), args.expected_version))
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
