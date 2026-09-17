#!/usr/bin/env python3
"""Verify pinned RoboMME dependencies and execute one real public-test reset/step.

This is a simulator readiness check, not a policy score or formal evaluation.
The default CPU renderer requires a working software Vulkan driver on the host.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

REVISION = "856bc3a189d4172f3f47dbee4424d585f8d78db3"
POLICY = "ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
MANISKILL = "07be6fbc66350ddca200abfb0a11b692f078f7fd"
VERSIONS = {
    "torch": "2.9.1",
    "torchvision": "0.24.1",
    "sapien": "3.0.2",
    "numpy": "1.26.4",
    "gymnasium": "0.29.1",
    "mani-skill": "3.0.0b21",
}


def _git(source: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(source), *arguments], text=True, stderr=subprocess.STDOUT
    ).strip()


def editable(provenance: dict[str, Any]) -> None:
    """Verify the real Git tree and import origin of a local editable install."""
    location = urlsplit(provenance.get("url", ""))
    if (
        provenance.get("dir_info", {}).get("editable") is not True
        or location.scheme != "file"
        or location.netloc not in {"", "localhost"}
        or location.query
        or location.fragment
    ):
        raise RuntimeError("ManiSkill installation is not bound to the official Git commit")
    checkout = Path(unquote(location.path)).resolve()
    if (
        not (checkout / ".git").exists()
        or _git(checkout, "rev-parse", "HEAD") != MANISKILL
        or _git(checkout, "status", "--porcelain", "--untracked-files=normal")
    ):
        raise RuntimeError("ManiSkill editable source must be clean at the official Git commit")
    package = importlib.util.find_spec("mani_skill")
    if (
        package is None
        or package.origin is None
        or Path(package.origin).resolve().parent != (checkout / "mani_skill").resolve()
    ):
        raise RuntimeError("ManiSkill import resolves outside the verified editable source")


def validate(source: Path, component: str = "simulator") -> dict[str, Any]:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("RoboMME verification requires Python 3.11")
    revision = REVISION if component == "simulator" else POLICY
    if _git(source, "rev-parse", "HEAD") != revision:
        raise RuntimeError("source revision differs from the official pin")
    if _git(source, "status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("source checkout has local changes")
    versions = (
        VERSIONS
        if component == "simulator"
        else {
            "torch": "2.7.1",
            "jax": "0.5.3",
            "flax": "0.10.2",
            "transformers": "4.53.2",
            "orbax-checkpoint": "0.11.13",
            "numpy": "1.26.4",
            "pytest": "8.3.5",
        }
    )
    installed = {name: importlib.metadata.version(name) for name in versions}
    for name, expected in versions.items():
        if installed[name].split("+")[0] != expected:
            raise RuntimeError(f"{name}: expected {expected}, got {installed[name]}")
    packages = (
        {"robomme": source / "src" / "robomme"}
        if component == "simulator"
        else {
            "openpi": source / "src" / "openpi",
            "openpi_client": source / "packages" / "openpi-client" / "src" / "openpi_client",
        }
    )
    for name, location in packages.items():
        package = importlib.util.find_spec(name)
        if package is None or package.origin is None:
            raise RuntimeError(f"{name} package is not installed")
        if Path(package.origin).resolve().parent != location.resolve():
            raise RuntimeError(f"{name} import resolves outside the pinned source checkout")
    if component == "simulator":
        direct = importlib.metadata.distribution("mani-skill").read_text("direct_url.json")
        provenance = json.loads(direct) if direct is not None else {}
        if provenance.get("vcs_info", {}).get("commit_id") != MANISKILL:
            editable(provenance)
    if component == "policy":
        # The pinned policy imports pytest in gemma_pytorch.py at runtime.
        importlib.import_module("pytest")
    return {
        "python": platform.python_version(),
        "versions": installed,
        "source_revision": revision,
        "maniskill_revision": MANISKILL if component == "simulator" else None,
        "source": str(source.resolve()),
    }


def _array(value: Any) -> Any:
    import numpy as np

    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _observation(observation: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    keys = ("front_rgb_list", "wrist_rgb_list", "joint_state_list", "gripper_state_list")
    lengths = {key: len(observation[key]) for key in keys}
    if not lengths[keys[0]] or len(set(lengths.values())) != 1:
        raise RuntimeError(f"unaligned or empty observation history: {lengths}")
    frames = {}
    for key in keys:
        value = _array(observation[key][-1])
        if key.endswith("rgb_list") and (value.ndim != 3 or value.shape[-1] != 3):
            raise RuntimeError(f"{key}: expected an RGB frame, got {value.shape}")
        if not np.isfinite(value).all():
            raise RuntimeError(f"{key}: nonfinite observation values")
        if key.endswith("rgb_list") and (value.dtype != np.uint8 or np.ptp(value) == 0):
            raise RuntimeError(f"{key}: renderer produced an invalid or uniform RGB frame")
        frames[key] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    return {"history_lengths": lengths, "last_frames": frames}


def run(task: str, episode: int) -> dict[str, Any]:
    import numpy as np
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    builder = BenchmarkEnvBuilder(
        env_id=task, dataset="test", action_space="joint_angle", gui_render=False, max_steps=1300
    )
    seed, difficulty = builder.resolve_episode(episode)
    if builder.get_episode_num() != 50 or seed is None or not difficulty:
        raise RuntimeError("official public-test episode metadata is incomplete")
    environment = builder.make_env_for_episode(episode)
    try:
        observation, _ = environment.reset()
        reset = _observation(observation)
        # Hold the actual seven joint positions and request an open gripper.
        # This is a single simulator smoke action, not a policy prediction.
        joints = _array(environment.unwrapped.agent.robot.qpos).reshape(-1)[:7]
        action = np.concatenate([joints, [1.0]]).astype(np.float32)
        observation, reward, terminated, truncated, info = environment.step(action)
        if info.get("status") == "error":
            raise RuntimeError(f"official wrapper reported error: {info.get('error_message')}")
        return {
            "task": task,
            "split": "test",
            "simulation_device": str(environment.unwrapped._sim_device),
            "render_device": str(environment.unwrapped._render_device),
            "render_pci": environment.unwrapped._render_device.pci_string,
            "episode_idx": episode,
            "episode_seed": seed,
            "difficulty": difficulty,
            "reset": reset,
            "step": _observation(observation),
            "external_steps": 1,
            "action": action.tolist(),
            "reward": _array(reward).tolist(),
            "terminated": _array(terminated).tolist(),
            "truncated": _array(truncated).tolist(),
            "status": info.get("status"),
        }
    finally:
        environment.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="StopCube")
    parser.add_argument("--component", choices=("simulator", "policy"), default="simulator")
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args(argv)
    if not 0 <= args.episode < 50:
        parser.error("episode must be in [0, 50)")
    # Reserve a new report before expensive initialization; do not overwrite.
    with args.output.open("x") as output:
        report: dict[str, Any] = {
            "kind": "real_simulator_smoke"
            if args.component == "simulator"
            else "policy_dependencies",
            "formal_certification": False,
            "status": "running",
            "policy_evaluated": False,
        }
        json.dump(report, output, indent=2)
        output.flush()
        started = time.monotonic()
        try:
            os.environ.setdefault("SAPIEN_RENDER_DEVICE", "cpu")
            if os.environ["SAPIEN_RENDER_DEVICE"] == "cpu":
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
            requested = os.environ["SAPIEN_RENDER_DEVICE"]
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if args.component == "simulator" and requested != "cpu":
                if not visible or "," in visible or visible == "-1":
                    raise RuntimeError(
                        "GPU verification requires one explicit CUDA_VISIBLE_DEVICES"
                    )
            report["requested_render_device"] = requested
            report["cuda_visible_devices"] = visible
            report["dependencies"] = validate(args.source, args.component)
            if args.component == "simulator":
                report["simulator"] = run(args.task, args.episode)
            report["status"] = "passed"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            report["wall_seconds"] = time.monotonic() - started
            output.seek(0)
            output.truncate()
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
