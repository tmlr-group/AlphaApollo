#!/usr/bin/env python3
"""Check pinned container sources and execute one real LIBERO reset/step."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"


class VerificationError(RuntimeError):
    """The installed environment does not satisfy the Robotics contract."""


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def require_module_origin(name: str, root: Path) -> Path:
    """Import one module and reject an ambient package that shadows the pin."""

    module = importlib.import_module(name)
    source = getattr(module, "__file__", None)
    if not isinstance(source, str) or not source:
        raise VerificationError(f"module {name!r} exposes no source file")
    resolved = Path(source).resolve()
    if not _inside(resolved, root):
        raise VerificationError(
            f"module {name!r} resolved to {resolved}, outside pinned source {root.resolve()}"
        )
    return resolved


def _git_output(checkout: Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ("git", "-C", os.fspath(checkout), *args),
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise VerificationError(f"cannot inspect {checkout}: {detail.strip()}") from exc
    return completed.stdout.strip()


def verify_source_checkout(path: Path, expected_revision: str) -> None:
    """Require one exact, clean source checkout."""

    if not (path / ".git").exists():
        raise VerificationError(f"source checkout is not initialized: {path}")
    revision = _git_output(path, "rev-parse", "HEAD")
    if revision != expected_revision:
        raise VerificationError(
            f"source checkout {path} must be {expected_revision}, found {revision}"
        )
    changes = _git_output(path, "status", "--porcelain", "--untracked-files=normal")
    if changes:
        raise VerificationError(f"source checkout has local changes: {path}")


def _smoke_task() -> tuple[Any, Any, Any]:
    from alphaapollo.common.execution.robotics import EpisodeResetContext, RobotAction, RobotTask

    task_name = "pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate"
    task = RobotTask(
        task_id="installation-smoke-libero-spatial-3-0",
        benchmark="libero",
        instruction="pick up the black bowl on the cookie box and place it on the plate",
        environment_version="libero-runtime-v1",
        backend_metadata={
            "suite": "libero_spatial",
            "task_order_index": 0,
            "task_index": 3,
            "task_name": task_name,
            "problem_folder": "libero_spatial",
            "bddl_file": f"{task_name}.bddl",
            "init_states_file": f"{task_name}.pruned_init",
            "source_revision": LIBERO_REVISION,
        },
    )
    context = EpisodeResetContext(
        episode_id="installation-smoke",
        initial_state_index=0,
        simulator_seed=0,
    )
    action = RobotAction(
        kind="continuous",
        arguments={"values": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]},
        provenance={"source": "requirements/robotics/verify.py"},
    )
    return task, context, action


def exercise_backend(backend: Any, task: Any, context: Any, action: Any) -> None:
    """Exercise reset, observe, and one action while always closing the backend."""

    try:
        reset = backend.reset(task, context)
        observed = backend.observe()
        if observed != reset.observation:
            raise VerificationError("LIBERO observe() did not return the reset observation")
        transition = backend.execute(action)
        if transition.steps_used != 1:
            raise VerificationError(
                f"LIBERO smoke must consume one step, consumed {transition.steps_used}"
            )
        if not reset.observation.artifact_refs:
            raise VerificationError("LIBERO reset produced no camera artifacts")
        if not transition.observation.artifact_refs:
            raise VerificationError("LIBERO step produced no camera artifacts")
    finally:
        backend.close()


def run_libero_smoke() -> None:
    from alphaapollo.common.execution.robotics.backends import LiberoBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    task, context, action = _smoke_task()
    with tempfile.TemporaryDirectory(prefix="alphaapollo-robotics-smoke-") as temporary:
        backend = LiberoBackend(
            artifact_store=ArtifactStore(Path(temporary) / "artifacts"),
            camera_height=64,
            camera_width=64,
        )
        exercise_backend(backend, task, context, action)


def configure(checkout: Path) -> Path:
    """Read existing upstream configuration without prompting or fabricating paths."""
    import yaml

    folder = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser().resolve()
    config = folder / "config.yaml"
    if not config.is_file():
        raise VerificationError(f"LIBERO config is missing: {config}")
    value = yaml.safe_load(config.read_text())
    if not isinstance(value, dict):
        raise VerificationError("LIBERO config must be a mapping")
    package = checkout / "libero" / "libero"
    for key, name in (
        ("bddl_files", "bddl_files"),
        ("init_states", "init_files"),
        ("assets", "assets"),
    ):
        expected = (package / name).resolve()
        actual = value.get(key)
        if (
            not isinstance(actual, str)
            or Path(actual).expanduser().resolve() != expected
            or not expected.is_dir()
        ):
            raise VerificationError(f"LIBERO {key} must identify existing pinned source {expected}")
    return config


def verify_camera_utils() -> Path:
    """Import the depth/calibration path so missing h5py fails before readiness."""
    robosuite = importlib.import_module("robosuite")
    return require_module_origin(
        "robosuite.utils.camera_utils", Path(robosuite.__file__).resolve().parent
    )


def verify_environment() -> dict[str, Any]:
    from alphaapollo.common.execution.robotics.sources import source

    checkout = source("libero")
    verify_source_checkout(checkout, LIBERO_REVISION)
    temporary = os.environ.get("TMPDIR")
    if not temporary or not Path(temporary).is_absolute() or not Path(temporary).is_dir():
        raise VerificationError("TMPDIR must name an existing operator-owned absolute directory")
    configure(checkout)
    origin = require_module_origin("libero.libero", checkout / "libero" / "libero")
    camera_utils = verify_camera_utils()
    versions = {
        name: importlib.metadata.version(name)
        for name in ("h5py", "mujoco", "numpy", "robosuite", "torch")
    }
    run_libero_smoke()
    return {
        "kind": "real_simulator",
        "policy_evaluated": False,
        "formal_certification": False,
        "source_revision": LIBERO_REVISION,
        "source": str(checkout),
        "origin": str(origin),
        "camera_utils": str(camera_utils),
        "versions": versions,
    }


def main() -> int:
    try:
        result = verify_environment()
    except Exception as exc:  # noqa: BLE001 - CLI boundary must name every failed check
        print(f"Robotics verification failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    print("Robotics verification passed: LIBERO reset, observe, and step succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
