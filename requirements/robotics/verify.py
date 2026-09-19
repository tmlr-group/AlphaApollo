#!/usr/bin/env python3
"""Verify the locked AlphaApollo Robotics evaluator and one LIBERO step."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
LIBEROPRO_REVISION = "13613f0cc90e3869b157d34f7a88e7d6041cd423"
OPENPI_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"

EXACT_DISTRIBUTIONS = {
    "alphaapollo": "3.1.0.dev0",
    "bddl": "1.0.1",
    "cloudpickle": "2.1.0",
    "easydict": "1.9",
    "future": "1.0.0",
    "gym": "0.25.2",
    "h5py": "3.16.0",
    "libero": "0.1.0",
    "mujoco": "2.3.7",
    "numpy": "1.26.4",
    "openpi-client": "0.1.0",
    "opencv-python": "4.6.0.66",
    "robosuite": "1.4.0",
    "torch": "2.5.1+cpu",
}


class VerificationError(RuntimeError):
    """The installed environment does not satisfy the Robotics contract."""


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise VerificationError(f"required distribution {name!r} is not installed") from exc


def verify_distribution_versions(
    expected: dict[str, str] = EXACT_DISTRIBUTIONS,
    version_reader: Callable[[str], str] = _distribution_version,
) -> dict[str, str]:
    """Require the compatibility-defining versions from the locked environment."""

    resolved: dict[str, str] = {}
    for name, required in expected.items():
        actual = version_reader(name)
        if actual != required:
            raise VerificationError(f"distribution {name!r} must be {required}, found {actual}")
        resolved[name] = actual
    return resolved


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


def expected_libero_config(repository: Path, venv: Path) -> dict[str, str]:
    package_root = repository / "third_party" / "libero" / "libero" / "libero"
    return {
        "benchmark_root": str(package_root.resolve()),
        "bddl_files": str((package_root / "bddl_files").resolve()),
        "init_states": str((package_root / "init_files").resolve()),
        "datasets": str((venv / "libero" / "datasets").resolve()),
        "assets": str((package_root / "assets").resolve()),
    }


def verify_libero_config(repository: Path, venv: Path) -> Path:
    config_root = (venv / "libero").resolve()
    configured_root = Path(os.environ.get("LIBERO_CONFIG_PATH", config_root)).resolve()
    if configured_root != config_root:
        raise VerificationError(
            f"LIBERO_CONFIG_PATH must be {config_root}, found {configured_root}"
        )
    os.environ["LIBERO_CONFIG_PATH"] = str(config_root)
    config_file = config_root / "config.yaml"
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VerificationError(f"cannot read LIBERO config {config_file}: {exc}") from exc
    expected = expected_libero_config(repository, venv)
    if config != expected:
        raise VerificationError(
            f"LIBERO config {config_file} does not match the pinned checkout and environment"
        )
    for key in ("benchmark_root", "bddl_files", "init_states", "datasets", "assets"):
        if not Path(config[key]).is_dir():
            raise VerificationError(f"LIBERO config path {key!r} does not exist: {config[key]}")
    return config_file


def verify_libero_source_registration(
    repository: Path,
    venv: Path,
    purelib: Path | None = None,
) -> Path:
    """Require the venv-local path registration for LIBERO's nested sources."""

    site_packages = Path(sysconfig.get_path("purelib") if purelib is None else purelib).resolve()
    if not _inside(site_packages, venv):
        raise VerificationError(
            f"Robotics site-packages must be inside {venv.resolve()}, found {site_packages}"
        )
    registration = site_packages / "alphaapollo_libero_source.pth"
    expected = str((repository / "third_party" / "libero").resolve())
    try:
        registered = registration.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise VerificationError(
            f"cannot read LIBERO source registration {registration}: {exc}"
        ) from exc
    if registered != [expected]:
        raise VerificationError(
            f"LIBERO source registration must contain only {expected!r}, found {registered!r}"
        )
    return registration


def verify_robosuite_private_macros(venv: Path, purelib: Path | None = None) -> Path:
    """Require the venv-local Robosuite macros that avoid its global /tmp logger."""

    site_packages = Path(sysconfig.get_path("purelib") if purelib is None else purelib).resolve()
    if not _inside(site_packages, venv):
        raise VerificationError(
            f"Robotics site-packages must be inside {venv.resolve()}, found {site_packages}"
        )
    robosuite_root = site_packages / "robosuite"
    public_macros = robosuite_root / "macros.py"
    private_macros = robosuite_root / "macros_private.py"
    if robosuite_root.is_symlink() or not robosuite_root.is_dir():
        raise VerificationError(
            f"installed Robosuite package must be a regular directory: {robosuite_root}"
        )
    for macros in (public_macros, private_macros):
        if macros.is_symlink() or not macros.is_file():
            raise VerificationError(f"Robosuite macros must be a regular file: {macros}")
    try:
        public_contents = public_macros.read_bytes()
        private_contents = private_macros.read_bytes()
    except OSError as exc:
        raise VerificationError(f"cannot read venv-local Robosuite macros: {exc}") from exc
    if private_contents != public_contents:
        raise VerificationError(
            f"private Robosuite macros must match the locked installation: {private_macros}"
        )
    return private_macros


def verify_cpu_torch_runtime(torch_module: Any) -> None:
    """Reject accelerator runtimes even if distribution metadata was forged or drifted."""

    cuda_version = getattr(torch_module.version, "cuda", None)
    hip_version = getattr(torch_module.version, "hip", None)
    if cuda_version is not None:
        raise VerificationError(
            f"the evaluator must use CPU-only Torch, found CUDA build {cuda_version}"
        )
    if hip_version is not None:
        raise VerificationError(
            f"the evaluator must use CPU-only Torch, found ROCm build {hip_version}"
        )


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


def verify_environment() -> dict[str, Any]:
    if sys.version_info[:2] != (3, 11):
        raise VerificationError(
            f"Python 3.11 is required, found {sys.version_info.major}.{sys.version_info.minor}"
        )
    venv = Path(sys.prefix).resolve()
    marker = venv / ".alphaapollo-robotics-environment.json"
    if not marker.is_file():
        raise VerificationError(f"Robotics environment marker is missing: {marker}")

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    os.environ.setdefault("MPLBACKEND", "Agg")

    versions = verify_distribution_versions()
    verify_source_checkout(REPOSITORY_ROOT / "third_party" / "libero", LIBERO_REVISION)
    verify_source_checkout(REPOSITORY_ROOT / "third_party" / "liberopro", LIBEROPRO_REVISION)
    verify_source_checkout(REPOSITORY_ROOT / "third_party" / "openpi", OPENPI_REVISION)
    config_file = verify_libero_config(REPOSITORY_ROOT, venv)
    source_registration = verify_libero_source_registration(REPOSITORY_ROOT, venv)
    robosuite_macros = verify_robosuite_private_macros(venv)

    origins = {
        "alphaapollo": require_module_origin("alphaapollo", REPOSITORY_ROOT / "alphaapollo"),
        "alphaapollo_mcp_bridge": require_module_origin(
            "alphaapollo.reasoning.runtime.external.bridge.mcp_server",
            REPOSITORY_ROOT / "alphaapollo",
        ),
        "libero.libero": require_module_origin(
            "libero.libero",
            REPOSITORY_ROOT / "third_party" / "libero" / "libero" / "libero",
        ),
        "openpi_client": require_module_origin(
            "openpi_client",
            REPOSITORY_ROOT
            / "third_party"
            / "openpi"
            / "packages"
            / "openpi-client"
            / "src"
            / "openpi_client",
        ),
        "robosuite": require_module_origin("robosuite", robosuite_macros.parent),
        "robosuite_camera_utils": require_module_origin(
            "robosuite.utils.camera_utils", robosuite_macros.parent
        ),
    }
    if "robosuite.utils.log_utils" in sys.modules:
        raise VerificationError(
            "Robosuite imported its global /tmp logger instead of the venv-local private macros"
        )

    import imageio_ffmpeg
    import pyarrow
    import torch

    verify_cpu_torch_runtime(torch)
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if not ffmpeg.is_file():
        raise VerificationError(f"imageio-ffmpeg executable is missing: {ffmpeg}")

    run_libero_smoke()
    return {
        "config": str(config_file),
        "ffmpeg": str(ffmpeg),
        "graphics": os.environ["MUJOCO_GL"],
        "origins": {name: str(path) for name, path in origins.items()},
        "pyarrow": pyarrow.__version__,
        "robosuite_macros": str(robosuite_macros),
        "source_registration": str(source_registration),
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
