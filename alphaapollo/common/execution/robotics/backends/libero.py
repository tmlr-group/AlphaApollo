# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""In-process LIBERO backend driving the official simulator directly.

Tasks arrive through the prepared-dataset private payload produced by
``alphaapollo.data_preprocess.robotics.prepare_libero`` (#260): the payload's
task-spec fields land in
:attr:`RobotTask.backend_metadata` and identify one task inside one suite. The
backend owns the simulator lifecycle and remains the only authority on episode
termination and success.

The backend owns standard LIBERO and the native LIBERO-Pro source identity.
Both upstream checkouts use the ``libero.libero`` import root, so the native
profile is guarded by a separate checkout preflight and must run in its
dedicated runtime environment.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import logging
import math
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from contextvars import copy_context
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.robotics._libero_initial_states import (
    libero_initial_state_load_context,
)
from alphaapollo.common.execution.robotics.backends.recording import (
    EpisodeRecorder,
    VideoSinkFactory,
    open_mp4_sink,
)
from alphaapollo.common.execution.robotics.evidence import recording_execution_metadata
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.protocol import (
    RobotEvidenceError,
    RobotProtocolError,
)
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore

logger = logging.getLogger(__name__)

ImageEncoder = Callable[[Any], bytes]
DepthConverter = Callable[[Any, Any], Any]
Clock = Callable[[], str]
SuiteLoader = Callable[[str, int], Any]
EnvFactory = Callable[..., Any]

LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_90",
    "libero_10",
)
LIBEROPRO_SUITES = tuple(
    f"{base}_{perturbation}"
    for base in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    for perturbation in ("object", "swap", "lan", "task")
)


@dataclass(frozen=True)
class LiberoDistribution:
    """One prepared ``benchmark`` label bound to the package that executes it.

    ``distribution`` is the PyPI distribution the preparer pins, or ``None``
    when the benchmark runs from an official checkout that is not published as
    a wheel. It is what makes the prepared ``package_distribution`` and
    ``package_version`` fields load-bearing at reset.
    """

    benchmark: str
    import_root: str
    distribution: str | None
    suites: tuple[str, ...]


LIBERO_DISTRIBUTIONS = (
    LiberoDistribution(
        benchmark="libero",
        import_root="libero.libero",
        distribution=None,
        suites=LIBERO_SUITES,
    ),
    LiberoDistribution(
        benchmark="liberopro",
        import_root="libero.libero",
        distribution=None,
        suites=LIBEROPRO_SUITES,
    ),
)


def _index_distributions() -> tuple[dict[str, LiberoDistribution], dict[str, LiberoDistribution]]:
    """Build the benchmark and suite lookups, refusing any ambiguous name.

    A suite that appeared under two benchmarks would make the package choice
    depend on which lookup ran first, which is the one failure this module
    exists to prevent. Reject it at import instead.
    """

    by_benchmark: dict[str, LiberoDistribution] = {}
    by_suite: dict[str, LiberoDistribution] = {}
    for record in LIBERO_DISTRIBUTIONS:
        if record.benchmark in by_benchmark:
            raise RuntimeError(f"duplicate LIBERO benchmark label {record.benchmark!r}")
        by_benchmark[record.benchmark] = record
        for suite in record.suites:
            owner = by_suite.get(suite)
            if owner is not None:
                raise RuntimeError(
                    f"LIBERO suite {suite!r} is claimed by both benchmark "
                    f"{owner.benchmark!r} and {record.benchmark!r}"
                )
            by_suite[suite] = record
    return by_benchmark, by_suite


_DISTRIBUTION_BY_BENCHMARK, _DISTRIBUTION_BY_SUITE = _index_distributions()

ACTION_DIM = 7

_IMAGE_ROLES = {
    "agentview_image": "fixed_camera",
    "robot0_eye_in_hand_image": "wrist_camera",
}
_DEPTH_ROLES = {
    "agentview_depth": "fixed_camera",
    "robot0_eye_in_hand_depth": "wrist_camera",
}
_PROPRIO_KEYS = (
    "robot0_joint_pos",
    "robot0_gripper_qpos",
    "robot0_eef_pos",
    "robot0_eef_quat",
)
_REQUIRED_SPEC_FIELDS = (
    "suite",
    "task_order_index",
    "task_index",
    "task_name",
    "problem_folder",
    "bddl_file",
    "init_states_file",
)
_OPTIONAL_SPEC_STRINGS = ("demonstration_id", "demonstration_path")
#: How this Backend stores every RGB frame it renders: the raw MuJoCo buffer,
#: bottom-up. Declared in the observation metadata and consumed by the episode
#: video below, from one constant so the two can never disagree.
_LIBERO_IMAGE_ORIENTATION = "raw"
_OFFICIAL_LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
_OFFICIAL_LIBERO_CHECKOUT = Path(__file__).resolve().parents[5] / "third_party" / "libero"
_OFFICIAL_LIBEROPRO_REVISION = "13613f0cc90e3869b157d34f7a88e7d6041cd423"
_OFFICIAL_LIBEROPRO_CHECKOUT = Path(__file__).resolve().parents[5] / "third_party" / "liberopro"


class LiberoConformanceError(RuntimeError):
    """The pinned official LIBERO terminal signals disagree."""

    def __init__(
        self,
        message: str,
        *,
        steps_used: int,
        official_done: bool,
        official_success: bool,
        observation: RobotObservation,
        info: Mapping[str, Any],
    ) -> None:
        super().__init__(message)
        self.steps_used = steps_used
        self.official_done = official_done
        self.official_success = official_success
        self.observation = observation
        self.info = dict(info)


class _LiberoProtocolValueError(RobotProtocolError, ValueError):
    """Protocol error that preserves legacy direct-backend ``ValueError`` catches."""


class _LiberoEvidenceValueError(RobotEvidenceError, ValueError):
    """Evidence error that preserves legacy direct-backend ``ValueError`` catches."""


class _LiberoProtocolTypeError(RobotProtocolError, TypeError):
    """Protocol error that preserves legacy direct-backend ``TypeError`` catches."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _encode_png(image: Any) -> bytes:
    """Encode an RGB observation without importing robotics extras at module load."""

    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO image encoding requires the optional robotics dependencies"
        ) from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"LIBERO RGB image must have HxWx3 shape, got {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    return iio.imwrite("<bytes>", array, extension=".png")


def _distribution_for_suite(suite: str) -> LiberoDistribution:
    """Resolve the package that owns one suite name.

    Both defaults below take a suite name rather than a benchmark label, so
    this lookup is the point at which they choose a package. It is safe only
    because suite names are unique across :data:`LIBERO_DISTRIBUTIONS`, which
    :func:`_index_distributions` enforces at import, and because
    :func:`_task_spec` has already refused any suite that does not belong to
    the benchmark the task declared.
    """

    record = _DISTRIBUTION_BY_SUITE.get(suite)
    if record is None:
        raise ValueError(
            f"LIBERO suite {suite!r} belongs to no supported benchmark; expected one of "
            f"{sorted(_DISTRIBUTION_BY_SUITE)}"
        )
    return record


def _import_distribution(distribution: LiberoDistribution, submodule: str | None = None) -> Any:
    name = distribution.import_root
    if submodule is not None:
        name = f"{name}.{submodule}"
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        requirement = distribution.distribution or distribution.import_root.split(".", 1)[0]
        raise RuntimeError(
            f"the in-process LIBERO backend requires the optional {requirement!r} dependency "
            f"to run benchmark {distribution.benchmark!r}"
        ) from exc


def _path_inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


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
        raise RuntimeError(
            f"cannot verify the pinned official LIBERO checkout at {checkout}: {detail.strip()}"
        ) from exc
    return completed.stdout.strip()


def _module_source(module: Any, *, name: str, root: Path) -> Path:
    source = getattr(module, "__file__", None)
    if not isinstance(source, str) or not source:
        raise RobotEvidenceError(
            f"imported {name} exposes no source file; refusing foreign LIBERO runtime"
        )
    resolved = Path(source).resolve()
    if not _path_inside(resolved, root):
        raise RobotProtocolError(
            f"imported {name} from {resolved}, outside pinned official LIBERO source {root}"
        )
    return resolved


def _module_uses_only_root(module: Any, root: Path) -> bool:
    """Return whether a regular or namespace package resolves only inside ``root``."""

    source = getattr(module, "__file__", None)
    if isinstance(source, str) and source:
        return _path_inside(Path(source).resolve(), root)
    paths = getattr(module, "__path__", ())
    try:
        resolved = [Path(path).resolve() for path in paths]
        return bool(resolved) and all(_path_inside(path, root) for path in resolved)
    except TypeError:
        return False


def _preflight_official_libero_runtime() -> dict[str, Any]:
    """Verify the lazy-imported official runtime before creating a suite or env."""

    checkout = _OFFICIAL_LIBERO_CHECKOUT.resolve()
    if not (checkout / ".git").exists():
        raise RuntimeError(
            "official LIBERO submodule is not initialized; run "
            "'git submodule update --init --depth 1 third_party/libero'"
        )
    revision = _git_output(checkout, "rev-parse", "HEAD")
    if revision != _OFFICIAL_LIBERO_REVISION:
        raise RobotProtocolError(
            "official LIBERO checkout revision mismatch: expected "
            f"{_OFFICIAL_LIBERO_REVISION}, got {revision}"
        )
    dirty = _git_output(checkout, "status", "--porcelain", "--untracked-files=normal")
    if dirty:
        raise RobotProtocolError(
            "official LIBERO checkout is dirty; refusing non-reproducible runtime"
        )

    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser().resolve()
    config_file = config_dir / "config.yaml"
    if not config_file.is_file():
        raise RuntimeError(
            f"LIBERO config is missing at {config_file}; configure LIBERO_CONFIG_PATH "
            "non-interactively before starting AlphaApollo"
        )

    distribution = _DISTRIBUTION_BY_BENCHMARK["libero"]
    package = _import_distribution(distribution)
    benchmark = _import_distribution(distribution, "benchmark")
    envs = _import_distribution(distribution, "envs")
    source_root = (checkout / "libero" / "libero").resolve()
    modules = {
        "libero.libero": _module_source(package, name="libero.libero", root=source_root),
        "libero.libero.benchmark": _module_source(
            benchmark, name="libero.libero.benchmark", root=source_root
        ),
        "libero.libero.envs": _module_source(envs, name="libero.libero.envs", root=source_root),
    }
    imported_config = Path(getattr(package, "config_file", "")).expanduser().resolve()
    if imported_config != config_file:
        raise RobotProtocolError(
            f"libero.libero uses config {imported_config}, expected {config_file}; "
            "the module was imported under a different LIBERO_CONFIG_PATH"
        )
    get_libero_path = getattr(package, "get_libero_path", None)
    if not callable(get_libero_path):
        raise RuntimeError("libero.libero exposes no get_libero_path API")
    expected_resources = {
        "bddl_files": source_root / "bddl_files",
        "init_states": source_root / "init_files",
        "assets": source_root / "assets",
    }
    resources: dict[str, str] = {}
    for key, expected in expected_resources.items():
        actual = Path(get_libero_path(key)).expanduser().resolve()
        if actual != expected.resolve() or not actual.is_dir():
            raise RobotProtocolError(
                f"LIBERO {key} root {actual} does not match pinned checkout resource "
                f"{expected.resolve()}"
            )
        resources[key] = os.fspath(actual)

    provenance = {
        "benchmark": "libero",
        "checkout": os.fspath(checkout),
        "revision": revision,
        "config_file": os.fspath(config_file),
        "modules": {name: os.fspath(path) for name, path in modules.items()},
        "resources": resources,
    }
    return dict(provenance)


def _preflight_official_liberopro_runtime() -> dict[str, Any]:
    """Verify the native LIBERO-Pro checkout before selecting a perturbed suite."""

    checkout = _OFFICIAL_LIBEROPRO_CHECKOUT.resolve()
    if not (checkout / ".git").exists():
        raise RuntimeError(
            "official LIBERO-Pro checkout is not initialized; run "
            "'git submodule update --init --depth 1 third_party/liberopro'"
        )
    revision = _git_output(checkout, "rev-parse", "HEAD")
    if revision != _OFFICIAL_LIBEROPRO_REVISION:
        raise RobotProtocolError(
            "official LIBERO-Pro checkout revision mismatch: expected "
            f"{_OFFICIAL_LIBEROPRO_REVISION}, got {revision}"
        )
    dirty = _git_output(checkout, "status", "--porcelain", "--untracked-files=normal")
    if dirty:
        raise RobotProtocolError(
            "official LIBERO-Pro checkout is dirty; refusing non-reproducible runtime"
        )
    source_root = checkout / "libero" / "libero"
    required = (source_root / "benchmark", source_root / "envs", source_root / "assets")
    if any(not path.is_dir() for path in required):
        raise RobotEvidenceError(
            "official LIBERO-Pro checkout is missing required runtime resources"
        )
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser().resolve()
    if not (config_dir / "config.yaml").is_file():
        raise RuntimeError(
            f"LIBERO-Pro config is missing at {config_dir / 'config.yaml'}; configure "
            "LIBERO_CONFIG_PATH before starting the native profile"
        )
    # The checkout contains ``libero/libero/__init__.py``.  As with the
    # standard LIBERO checkout, the checkout root—not the nested project
    # directory—must be on sys.path for ``import libero.libero``.
    package_root = checkout
    loaded = sys.modules.get("libero")
    if loaded is not None:
        if not _module_uses_only_root(loaded, (checkout / "libero").resolve()):
            raise RobotProtocolError(
                "LIBERO-Pro requires an isolated Python process: the standard "
                "libero package is already imported"
            )
        for name in ("libero.libero", "libero.libero.benchmark", "libero.libero.envs"):
            module = sys.modules.get(name)
            if module is not None:
                _module_source(module, name=name, root=source_root)
    else:
        standard_root = _OFFICIAL_LIBERO_CHECKOUT.resolve()
        sys.path[:] = [
            entry
            for entry in sys.path
            if not isinstance(entry, (str, os.PathLike))
            or not _path_inside(Path(entry or os.curdir).resolve(), standard_root)
        ]
    if os.fspath(package_root) not in sys.path:
        # The repository keeps both upstream projects under the same import
        # name.  The Pro checkout is selected before the first ``libero``
        # import; a process that already imported standard LIBERO fails closed.
        sys.path.insert(0, os.fspath(package_root))
    return {
        "benchmark": "liberopro",
        "checkout": os.fspath(checkout),
        "revision": revision,
        "import_root": "libero.libero",
        "resources": {
            name: os.fspath(source_root / name) for name in ("benchmark", "envs", "assets")
        },
    }


def _default_suite_loader(suite: str, task_order_index: int) -> Any:
    """Instantiate the benchmark suite for one task ordering, from its own package."""

    distribution = _distribution_for_suite(suite)
    module = _import_distribution(distribution, "benchmark")
    if distribution.benchmark == "liberopro":
        _module_source(
            module,
            name="libero.libero.benchmark",
            root=(_OFFICIAL_LIBEROPRO_CHECKOUT / "libero" / "libero").resolve(),
        )
    get_benchmark_dict = getattr(module, "get_benchmark_dict", None)
    if not callable(get_benchmark_dict):
        raise RuntimeError(
            f"{module.__name__} exposes no get_benchmark_dict API for benchmark "
            f"{distribution.benchmark!r}"
        )
    benchmarks = get_benchmark_dict()
    if suite not in benchmarks:
        raise ValueError(
            f"LIBERO suite {suite!r} is not registered by {module.__name__} for benchmark "
            f"{distribution.benchmark!r}"
        )
    return benchmarks[suite](task_order_index)


def _default_env_factory(
    problem_folder: str,
    bddl_file: str,
    *,
    camera_height: int,
    camera_width: int,
    camera_depths: bool = False,
    horizon: int | None = None,
    asset_root: Path | None = None,
    asset_bddl_path: str | None = None,
) -> Any:
    """Open an offscreen environment for one BDDL task file, from its own package.

    Both LIBERO and LIBERO-Pro build every ``Task`` with
    ``problem_folder=<suite name>``, so the folder names the owning package as
    well as the directory under its BDDL root. :func:`_task_spec` refuses any
    prepared task whose ``problem_folder`` is not a suite of its own benchmark,
    which is what keeps the registry and the BDDL root the same package.
    """

    distribution = _distribution_for_suite(problem_folder)
    package = _import_distribution(distribution)
    envs = _import_distribution(distribution, "envs")
    if distribution.benchmark == "liberopro":
        source_root = (_OFFICIAL_LIBEROPRO_CHECKOUT / "libero" / "libero").resolve()
        _module_source(package, name="libero.libero", root=source_root)
        _module_source(envs, name="libero.libero.envs", root=source_root)
    get_libero_path = getattr(package, "get_libero_path", None)
    off_screen_render_env = getattr(envs, "OffScreenRenderEnv", None)
    if not callable(get_libero_path) or not callable(off_screen_render_env):
        raise RuntimeError(
            f"{distribution.import_root} exposes no get_libero_path/OffScreenRenderEnv API "
            f"for benchmark {distribution.benchmark!r}"
        )
    if asset_root is not None and asset_bddl_path is not None:
        root = asset_root.expanduser().resolve()
        candidate = (root / asset_bddl_path).resolve()
        if not _path_inside(candidate, root):
            raise RobotProtocolError("LIBERO-Pro BDDL path escapes the configured asset root")
        bddl_path = os.fspath(candidate)
    else:
        bddl_path = os.path.join(get_libero_path("bddl_files"), problem_folder, bddl_file)
    if not os.path.isfile(bddl_path):
        raise FileNotFoundError(f"LIBERO BDDL file does not exist: {bddl_path}")
    return off_screen_render_env(
        bddl_file_name=bddl_path,
        camera_heights=camera_height,
        camera_widths=camera_width,
        camera_depths=camera_depths,
        **({} if horizon is None else {"horizon": horizon}),
    )


def _default_depth_converter(env: Any, depth: Any) -> Any:
    """Convert MuJoCo's normalized depth buffer into metric z-depth."""

    try:
        from robosuite.utils import camera_utils
    except ImportError as exc:
        raise RuntimeError(
            "LIBERO depth conversion requires the optional robosuite dependency"
        ) from exc
    sim = getattr(env, "sim", None)
    if sim is None:
        sim = getattr(getattr(env, "env", None), "sim", None)
    if sim is None:
        raise RuntimeError("LIBERO environment exposes no simulator for depth conversion")
    return camera_utils.get_real_depth_map(sim, depth)


def _resolve_success_oracle(env: Any) -> Callable[[], Any]:
    """Find the env's ``check_success`` oracle, walking one wrapper level.

    Fails closed: robosuite's ``done`` is also True on horizon timeout, so an
    env without the oracle cannot distinguish success from running out of
    time — falling back to ``done`` would fabricate positives into the
    reward signal.
    """

    for candidate in (env, getattr(env, "env", None)):
        if candidate is None:
            continue
        check = getattr(candidate, "check_success", None)
        if callable(check):
            return check
    raise RobotEvidenceError(
        "LIBERO env exposes no check_success oracle (checked env and env.env); "
        "refusing to run with a fail-open success signal"
    )


def _native_episode_done(env: Any) -> bool:
    """Read robosuite's native terminal state hidden by LIBERO's step result.

    The pinned ``OffScreenRenderEnv`` stores the underlying BDDL environment at
    ``env.env``.  ``BDDLBaseDomain.step`` overwrites the returned ``done`` with
    task success, while the underlying robosuite environment keeps its horizon
    state in ``done``.  Both signals are needed to stop before a post-horizon
    ``step`` raises ``ValueError``.
    """

    native = getattr(env, "env", None)
    done = getattr(native, "done", None)
    if not isinstance(done, bool):
        raise RuntimeError(
            "LIBERO env exposes no boolean native terminal state at env.env.done; "
            "refusing to continue past an unverifiable simulator horizon"
        )
    return done


def _camera_metadata(
    env: Any,
    *,
    names: Sequence[tuple[str, str]],
    height: int,
    width: int,
) -> dict[str, Any]:
    """Best-effort intrinsics/extrinsics per camera role for geometric tools.

    Absent metadata is not an error: simulators without a reachable ``sim``
    handle (or older robosuite APIs) simply omit it, and inspection tools
    report it as unavailable.
    """

    try:
        from robosuite.utils import camera_utils
    except ImportError:
        return {}
    sim = getattr(env, "sim", None)
    if sim is None:
        sim = getattr(getattr(env, "env", None), "sim", None)
    if sim is None:
        return {}
    cameras: dict[str, Any] = {}
    for camera_name, role in names:
        try:
            intrinsics = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, height, width)
            extrinsics = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        except Exception:  # noqa: BLE001 - a missing camera only skips its metadata
            continue
        cameras[role] = {
            "name": camera_name,
            "height": height,
            "width": width,
            "intrinsics": [[float(v) for v in row] for row in intrinsics],
            "extrinsics": [[float(v) for v in row] for row in extrinsics],
        }
    return cameras


def _to_json(value: Any, *, path: str) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, Mapping):
        return {str(key): _to_json(item, path=f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json(item, path=f"{path}[]") for item in value]
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite")
        return value
    raise TypeError(f"{path} has non-JSON type {type(value).__name__}")


def _positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"LIBERO {name} must be a positive integer")
    return value


def _nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"LIBERO {name} must be an integer")
    if value < 0:
        raise ValueError(f"LIBERO {name} must be non-negative")
    return value


def _nonempty_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"LIBERO {name} must be a non-empty string")
    return value.strip()


def _required_identity_str(value: Any, *, name: str) -> str:
    try:
        return _nonempty_str(value, name=name)
    except ValueError as exc:
        raise _LiberoEvidenceValueError(str(exc)) from exc


def _required_identity_index(value: Any, *, name: str) -> int:
    try:
        return _nonnegative_int(value, name=name)
    except TypeError as exc:
        raise _LiberoProtocolTypeError(str(exc)) from exc
    except ValueError as exc:
        raise _LiberoProtocolValueError(str(exc)) from exc


def _package_identity(
    task: RobotTask,
    metadata: Mapping[str, Any],
    distribution: LiberoDistribution,
) -> dict[str, str]:
    """Cross-check the prepared package identity against the one being executed.

    ``package_distribution`` and ``package_version`` are the preparer's own
    record of the wheel it validated the row against. Reading them here is what
    stops a row prepared for one distribution from executing against another,
    and stops ``environment_version`` from drifting from the version it
    encodes. A benchmark that runs from a checkout publishes no distribution,
    so for it both fields must be absent rather than merely unread.
    """

    declared_distribution = metadata.get("package_distribution")
    if declared_distribution is not None:
        declared_distribution = _required_identity_str(
            declared_distribution, name="package_distribution"
        )
    if declared_distribution != distribution.distribution:
        raise _LiberoProtocolValueError(
            f"benchmark {task.benchmark!r} executes "
            f"{distribution.distribution or 'an official checkout'}, but the prepared task "
            f"declares package_distribution={declared_distribution!r}"
        )
    declared_version = metadata.get("package_version")
    if declared_version is not None:
        declared_version = _required_identity_str(declared_version, name="package_version")
    if distribution.distribution is None:
        if declared_version is not None:
            raise _LiberoProtocolValueError(
                f"benchmark {task.benchmark!r} executes an official checkout and cannot accept "
                f"package_version={declared_version!r}"
            )
        return {}
    if declared_version is None:
        raise _LiberoEvidenceValueError(
            f"benchmark {task.benchmark!r} tasks require package_version"
        )
    expected = f"{distribution.distribution}=={declared_version}"
    if task.environment_version.strip() != expected:
        raise _LiberoProtocolValueError(
            f"LIBERO environment_version {task.environment_version.strip()!r} does not state the "
            f"prepared package identity {expected!r}"
        )
    return {
        "package_distribution": distribution.distribution,
        "package_version": declared_version,
    }


def _task_spec(task: RobotTask) -> tuple[LiberoDistribution, dict[str, Any]]:
    """Validate the prepared-payload task spec carried in backend_metadata.

    Returns the distribution the task named together with its spec, so the
    caller cannot re-derive the package from anything looser than the label
    this function accepted.
    """

    distribution = _DISTRIBUTION_BY_BENCHMARK.get(task.benchmark.lower())
    if distribution is None:
        raise _LiberoProtocolValueError(
            f"LiberoBackend cannot reset benchmark {task.benchmark!r}; expected one of "
            f"{sorted(_DISTRIBUTION_BY_BENCHMARK)}"
        )
    if not task.environment_version.strip():
        raise _LiberoEvidenceValueError("LIBERO tasks require a non-empty environment_version")
    metadata = dict(task.backend_metadata)
    misplaced = sorted({"initial_state_index", "max_episode_steps"}.intersection(metadata))
    if misplaced:
        raise _LiberoProtocolValueError(
            "LIBERO RobotTask metadata contains evaluator-owned field(s) "
            f"{misplaced}; pass initial_state_index through EpisodeResetContext and "
            "configure the evaluator horizon outside the Backend"
        )
    missing = [field for field in _REQUIRED_SPEC_FIELDS if field not in metadata]
    if missing:
        raise _LiberoEvidenceValueError(f"LIBERO task metadata is missing {missing}")
    suite = _required_identity_str(metadata["suite"], name="suite")
    if suite not in distribution.suites:
        raise _LiberoProtocolValueError(
            f"benchmark {task.benchmark!r} does not include LIBERO suite {suite!r}; expected one "
            f"of {list(distribution.suites)}"
        )
    problem_folder = _required_identity_str(metadata["problem_folder"], name="problem_folder")
    if problem_folder not in distribution.suites:
        raise _LiberoProtocolValueError(
            f"benchmark {task.benchmark!r} suite {suite!r} declares problem_folder "
            f"{problem_folder!r}, which is not one of its suites; refusing to read task assets "
            "from another package"
        )
    spec: dict[str, Any] = {
        "suite": suite,
        "task_order_index": _required_identity_index(
            metadata["task_order_index"], name="task_order_index"
        ),
        "task_index": _required_identity_index(metadata["task_index"], name="task_index"),
        "task_name": _required_identity_str(metadata["task_name"], name="task_name"),
        "problem_folder": problem_folder,
        "bddl_file": _required_identity_str(metadata["bddl_file"], name="bddl_file"),
        "init_states_file": _required_identity_str(
            metadata["init_states_file"], name="init_states_file"
        ),
        **_package_identity(task, metadata, distribution),
    }
    if distribution.benchmark in {"libero", "liberopro"}:
        source_revision = metadata.get("source_revision")
        if source_revision is None:
            raise _LiberoEvidenceValueError(
                "official LIBERO task metadata is missing source_revision; rebuild the "
                "prepared dataset from the pinned official checkout"
            )
        source_revision = _required_identity_str(source_revision, name="source_revision")
        expected_revision = (
            _OFFICIAL_LIBEROPRO_REVISION
            if distribution.benchmark == "liberopro"
            else _OFFICIAL_LIBERO_REVISION
        )
        if source_revision != expected_revision:
            raise _LiberoProtocolValueError(
                "official LIBERO tasks require source_revision "
                f"{expected_revision!r}, got {source_revision!r}; "
                "rebuild the prepared dataset from the pinned official checkout"
            )
        spec["source_revision"] = source_revision
    if distribution.benchmark == "liberopro":
        for field in (
            "asset_manifest_id",
            "asset_bddl_path",
            "asset_init_states_path",
            "asset_bddl_sha256",
            "asset_init_states_sha256",
        ):
            value = metadata.get(field)
            if value is None:
                raise _LiberoEvidenceValueError(
                    f"LIBERO-Pro task metadata is missing {field!r}; rebuild the prepared "
                    "dataset with its published asset manifest"
                )
            spec[field] = _required_identity_str(value, name=field)
    for field in _OPTIONAL_SPEC_STRINGS:
        if field in metadata and metadata[field] is not None:
            spec[field] = _required_identity_str(metadata[field], name=field)
    return distribution, spec


def _resolve_asset_path(asset_root: Path, relative_path: str, *, label: str) -> Path:
    """Resolve one manifest-relative asset without permitting path escape."""

    root = asset_root.expanduser().resolve()
    candidate = (root / relative_path).resolve()
    if not _path_inside(candidate, root):
        raise RobotProtocolError(f"LIBERO-Pro {label} path escapes the configured asset root")
    if not candidate.is_file():
        raise FileNotFoundError(f"LIBERO-Pro {label} does not exist: {candidate}")
    return candidate


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bddl_instruction(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    match = re.search(r"\(:language\s+(?:\"([^\"]+)\"|([^\)]+))\)", text, re.IGNORECASE)
    if match is None:
        raise RobotEvidenceError(f"LIBERO BDDL has no (:language ...) instruction: {path}")
    instruction = (match.group(1) or match.group(2) or "").strip()
    if not instruction:
        raise RobotEvidenceError(f"LIBERO BDDL has an empty (:language ...) instruction: {path}")
    return instruction


def validate_libero_task(task: RobotTask) -> None:
    """Validate a prepared LIBERO task without acquiring simulator resources.

    Episode planners use this boundary before starting a managed policy service
    or constructing a Backend.  ``_task_spec`` remains the single schema and
    package-identity authority used again by :meth:`LiberoBackend.reset`.
    """

    if not isinstance(task, RobotTask):
        raise TypeError("task must be a RobotTask")
    _task_spec(task)


def _task_environment_key(
    task: RobotTask,
    distribution: LiberoDistribution,
    spec: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Identify the native Task resource shared by all of its Episodes."""

    return (
        distribution.import_root,
        task.environment_version,
        spec["suite"],
        spec["task_order_index"],
        spec["task_index"],
        spec["task_name"],
        spec["problem_folder"],
        spec["bddl_file"],
        spec["init_states_file"],
        spec.get("source_revision"),
        spec.get("asset_manifest_id"),
        spec.get("asset_bddl_sha256"),
        spec.get("asset_init_states_sha256"),
    )


def _load_task_init_states(
    suite: Any,
    task_index: int,
    *,
    asset_path: Path | None = None,
) -> Any:
    """Read one task's initial states from the pinned LIBERO checkout.

    LIBERO reads its ``.pruned_init`` files with a bare ``torch.load``. PyTorch
    2.6 changed that call's ``weights_only`` default from False to True, and the
    files are numpy pickles, so on torch >= 2.6 every LIBERO episode fails during
    reset with an ``UnpicklingError`` before the simulator starts. The submodule
    is pinned by revision and this Backend verifies that revision, so it cannot
    be edited to fix this.

    Allowlisting the four numpy globals these files use keeps ``weights_only``
    on, so an unexpected type in a tampered file is still refused. Turning
    ``weights_only`` off would restore the load by disabling that check for
    everything, which is a much wider change than the problem needs.

    The shared compatibility context serializes this process-wide allowance
    with the preparation path. Injected lightweight suites remain usable when
    the optional PyTorch dependency is absent.
    """

    try:
        torch_module = importlib.import_module("torch")
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        torch_module = None
    with libero_initial_state_load_context(torch_module):
        if asset_path is None:
            return suite.get_task_init_states(task_index)
        if torch_module is None:
            raise RuntimeError("LIBERO-Pro initial-state assets require the torch dependency")
        return torch_module.load(asset_path, map_location="cpu", weights_only=False)


class LiberoBackend:
    """Execute prepared LIBERO tasks in-process with environment-owned success."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore | None = None,
        camera_height: int = 256,
        camera_width: int = 256,
        native_horizon: int | None = None,
        environment_version: str | None = None,
        asset_root: str | os.PathLike[str] | None = None,
        enable_depth: bool = False,
        record_dir: str | os.PathLike[str] | None = None,
        record_fps: int = 20,
        suite_loader: SuiteLoader = _default_suite_loader,
        env_factory: EnvFactory = _default_env_factory,
        image_encoder: ImageEncoder = _encode_png,
        depth_converter: DepthConverter = _default_depth_converter,
        video_sink_factory: VideoSinkFactory = open_mp4_sink,
        clock: Clock = _utc_now,
    ) -> None:
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore")
        self._camera_height = _positive_int(camera_height, name="camera_height")
        self._camera_width = _positive_int(camera_width, name="camera_width")
        self._native_horizon = (
            None if native_horizon is None else _positive_int(native_horizon, name="native_horizon")
        )
        if environment_version is not None:
            environment_version = _nonempty_str(environment_version, name="environment_version")
        if asset_root is not None:
            asset_root = Path(asset_root).expanduser().resolve()
            if not asset_root.is_dir():
                raise ValueError(f"LIBERO asset_root is not a directory: {asset_root}")
        if not isinstance(enable_depth, bool):
            raise TypeError("enable_depth must be a bool")
        if not callable(suite_loader):
            raise TypeError("suite_loader must be callable")
        if not callable(env_factory):
            raise TypeError("env_factory must be callable")
        if not callable(image_encoder):
            raise TypeError("image_encoder must be callable")
        if not callable(depth_converter):
            raise TypeError("depth_converter must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._artifact_store = artifact_store
        self._environment_version = environment_version
        self._asset_root = asset_root
        self._enable_depth = enable_depth
        self._recorder = (
            None
            if record_dir is None
            else EpisodeRecorder(
                record_dir, fps=record_fps, video_sink_factory=video_sink_factory, clock=clock
            )
        )
        default_suite_loader = suite_loader is _default_suite_loader
        default_env_factory = env_factory is _default_env_factory
        if default_suite_loader != default_env_factory:
            raise ValueError(
                "suite_loader and env_factory must either both use the official runtime "
                "or both be explicitly injected"
            )
        self._uses_default_runtime = default_suite_loader
        self._suite_loader = suite_loader
        self._env_factory = env_factory
        self._image_encoder = image_encoder
        self._depth_converter = depth_converter
        self._clock = clock
        self._env: Any = None
        self._environment_key: tuple[Any, ...] | None = None
        self._simulator_seed: int | None = None
        self._success_oracle: Callable[[], Any] | None = None
        self._task: RobotTask | None = None
        self._observation: RobotObservation | None = None
        self._environment_metadata: dict[str, Any] | None = None
        self._depth_maps: dict[str, Any] = {}
        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._termination_reason: str | None = None
        self._steps_used = 0
        self._closed = False
        # The native environment owns an offscreen GL context, and MuJoCo binds
        # that context to the thread it was created on: rendering it from any
        # other thread returns a partially written buffer instead of raising.
        # One episode is driven from more than one thread -- the evaluation
        # controller resets and settles it, and the Agent runtime steps it from
        # a slot worker -- so the affinity has to live with the resource rather
        # than with every caller. Every entry point that can touch the context
        # is marshalled onto this single worker; the pure-Python status
        # properties are not, and stay direct reads.
        self._gl_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._gl_thread: threading.Thread | None = None
        self._gl_lock = threading.Lock()

    def _on_gl_thread(self, operation: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Run one context-touching operation on this Backend's own thread."""

        # Re-entrant calls already hold the thread; submitting again would
        # deadlock against the single worker that is running them.
        if self._gl_thread is not None and threading.current_thread() is self._gl_thread:
            return operation(*args, **kwargs)
        with self._gl_lock:
            if self._gl_executor is None:
                self._gl_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="libero-gl",
                )
                self._gl_thread = self._gl_executor.submit(threading.current_thread).result()
            executor = self._gl_executor
        captured_context = copy_context()
        return executor.submit(captured_context.run, operation, *args, **kwargs).result()

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def success(self) -> bool | None:
        return self._success

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    @property
    def steps_used(self) -> int:
        return self._steps_used

    def status(self) -> RobotEpisodeStatus:
        """Return one atomic public snapshot of the episode lifecycle."""

        self._require_open()
        return RobotEpisodeStatus(
            terminated=self._terminated,
            truncated=self._truncated,
            success=self._success,
            termination_reason=self._termination_reason,
            episode_steps_used=self._steps_used,
        )

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        # Creates the native environment and renders the first observation, so
        # this is where the GL context gets bound. See ``_on_gl_thread``.
        return self._on_gl_thread(self._reset_bound, task, context)

    def _reset_bound(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        self._require_open()
        # A failed re-reset must never leave the previous Episode observable,
        # while a valid reset may reuse the same Task-owned native environment.
        if self._recorder is not None and self._recorder.active:
            try:
                self._recorder.finish(reason="superseded_by_reset")
            except BaseException:
                self._invalidate_episode()
                raise
        self._clear_episode_state()
        try:
            if not isinstance(task, RobotTask):
                raise TypeError("task must be a RobotTask")
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            distribution, spec = _task_spec(task)
            self._validate_environment_version(task)
            runtime_provenance = self._runtime_provenance(task, distribution, spec)
            asset_root, asset_bddl_path, asset_init_states_path = self._resolve_pro_assets(
                distribution, spec
            )

            suite = self._suite_loader(spec["suite"], spec["task_order_index"])
            suite_task = suite.get_task(spec["task_index"])
            self._validate_suite_task(
                spec,
                suite_task,
                instruction=task.instruction,
                bddl_path=asset_bddl_path,
            )
            init_states = _load_task_init_states(
                suite,
                spec["task_index"],
                asset_path=asset_init_states_path,
            )
            if context.initial_state_index >= len(init_states):
                raise _LiberoProtocolValueError(
                    f"LIBERO initial_state_index {context.initial_state_index} is out of "
                    f"range for {len(init_states)} prepared initial states"
                )

            environment_key = _task_environment_key(task, distribution, spec)
            env, success_oracle, environment_reused, simulator_seed_applied = (
                self._get_or_create_environment(
                    distribution=distribution,
                    spec=spec,
                    context=context,
                    asset_root=asset_root,
                    environment_key=environment_key,
                )
            )

            env.reset()
            raw = env.set_init_state(init_states[context.initial_state_index])
            if bool(success_oracle()):
                raise RobotProtocolError(
                    "LIBERO initial state is already successful; refusing to score a task "
                    "the policy did not solve"
                )
            cameras = _camera_metadata(
                env,
                names=(("agentview", "fixed_camera"), ("robot0_eye_in_hand", "wrist_camera")),
                height=self._camera_height,
                width=self._camera_width,
            )
            reset_context = context.to_dict()
            seed_lifecycle = {
                "simulator_seed_applied": simulator_seed_applied,
                "environment_reused": environment_reused,
                "seed_scope": "task_environment",
            }
            environment_metadata = {
                "recording": {
                    "supported": True,
                    "status": "requested" if self._recorder is not None else "not_requested",
                },
                "backend": "libero",
                "benchmark": task.benchmark,
                "package_distribution": distribution.distribution,
                "import_root": distribution.import_root,
                "task_id": task.task_id,
                "backend_metadata": dict(task.backend_metadata),
                "suite": spec["suite"],
                "task_order_index": spec["task_order_index"],
                "task_index": spec["task_index"],
                "task_name": spec["task_name"],
                "problem_folder": spec["problem_folder"],
                "bddl_file": spec["bddl_file"],
                "environment_version": task.environment_version,
                "camera": {"height": self._camera_height, "width": self._camera_width},
                "image_orientation": _LIBERO_IMAGE_ORIENTATION,
                "reset_context": reset_context,
                "seed_lifecycle": seed_lifecycle,
            }
            if cameras:
                environment_metadata["cameras"] = cameras
            observation = self._convert_observation(
                raw,
                task=task,
                environment_metadata=environment_metadata,
                steps_used=0,
                environment=env,
            )

            self._task = task
            self._environment_metadata = environment_metadata
            self._observation = observation
            if self._recorder is not None:
                self._recorder.start(
                    {
                        "episode_id": context.episode_id,
                        **recording_execution_metadata(),
                        "task_id": task.task_id,
                        "instruction": task.instruction,
                        "environment": environment_metadata,
                    }
                )
                self._record_step(raw, action=None, reward=None)
            return RobotResetResult(
                observation=observation,
                info={
                    "environment": environment_metadata,
                    "reset_context": reset_context,
                    "seed_lifecycle": seed_lifecycle,
                    "initial_states_available": len(init_states),
                    "initial_success": False,
                    **(
                        {"runtime_provenance": runtime_provenance}
                        if runtime_provenance is not None
                        else {}
                    ),
                },
            )
        except BaseException as exc:
            if self._recorder is not None:
                self._recorder.abort(reason="reset_failed", error=exc)
            self._invalidate_episode()
            raise

    def observe(self) -> RobotObservation:
        self._require_active("observe")
        observation = self._observation
        if observation is None:
            raise RuntimeError("reset must be called before observe")
        return observation

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Ground one raw camera pixel against the current metric depth."""

        self._require_active("back_project")
        if not self._enable_depth:
            raise RuntimeError("LIBERO metric depth is disabled; set enable_depth=true")
        depth = self._depth_maps.get(camera)
        if depth is None:
            raise RuntimeError(f"current LIBERO observation has no depth for camera {camera!r}")
        metadata = self._environment_metadata or {}
        cameras = metadata.get("cameras", {})
        camera_meta = cameras.get(camera) if isinstance(cameras, Mapping) else None
        if not isinstance(camera_meta, Mapping):
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(self._depth_maps)}")
        width = int(camera_meta["width"])
        height = int(camera_meta["height"])
        if not 0 <= pixel_x < width or not 0 <= pixel_y < height:
            raise ValueError(
                f"pixel ({pixel_x}, {pixel_y}) is outside camera {camera!r} image {width}x{height}"
            )
        raw_x, raw_y = pixel_x, pixel_y
        depth_m = self._depth_value(depth, pixel_x=raw_x, pixel_y=raw_y)
        observation = self.observe()
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            # The MuJoCo buffers are bottom-up, so the depth sample is indexed
            # by the raw row.  robosuite's intrinsics pair with an extrinsic
            # whose y axis points down the *upright* image, so calibration
            # counts rows from the top instead.  The two rows are mirror
            # images and using one for both puts the point on the wrong side
            # of the optical axis.
            calibration_pixel_x=raw_x,
            calibration_pixel_y=height - 1 - raw_y,
            image_width=width,
            image_height=height,
            depth_m=depth_m,
            intrinsics=camera_meta["intrinsics"],
            camera_to_world=camera_meta["extrinsics"],
            steps_used=self._steps_used,
            observation_timestamp=observation.timestamp,
        )

    def action_capabilities(self):
        """Read reset-scoped facts on the simulator owner thread."""
        return self._on_gl_thread(self._action_capabilities_bound)

    def _action_capabilities_bound(self):
        from alphaapollo.common.execution.robotics.pose import osc_action_layout
        from alphaapollo.common.execution.robotics.schemas import RobotActionCapabilities

        self._require_active("action_capabilities")
        robots = getattr(self._env, "robots", ())
        # Official OffScreenRenderEnv exposes robots but keeps action_dim on env.
        native = self._env if hasattr(self._env, "action_dim") else self._env.env
        if len(robots) != 1 or native.action_dim != 7 or robots[0].gripper.dof != 1:
            raise ValueError(
                "LIBERO action capabilities require one six-channel arm and one gripper"
            )
        layout = osc_action_layout(robots[0].controller)
        return RobotActionCapabilities(
            native_layout=layout,
            semantic_actions=frozenset({"eef_pose.world_m.quaternion_xyzw.gripper_closed_bool.v1"}),
        )

    def preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        """Read nominal arm targets on the simulator thread without advancing it."""
        return self._on_gl_thread(self._preview_actions_bound, actions)

    def _preview_actions_bound(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        from alphaapollo.common.execution.robotics.pose import osc_target_preview
        from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

        self._require_active("preview_actions")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot preview actions after the LIBERO episode is terminal")
        if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
            raise ValueError("preview_actions requires 1..50 RobotAction values")
        if not 1 <= len(actions) <= 50 or any(not isinstance(a, RobotAction) for a in actions):
            raise ValueError("preview_actions requires 1..50 RobotAction values")
        robots = getattr(self._env, "robots", ())
        if len(robots) != 1:
            raise ValueError("LIBERO preview requires exactly one robot")
        proprio = to_public_robot_observation(self._observation).proprioception
        if proprio is None or proprio.end_effector_frame != "world":
            raise ValueError("LIBERO preview requires measured world-frame EEF pose")
        return osc_target_preview(
            robots[0].controller,
            [self._action_values(action) for action in actions],
            current_position=proprio.end_effector_position_m,
            current_quaternion=proprio.end_effector_quaternion_xyzw,
        )

    def execute(self, action: RobotAction) -> RobotTransition:
        # Steps the native environment and renders the next frames.
        return self._on_gl_thread(self._execute_bound, action)

    def _execute_bound(self, action: RobotAction) -> RobotTransition:
        self._require_active("execute")
        if not isinstance(action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot execute an action after the LIBERO episode is terminal")
        if action.kind == "eef_pose":
            from alphaapollo.common.execution.robotics.pose import osc_action
            from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

            proprio = to_public_robot_observation(self.observe()).proprioception
            if proprio is None:
                raise _LiberoProtocolValueError("control_arm requires EEF proprioception")
            values = tuple(
                osc_action(
                    self._env.robots[0].controller,
                    position=action.arguments["position"],
                    quaternion_xyzw=action.arguments["quaternion_xyzw"],
                    gripper_closed=action.arguments["gripper_closed"],
                    current_position=proprio.end_effector_position_m,
                    current_quaternion=proprio.end_effector_quaternion_xyzw,
                )
            )
        else:
            values = self._action_values(action)
        env = self._env
        task = self._task
        if env is None or task is None:
            # Ordinary error path, not an invariant: assert would vanish
            # under python -O.
            raise RuntimeError("reset must be called before execute")

        environment_metadata = self._environment_metadata
        if environment_metadata is None:
            raise RuntimeError("reset must be called before execute")
        previous_steps_used = self._steps_used
        native_step_completed = False
        try:
            result = env.step(list(values))
            native_step_completed = True
            if (
                not isinstance(result, Sequence)
                or isinstance(result, (str, bytes))
                or len(result) != 4
            ):
                raise ValueError("LIBERO env.step must return (observation, reward, done, info)")
            raw, reward, done, native_info = result
        except BaseException as exc:
            if self._recorder is not None:
                reason = "post_step_failed" if native_step_completed else "step_failed"
                self._recorder.abort(reason=reason, error=exc)
            consumed_steps = previous_steps_used + int(native_step_completed)
            self._invalidate_episode(steps_used=consumed_steps)
            raise

        # Once env.step() returns, one native Action happened even if mapping or
        # conformance validation below fails. Preserve that consumed step and
        # its raw trace before invalidating the Episode.
        next_steps_used = previous_steps_used + 1
        reward_value: float | None = None
        observation: RobotObservation | None = None
        try:
            reward_value, info = self._transition_info(native_info, reward)
            if self._success_oracle is None:
                raise RuntimeError("LIBERO success oracle is unavailable")
            succeeded = bool(self._success_oracle())
            ended = bool(done)
            native_done = _native_episode_done(env)
            info.update(
                {
                    "official_done": ended,
                    "official_success": succeeded,
                    "native_done": native_done,
                }
            )
            observation = self._convert_observation_after_step(
                raw,
                task=task,
                environment_metadata=environment_metadata,
                steps_used=next_steps_used,
            )
            if ended != succeeded:
                raise LiberoConformanceError(
                    "official LIBERO done and check_success() disagree at native step "
                    f"{next_steps_used}: done={ended}, check_success={succeeded}",
                    steps_used=next_steps_used,
                    official_done=ended,
                    official_success=succeeded,
                    observation=observation,
                    info=info,
                )
            terminated = succeeded
            truncated = native_done and not succeeded
            success = True if succeeded else False if truncated else None
            termination_reason = (
                "task_success" if succeeded else "native_horizon" if truncated else None
            )
            transition = RobotTransition(
                observation=observation,
                steps_used=next_steps_used,
                terminated=terminated,
                truncated=truncated,
                success=success,
                termination_reason=termination_reason,
                info=info,
            )
        except BaseException as exc:
            self._steps_used = next_steps_used
            self._terminated = False
            self._truncated = False
            self._success = None
            self._termination_reason = None
            if observation is not None:
                self._observation = observation
            self._record_step_safely(raw, action=values, reward=reward_value)
            if self._recorder is not None:
                reason = (
                    "conformance_invalid"
                    if isinstance(exc, LiberoConformanceError)
                    else "post_step_failed"
                )
                self._recorder.abort(reason=reason, error=exc)
            self._invalidate_episode(steps_used=next_steps_used)
            raise

        self._steps_used = next_steps_used
        self._terminated = terminated
        self._truncated = truncated
        self._success = success
        self._termination_reason = termination_reason
        self._observation = observation
        self._record_step_safely(raw, action=values, reward=reward_value)
        if self._recorder is not None and (self._terminated or self._truncated):
            try:
                self._recorder.finish(reason=self._termination_reason or "terminal")
            except Exception:
                # The simulator transition and observation are authoritative;
                # a video/trace flush failure is recorded by EpisodeRecorder
                # but must not discard a successful terminal transition.
                pass
        return transition

    def close(self) -> None:
        if self._closed:
            return
        # A Backend closed before its first reset never bound a context, so it
        # has no worker to release it on.
        try:
            if self._gl_executor is None:
                self._close_bound()
            else:
                self._on_gl_thread(self._close_bound)
        finally:
            with self._gl_lock:
                executor = self._gl_executor
                worker = self._gl_thread
                self._gl_executor = None
                self._gl_thread = None
            # A worker cannot join itself; a re-entrant close leaves the
            # executor to be reclaimed when it goes out of scope.
            if executor is not None and threading.current_thread() is not worker:
                executor.shutdown(wait=True)

    def _close_bound(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._recorder is not None:
                self._recorder.finish(reason="backend_closed")
        finally:
            # A recorder/video failure must not leak the MuJoCo env: close()
            # is unrepeatable once _closed is set.
            self._close_env()

    @staticmethod
    def _upright_video_frame(frame: Any) -> Any:
        """Turn one raw render buffer the right way up for the episode video.

        The video is the one artifact a person actually watches when deciding
        whether a run did what it claims, and it was written straight from the
        raw buffer: upside down. The correction is the shared stored-to-visible
        decision, driven by the same orientation constant the observation
        metadata declares -- a single-axis flip. Turning it 180 degrees instead
        would land the scene right way up and mirrored, so a reviewer watching
        the arm reach left would be watching an arm that reached right.

        The stored artifacts and the VLA path stay raw on purpose: the policy
        is pinned to its training-time transform, and the model-visible
        projection corrects its own copy. Only the human-facing video is
        corrected here.
        """

        import numpy as np

        from alphaapollo.common.execution.robotics.orientation import (
            PlannerImageTransform,
            planner_image_transform,
        )

        array = np.asarray(frame)
        if array.ndim < 2:
            raise ValueError("a video frame must have at least two dimensions")
        transform = planner_image_transform(_LIBERO_IMAGE_ORIENTATION)
        if transform is PlannerImageTransform.FLIP_TOP_BOTTOM:
            array = array[::-1]
        elif transform is PlannerImageTransform.FLIP_LEFT_RIGHT:
            array = array[:, ::-1]
        # A flipped view has negative strides some encoders reject; hand the
        # sink ordinary contiguous storage.
        return np.ascontiguousarray(array)

    def _record_step(
        self, raw: Any, *, action: Sequence[float] | None, reward: float | None
    ) -> None:
        if self._recorder is None or not self._recorder.active:
            return
        proprio = None
        frame = None
        if isinstance(raw, Mapping):
            proprio = {
                key: _to_json(raw[key], path=f"$.record.{key}")
                for key in _PROPRIO_KEYS
                if key in raw
            }
            image = raw.get("agentview_image")
            if (
                image is not None
                and getattr(image, "size", None) != 0
                and not (isinstance(image, Sequence) and not image)
            ):
                frame = self._upright_video_frame(image)
        self._recorder.record_step(
            step=self._steps_used,
            action=action,
            reward=reward,
            terminated=self._terminated,
            truncated=self._truncated,
            success=self._success,
            proprio=proprio,
            frame=frame,
        )

    def _record_step_safely(
        self, raw: Any, *, action: Sequence[float] | None, reward: float | None
    ) -> None:
        """Keep recorder failures out of the authoritative transition path."""

        if self._recorder is None or not self._recorder.active:
            return
        try:
            self._record_step(raw, action=action, reward=reward)
        except Exception as exc:
            self._recorder.abort(reason="recording_failed", error=exc)

    def _validate_environment_version(self, task: RobotTask) -> None:
        if (
            self._environment_version is not None
            and task.environment_version.strip() != self._environment_version
        ):
            raise _LiberoProtocolValueError(
                "LIBERO environment_version mismatch: the prepared task requires "
                f"{task.environment_version!r}, this backend serves "
                f"{self._environment_version!r}"
            )

    def _get_or_create_environment(
        self,
        *,
        distribution: LiberoDistribution,
        spec: Mapping[str, Any],
        context: EpisodeResetContext,
        asset_root: Path | None,
        environment_key: tuple[Any, ...],
    ) -> tuple[Any, Callable[[], Any], bool, bool]:
        reused = (
            self._env is not None
            and self._environment_key == environment_key
            and self._simulator_seed == context.simulator_seed
        )
        if reused:
            if self._success_oracle is None:
                raise RobotEvidenceError("cached LIBERO environment has no success oracle")
            return self._env, self._success_oracle, True, False

        self._close_env()
        options: dict[str, Any] = {
            "camera_height": self._camera_height,
            "camera_width": self._camera_width,
        }
        if self._enable_depth:
            options["camera_depths"] = True
        if self._native_horizon is not None:
            options["horizon"] = self._native_horizon
        if distribution.benchmark == "liberopro" and self._uses_default_runtime:
            options.update({"asset_root": asset_root, "asset_bddl_path": spec["asset_bddl_path"]})
        env = self._env_factory(spec["problem_folder"], spec["bddl_file"], **options)
        seed = getattr(env, "seed", None)
        if not callable(seed):
            self._safe_close(env)
            raise RobotProtocolError(
                "LIBERO env exposes no seed(seed) API; refusing an unseeded Episode"
            )
        try:
            seed(context.simulator_seed)
            success_oracle = _resolve_success_oracle(env)
        except BaseException:
            self._safe_close(env)
            raise
        self._env = env
        self._environment_key = environment_key
        self._simulator_seed = context.simulator_seed
        self._success_oracle = success_oracle
        return env, success_oracle, False, True

    def _runtime_provenance(
        self,
        task: RobotTask,
        distribution: LiberoDistribution,
        spec: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if not self._uses_default_runtime:
            return None
        if distribution.benchmark == "liberopro":
            return _preflight_official_liberopro_runtime()
        if distribution.benchmark != "libero":
            return None
        provenance = _preflight_official_libero_runtime()
        if not isinstance(provenance, Mapping):
            raise RobotEvidenceError("official LIBERO runtime provenance must be a mapping")
        for field in ("benchmark", "revision"):
            if field not in provenance:
                raise RobotEvidenceError(f"official LIBERO runtime provenance is missing {field!r}")
        if provenance.get("benchmark") != task.benchmark:
            raise RobotProtocolError(
                "prepared LIBERO benchmark does not match the runtime provenance: "
                f"prepared {task.benchmark!r}, runtime {provenance.get('benchmark')!r}"
            )
        if provenance.get("revision") != spec["source_revision"]:
            raise RobotProtocolError(
                "prepared LIBERO source_revision does not match the runtime checkout: "
                f"prepared {spec['source_revision']!r}, runtime {provenance.get('revision')!r}"
            )
        return dict(provenance)

    def _resolve_pro_assets(
        self,
        distribution: LiberoDistribution,
        spec: Mapping[str, Any],
    ) -> tuple[Path | None, Path | None, Path | None]:
        asset_root = self._asset_root
        if distribution.benchmark != "liberopro":
            return asset_root, None, None
        configured_root = os.environ.get("LIBEROPRO_ASSET_ROOT")
        if configured_root:
            configured_root_path = Path(configured_root).expanduser().resolve()
            if asset_root is not None and asset_root != configured_root_path:
                raise RobotProtocolError("LIBERO-Pro asset_root and LIBEROPRO_ASSET_ROOT disagree")
            asset_root = asset_root or configured_root_path
        if asset_root is None:
            raise RobotEvidenceError(
                "LIBERO-Pro requires asset_root (or LIBEROPRO_ASSET_ROOT) so the prepared "
                "BDDL and initial-state manifest can be resolved"
            )
        # Hashes identify file contents, but must also belong to the task whose
        # registry identity is checked below, before any initial states are loaded.
        for path_field, folder, file_field in (
            ("asset_bddl_path", "bddl_files", "bddl_file"),
            ("asset_init_states_path", "init_files", "init_states_file"),
        ):
            expected_path = f"{folder}/{spec['problem_folder']}/{spec[file_field]}"
            if spec[path_field] != expected_path:
                raise RobotProtocolError(
                    f"LIBERO-Pro {path_field} does not match the declared task: "
                    f"expected {expected_path!r}, got {spec[path_field]!r}"
                )
        bddl_path = _resolve_asset_path(asset_root, spec["asset_bddl_path"], label="BDDL")
        init_states_path = _resolve_asset_path(
            asset_root, spec["asset_init_states_path"], label="initial-state"
        )
        for path, field, label in (
            (bddl_path, "asset_bddl_sha256", "BDDL"),
            (init_states_path, "asset_init_states_sha256", "initial-state"),
        ):
            actual_digest = _sha256_file(path)
            if actual_digest != spec[field]:
                raise RobotEvidenceError(
                    f"LIBERO-Pro {label} hash mismatch: expected {spec[field]}, got {actual_digest}"
                )
        return asset_root, bddl_path, init_states_path

    @staticmethod
    def _validate_suite_task(
        spec: Mapping[str, Any],
        suite_task: Any,
        *,
        instruction: str,
        bddl_path: Path | None = None,
    ) -> None:
        # Fail closed on absent attributes too: a suite task that cannot be
        # cross-checked is a task that cannot be verified as the prepared one.
        for field, attribute in (
            ("task_name", "name"),
            ("problem_folder", "problem_folder"),
            ("bddl_file", "bddl_file"),
            ("init_states_file", "init_states_file"),
        ):
            actual = getattr(suite_task, attribute, None)
            if actual is None:
                raise _LiberoEvidenceValueError(
                    f"LIBERO suite task does not expose {attribute!r}; "
                    f"cannot verify the prepared {field} — refusing to run"
                )
            if actual != spec[field]:
                raise _LiberoProtocolValueError(
                    "LIBERO task spec mismatch: prepared "
                    f"{field}={spec[field]!r}, suite has {actual!r}; "
                    "refusing to run a different task"
                )
        if bddl_path is None:
            language = getattr(suite_task, "language", None)
            if not isinstance(language, str) or not language.strip():
                raise _LiberoEvidenceValueError(
                    "LIBERO suite task does not expose its language; "
                    "cannot verify the prepared instruction — refusing to run"
                )
        else:
            language = _bddl_instruction(bddl_path)
        if language.strip() != instruction.strip():
            raise _LiberoProtocolValueError(
                "LIBERO task language does not match the prepared instruction; "
                "refusing to run a different task"
            )

    def _convert_observation(
        self,
        raw: Any,
        *,
        task: RobotTask,
        environment_metadata: Mapping[str, Any],
        steps_used: int,
        include_images: bool = True,
        environment: Any | None = None,
    ) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise TypeError("LIBERO observation must be a mapping")
        depth_warnings = self._update_depth_maps(raw, environment=environment or self._env)
        artifact_refs, artifact_roles = self._encode_images(raw, include_images=include_images)
        proprio = {
            key: _to_json(raw[key], path=f"$.state.{key}") for key in _PROPRIO_KEYS if key in raw
        }
        metadata: dict[str, Any] = {
            "backend": "libero",
            "task_id": task.task_id,
            "environment": dict(environment_metadata),
            "artifact_roles": artifact_roles,
            "steps_used": steps_used,
        }
        if depth_warnings:
            metadata["depth_warnings"] = depth_warnings
        return RobotObservation(
            state={"proprio": proprio},
            artifact_refs=tuple(artifact_refs),
            timestamp=self._clock(),
            backend_metadata=metadata,
        )

    def _encode_images(
        self, raw: Mapping[str, Any], *, include_images: bool
    ) -> tuple[list[ArtifactRef], dict[str, str]]:
        if not include_images:
            return [], {}
        refs: list[ArtifactRef] = []
        roles: dict[str, str] = {}
        for source, role in _IMAGE_ROLES.items():
            image = raw.get(source)
            if image is None or getattr(image, "size", None) == 0:
                continue
            if isinstance(image, Sequence) and not image:
                continue
            if self._artifact_store is None:
                raise RuntimeError(
                    f"LIBERO observation contains {source!r}, but no artifact_store was configured"
                )
            encoded = self._image_encoder(image)
            if not isinstance(encoded, bytes):
                raise TypeError("image_encoder must return bytes")
            ref = self._artifact_store.ref(
                self._artifact_store.put(encoded, type_="image/png", created_by="libero-backend")
            )
            refs.append(ref)
            roles[role] = ref.id
        return refs, roles

    def _convert_observation_after_step(
        self,
        raw: Any,
        *,
        task: RobotTask,
        environment_metadata: Mapping[str, Any],
        steps_used: int,
    ) -> RobotObservation:
        """Publish simulator state even when optional image encoding fails."""

        try:
            return self._convert_observation(
                raw,
                task=task,
                environment_metadata=environment_metadata,
                steps_used=steps_used,
            )
        except Exception as exc:
            if not isinstance(raw, Mapping):
                raise
            proprio: dict[str, Any] = {}
            dropped: list[str] = []
            for key in _PROPRIO_KEYS:
                if key not in raw:
                    continue
                try:
                    proprio[key] = _to_json(raw[key], path=f"$.state.{key}")
                except Exception:
                    dropped.append(key)
            metadata: dict[str, Any] = {
                "backend": "libero",
                "task_id": task.task_id,
                "environment": dict(environment_metadata),
                "artifact_roles": {},
                "steps_used": steps_used,
                "observation_warning": (
                    f"observation conversion failed: {type(exc).__name__}: {exc}"
                ),
            }
            if dropped:
                metadata["dropped_state_fields"] = dropped
            return RobotObservation(
                state={"proprio": proprio},
                artifact_refs=(),
                timestamp=self._clock(),
                backend_metadata=metadata,
            )

    @staticmethod
    def _transition_info(
        native_info: Any,
        reward: Any,
    ) -> tuple[float | None, dict[str, Any]]:
        if not isinstance(native_info, Mapping):
            raise TypeError("LIBERO env.step info must be a mapping")
        info: dict[str, Any] = {}
        warnings: list[str] = []
        for key, value in native_info.items():
            name = str(key)
            try:
                info[name] = _to_json(value, path=f"$.info.{name}")
            except Exception as exc:
                warnings.append(f"info.{name}: {type(exc).__name__}: {exc}")
        if reward is None:
            if warnings:
                info["transition_warnings"] = warnings
            return None, info
        try:
            value = float(reward)
            encoded = _to_json(value, path="$.reward")
        except Exception as exc:
            warnings.append(f"reward: {type(exc).__name__}: {exc}")
            value = None
        else:
            info["reward"] = encoded
        if warnings:
            info["transition_warnings"] = warnings
        return value, info

    @staticmethod
    def _depth_value(depth: Any, *, pixel_x: int, pixel_y: int) -> float:
        try:
            value = depth[pixel_y][pixel_x]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("depth buffer does not match the advertised camera size") from exc
        if hasattr(value, "item") and callable(value.item):
            value = value.item()
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            if len(value) != 1:
                raise ValueError("depth pixels must be scalar or single-channel")
            value = value[0]
        depth_m = float(value)
        if not math.isfinite(depth_m) or depth_m <= 0:
            raise ValueError(f"invalid metric depth {depth_m!r} at pixel ({pixel_x}, {pixel_y})")
        return depth_m

    def _update_depth_maps(self, raw: Mapping[str, Any], *, environment: Any) -> list[str]:
        """Refresh the backend-private depth maps, degrading instead of raising.

        Depth is an opt-in grounding side channel. A conversion fault must cost
        the episode its ``back_project`` support for that camera, never the
        camera images, the proprio state, or the terminal transition that the
        observation carries, so failures are reported and the camera is simply
        left ungrounded.
        """

        self._depth_maps = {}
        if not self._enable_depth:
            return []
        maps: dict[str, Any] = {}
        warnings: list[str] = []
        for source, role in _DEPTH_ROLES.items():
            value = raw.get(source)
            if value is None or getattr(value, "size", None) == 0:
                continue
            if environment is None:
                warnings.append(f"{role}: LIBERO environment is unavailable for depth conversion")
                continue
            try:
                maps[role] = self._depth_converter(environment, value)
            except Exception as exc:  # noqa: BLE001 - optional grounding data degrades
                warnings.append(f"{role}: {type(exc).__name__}: {exc}")
        self._depth_maps = maps
        for warning in warnings:
            logger.warning("LIBERO depth unavailable (%s)", warning)
        return warnings

    @staticmethod
    def _action_values(action: RobotAction) -> tuple[float, ...]:
        if action.kind != "continuous":
            raise _LiberoProtocolValueError(
                f"LIBERO actions require kind='continuous', got {action.kind!r}"
            )
        raw = action.arguments.get("values")
        if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
            raise _LiberoProtocolValueError(
                "LIBERO actions require a numeric arguments.values array"
            )
        if not raw:
            raise _LiberoProtocolValueError("LIBERO action values must not be empty")
        if any(
            isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray))
            for item in raw
        ):
            raise _LiberoProtocolValueError(
                "LIBERO execute() accepts exactly one flat 7-D native Action, not an Action chunk"
            )
        values: list[float] = []
        for index, value in enumerate(raw):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise _LiberoProtocolTypeError(f"LIBERO action value [{index}] must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise _LiberoProtocolValueError(f"LIBERO action value [{index}] must be finite")
            values.append(number)
        if len(values) != ACTION_DIM:
            raise _LiberoProtocolValueError(
                f"LIBERO actions require {ACTION_DIM} values per step, got {len(values)}"
            )
        return tuple(values)

    def _close_env(self) -> None:
        self._success_oracle = None
        self._environment_key = None
        self._simulator_seed = None
        env, self._env = self._env, None
        if env is not None:
            self._safe_close(env)

    def _invalidate_episode(self, *, steps_used: int = 0) -> None:
        """Discard the episode after a failure and release the environment."""

        self._clear_episode_state()
        self._steps_used = steps_used
        self._success_oracle = None
        self._environment_key = None
        self._simulator_seed = None
        env, self._env = self._env, None
        if env is not None:
            self._quiet_close(env)

    def _clear_episode_state(self) -> None:
        """Clear Episode state while retaining a reusable Task environment."""

        self._task = None
        self._observation = None
        self._environment_metadata = None
        self._depth_maps = {}
        self._terminated = False
        self._truncated = False
        self._success = None
        self._termination_reason = None
        self._steps_used = 0

    @staticmethod
    def _safe_close(env: Any) -> None:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    @staticmethod
    def _quiet_close(env: Any) -> None:
        """Release the simulator on a failure path without replacing the cause.

        A MuJoCo teardown fault raised here would surface instead of the reset
        or step failure that actually ended the episode, leaving the caller
        chasing the wrong error.
        """

        try:
            LiberoBackend._safe_close(env)
        except Exception:
            logger.warning("closing the LIBERO environment failed", exc_info=True)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("LIBERO backend is closed")

    def _require_active(self, operation: str) -> None:
        self._require_open()
        if self._task is None or self._env is None:
            raise RuntimeError(f"reset must be called before {operation}")


__all__ = [
    "ACTION_DIM",
    "LIBERO_DISTRIBUTIONS",
    "LIBERO_SUITES",
    "LiberoBackend",
    "LiberoConformanceError",
    "LiberoDistribution",
    "validate_libero_task",
]
