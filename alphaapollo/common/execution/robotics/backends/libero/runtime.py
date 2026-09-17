"""Verified source discovery and simulator construction for upstream LIBERO."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics._libero_initial_states import (
    libero_initial_state_load_context,
)
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.sources import source as _source

from .tasks import (
    _DISTRIBUTION_BY_BENCHMARK,
    _OFFICIAL_LIBERO_REVISION,
    _OFFICIAL_LIBEROPRO_REVISION,
    LiberoDistribution,
    _distribution_for_suite,
)

_OFFICIAL_LIBERO_CHECKOUT = _source("libero")

_OFFICIAL_LIBEROPRO_CHECKOUT = _source("liberopro")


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
    if not resolved.is_relative_to(root):
        raise RobotProtocolError(
            f"imported {name} from {resolved}, outside pinned official LIBERO source {root}"
        )
    return resolved


def _module_uses_only_root(module: Any, root: Path) -> bool:
    """Return whether a regular or namespace package resolves only inside ``root``."""

    source = getattr(module, "__file__", None)
    if isinstance(source, str) and source:
        return Path(source).resolve().is_relative_to(root)
    paths = getattr(module, "__path__", ())
    try:
        resolved = [Path(path).resolve() for path in paths]
        return bool(resolved) and all(path.is_relative_to(root) for path in resolved)
    except TypeError:
        return False


def _verify(checkout: Path, revision: str, label: str) -> Path:
    """Check the pinned source on every preflight, including reused processes."""
    checkout = checkout.resolve()
    if not (checkout / ".git").exists():
        raise RuntimeError(
            f"official {label} submodule is not initialized; run "
            "python -m alphaapollo.common.execution.robotics.containers exec; "
            "the launcher sets ALPHAAPOLLO_ROBOTICS_SOURCES"
        )
    actual = _git_output(checkout, "rev-parse", "HEAD")
    if actual != revision:
        raise RobotProtocolError(
            f"official {label} checkout revision mismatch: expected {revision}, got {actual}"
        )
    if _git_output(checkout, "status", "--porcelain", "--untracked-files=normal"):
        raise RobotProtocolError(
            f"official {label} checkout is dirty; refusing non-reproducible runtime"
        )
    return checkout


def _config() -> Path:
    config = Path(os.environ.get("LIBERO_CONFIG_PATH", "~/.libero")).expanduser().resolve()
    config = config / "config.yaml"
    if not config.is_file():
        raise RuntimeError(
            f"LIBERO config is missing at {config}; configure LIBERO_CONFIG_PATH "
            "non-interactively before starting AlphaApollo"
        )
    return config


def _preflight_official_libero_runtime() -> dict[str, Any]:
    """Verify the lazy-imported official runtime before creating a suite or env."""
    checkout = _verify(_OFFICIAL_LIBERO_CHECKOUT, _OFFICIAL_LIBERO_REVISION, "LIBERO")
    config_file = _config()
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

    return {
        "benchmark": "libero",
        "checkout": os.fspath(checkout),
        "revision": _OFFICIAL_LIBERO_REVISION,
        "config_file": os.fspath(config_file),
        "modules": {name: os.fspath(path) for name, path in modules.items()},
        "resources": resources,
    }


def _preflight_official_liberopro_runtime() -> dict[str, Any]:
    """Verify the native LIBERO-Pro checkout before selecting a perturbed suite."""

    checkout = _verify(_OFFICIAL_LIBEROPRO_CHECKOUT, _OFFICIAL_LIBEROPRO_REVISION, "LIBERO-Pro")
    source_root = checkout / "libero" / "libero"
    required = (source_root / "benchmark", source_root / "envs", source_root / "assets")
    if any(not path.is_dir() for path in required):
        raise RobotEvidenceError(
            "official LIBERO-Pro checkout is missing required runtime resources"
        )
    _config()
    # Both checkouts share the libero import name; select Pro before any import.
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
            or not Path(entry or os.curdir).resolve().is_relative_to(standard_root)
        ]
    if os.fspath(checkout) not in sys.path:
        sys.path.insert(0, os.fspath(checkout))
    return {
        "benchmark": "liberopro",
        "checkout": os.fspath(checkout),
        "revision": _OFFICIAL_LIBEROPRO_REVISION,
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
        if not candidate.is_relative_to(root):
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
    )


def _load_task_init_states(
    suite: Any,
    task_index: int,
    *,
    asset_path: Path | None = None,
) -> Any:
    """Load verified initial states with the shared, scoped NumPy allowance.

    LIBERO's bare torch.load needs this allowance on PyTorch >= 2.6. Lightweight
    injected suites also work without torch. Pro assets use their verified path.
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


class InitialStates:
    """Bind upstream reset to the task's already-verified initial-state bytes."""

    def __init__(self, suite, index, states):
        self.suite, self.index, self.states = suite, index, states

    def __getattr__(self, name):
        return getattr(self.suite, name)

    def get_task_init_states(self, index):
        if index != self.index:
            raise RobotProtocolError("upstream reset requested a different task's initial states")
        return self.states


class Simulator:
    """Construction hook preserving continuous controls and original step evidence.

    Upstream still calls reset/set_init_state/step. Its optional recorder receives
    array images and a numeric reward; canonical evidence retains original values.
    """

    def __init__(self, environment, *, gripper_rule):
        self.environment = environment
        self.gripper_rule = gripper_rule
        self.request = None
        self.result = None
        self.completed = 0
        self.observation = None
        self.close_error = None

    def __getattr__(self, name):
        return getattr(self.environment, name)

    @staticmethod
    def image(observation):
        if not isinstance(observation, Mapping):
            return observation
        import numpy as np

        value = dict(observation)
        for key in ("agentview_image", "robot0_eye_in_hand_image"):
            if value.get(key) is not None:
                value[key] = np.asarray(value[key])
        return value

    def reset(self):
        self.result = None
        self.completed = 0
        self.observation = self.environment.reset()
        return self.image(self.observation)

    def set_init_state(self, state):
        self.observation = self.environment.set_init_state(state)
        return self.image(self.observation)

    def step(self, action):
        import math

        values = list(action)
        if self.gripper_rule == "continuous":
            if self.request is None:
                raise RobotProtocolError("continuous gripper requires the bound requested action")
            values[-1] = self.request[-1]
        self.result = None
        self.result = self.environment.step(values)
        self.completed += 1
        if not isinstance(self.result, (tuple, list)) or len(self.result) != 4:
            raise ValueError("LIBERO env.step must return (observation, reward, done, info)")
        raw, reward, done, info = self.result
        self.observation = raw
        # NullEpisodeRecorder is upstream-only. Missing/malformed rewards remain
        # absent with warnings in the AlphaApollo transition, never scored as zero.
        try:
            recorded = float(reward)
            if not math.isfinite(recorded):
                recorded = 0.0
        except (TypeError, ValueError):
            recorded = 0.0
        return self.image(raw), recorded, done, info

    def close(self):
        try:
            self.environment.close()
        except Exception as error:
            self.close_error = error
            raise
