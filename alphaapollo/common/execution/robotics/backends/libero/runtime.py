# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Pinned source and published-asset verification for LIBERO runtimes."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics._libero_initial_states import (
    libero_initial_state_load_context,
)
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotTask
from alphaapollo.common.execution.robotics.sources import VERSIONS, git_output, source


class _LiberoProtocolValueError(RobotProtocolError, ValueError):
    """Protocol error that preserves direct-backend ``ValueError`` catches."""


class _LiberoEvidenceValueError(RobotEvidenceError, ValueError):
    """Evidence error that preserves direct-backend ``ValueError`` catches."""


LIBERO_REVISION = VERSIONS["libero"]
LIBEROPRO_REVISION = VERSIONS["liberopro"]
LIBEROPRO_ASSET_REVISION = VERSIONS["liberopro-assets"]

LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_90",
    "libero_10",
)
LIBEROPRO_SUITES = tuple(
    f"{base}_{perturbation}"
    for base in ("libero_goal", "libero_spatial", "libero_10", "libero_object")
    for perturbation in ("object", "swap", "lan", "task")
)
SUITE_HORIZONS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
_NON_SOURCE_RUNTIME_ROOTS = (
    Path("libero/datasets"),
    Path("libero/results"),
    Path("libero/videos"),
    Path("libero/logs"),
    Path("libero/libero/datasets"),
    Path("libero/libero/results"),
    Path("libero/libero/videos"),
    Path("libero/libero/logs"),
)
_LOAD_AFFECTING_SUFFIXES = frozenset({".py", ".pyi", ".so", ".pyd", ".dylib", ".pth"})


def horizon(suite: str) -> int:
    """Return the official policy horizon for a standard or Pro suite."""

    if suite in SUITE_HORIZONS:
        return SUITE_HORIZONS[suite]
    for base, value in SUITE_HORIZONS.items():
        if suite.startswith(f"{base}_"):
            return value
    raise _LiberoProtocolValueError(f"unsupported LIBERO suite {suite!r}")


def environment_version(benchmark: str) -> str:
    if benchmark == "libero":
        return f"libero-{LIBERO_REVISION}"
    if benchmark == "liberopro":
        return f"liberopro-{LIBEROPRO_REVISION}+assets-{LIBEROPRO_ASSET_REVISION}"
    raise _LiberoProtocolValueError(f"unsupported LIBERO benchmark {benchmark!r}")


def load_initial_states(suite: Any, task_id: int) -> Any:
    """Load one official state array under the shared scoped NumPy allowlist."""

    torch_module = importlib.import_module("torch")
    with libero_initial_state_load_context(torch_module):
        return suite.get_task_init_states(task_id)


def published_instruction(path: Path) -> str:
    """Read the Pro policy instruction from its published BDDL, not its filename."""

    text = path.read_text(encoding="utf-8")
    match = re.search(r"\(:language\s+(?:\"([^\"]+)\"|([^\)]+))\)", text, re.IGNORECASE)
    if not match:
        raise ValueError(f"LIBERO-Pro BDDL has no (:language ...) instruction: {path}")
    # LIBERO's PDDL scanner lowercases the source and joins language tokens.
    # Preserve that model input: pi0.5's tokenizer retains prompt case.
    return " ".join((match.group(1) or match.group(2) or "").lower().split())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_reference(relative: object, expected: object, *, label: str) -> tuple[str, str]:
    if not isinstance(relative, str) or not relative.strip() or relative != relative.strip():
        raise _LiberoProtocolValueError(
            f"LIBERO-Pro {label} asset path must be a canonical relative path"
        )
    candidate = Path(relative)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise _LiberoProtocolValueError(f"LIBERO-Pro {label} asset path is unsafe")
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise _LiberoProtocolValueError(f"LIBERO-Pro {label} asset digest is invalid")
    return relative, expected


def validate_asset_metadata(metadata: Mapping[str, Any]) -> None:
    """Validate immutable Pro asset identities without reading the filesystem."""

    manifest_id = metadata.get("asset_manifest_id")
    if not isinstance(manifest_id, str) or re.fullmatch(r"[0-9a-f]{64}", manifest_id) is None:
        raise _LiberoProtocolValueError("LIBERO-Pro asset_manifest_id must be a SHA-256")
    _asset_reference(
        metadata.get("asset_bddl_path"),
        metadata.get("asset_bddl_sha256"),
        label="BDDL",
    )
    _asset_reference(
        metadata.get("asset_init_states_path"),
        metadata.get("asset_init_states_sha256"),
        label="initial-state",
    )


def _allowed_generated_source_path(relative: Path) -> bool:
    if any(part == "__pycache__" or part.endswith(".egg-info") for part in relative.parts):
        return True
    return relative.suffix.lower() not in _LOAD_AFFECTING_SUFFIXES and any(
        relative.is_relative_to(root) for root in _NON_SOURCE_RUNTIME_ROOTS
    )


def _verify_source_tree(checkout: Path, benchmark: str) -> None:
    """Reject source-affecting index flags, changes, and untracked files."""

    for entry in git_output(checkout, "ls-files", "-v").splitlines():
        if entry and (entry[0] == "S" or entry[0].islower()):
            raise RobotProtocolError(f"official {benchmark} checkout uses hidden Git index flags")
    if git_output(
        checkout,
        "status",
        "--porcelain=v1",
        "--untracked-files=no",
        "--ignore-submodules=none",
    ):
        raise RobotProtocolError(
            f"official {benchmark} checkout has tracked modifications; refusing runtime"
        )
    for ignored in (False, True):
        arguments = ["ls-files", "--others", "--exclude-standard"]
        if ignored:
            arguments.append("--ignored")
        arguments.extend(("--", "libero"))
        for value in git_output(checkout, *arguments).splitlines():
            relative = Path(value)
            if not _allowed_generated_source_path(relative):
                raise RobotProtocolError(
                    f"official {benchmark} checkout contains source-affecting extra file: "
                    f"{relative}"
                )


def _asset(asset_root: Path, relative: object, expected: object, *, label: str) -> Path:
    relative, expected = _asset_reference(relative, expected, label=label)
    candidate = Path(relative)
    root = asset_root.resolve()
    unresolved = root / candidate
    current = root
    for part in candidate.parts:
        current /= part
        if current.is_symlink():
            raise _LiberoEvidenceValueError(
                f"LIBERO-Pro {label} asset must not use a symbolic link: {relative}"
            )
    path = unresolved.resolve()
    try:
        path.relative_to(root)
    except ValueError:
        raise _LiberoProtocolValueError(
            f"LIBERO-Pro {label} asset escapes the configured asset root"
        ) from None
    if not path.is_file() or _sha256(path) != expected:
        raise _LiberoEvidenceValueError(
            f"LIBERO-Pro {label} asset does not match its prepared SHA-256: {relative}"
        )
    return path


def _asset_manifest(asset_root: Path, metadata: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    """Bind prepared Pro asset fields to the copied immutable manifest."""

    path = asset_root / "manifest.json"
    if path.is_symlink() or not path.is_file():
        raise _LiberoEvidenceValueError(f"LIBERO-Pro asset manifest must be a regular file: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _LiberoEvidenceValueError(
            f"cannot read the LIBERO-Pro asset manifest: {path}"
        ) from exc
    if not isinstance(raw, dict) or raw.get("hf_revision") != LIBEROPRO_ASSET_REVISION:
        raise _LiberoEvidenceValueError(
            "LIBERO-Pro asset manifest does not use the pinned published revision"
        )
    files = raw.get("files")
    if not isinstance(files, dict) or not files:
        raise _LiberoEvidenceValueError(
            "LIBERO-Pro asset manifest requires a nonempty files mapping"
        )
    normalized: dict[str, str] = {}
    for relative, digest in files.items():
        if (
            not isinstance(relative, str)
            or not relative
            or relative != relative.strip()
            or Path(relative).is_absolute()
            or not Path(relative).parts
            or ".." in Path(relative).parts
            or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise _LiberoEvidenceValueError(
                "LIBERO-Pro asset manifest contains an invalid path or digest"
            )
        normalized[relative] = digest
    manifest_id = hashlib.sha256(
        "".join(f"{key}\t{normalized[key]}\n" for key in sorted(normalized)).encode()
    ).hexdigest()
    declared_id = raw.get("manifest_id")
    if declared_id is not None and declared_id != manifest_id:
        raise _LiberoEvidenceValueError(
            "LIBERO-Pro declared manifest_id disagrees with its canonical files mapping"
        )
    if metadata.get("asset_manifest_id") != manifest_id:
        raise _LiberoProtocolValueError(
            "LIBERO-Pro prepared asset_manifest_id disagrees with the runtime manifest"
        )
    for path_field, digest_field in (
        ("asset_bddl_path", "asset_bddl_sha256"),
        ("asset_init_states_path", "asset_init_states_sha256"),
    ):
        relative = metadata.get(path_field)
        expected = metadata.get(digest_field)
        if not isinstance(relative, str) or normalized.get(relative) != expected:
            raise _LiberoProtocolValueError(
                f"LIBERO-Pro prepared {path_field} is not bound to the runtime manifest"
            )
    return manifest_id, normalized


def verify(task: RobotTask, *, asset_root: Path | None = None) -> dict[str, Any]:
    """Verify source revision, import origin, cleanliness and Pro assets.

    This function is called before benchmark construction or reset, so a
    provenance failure cannot happen after a simulator side effect.
    """

    benchmark = task.benchmark
    if benchmark not in {"libero", "liberopro"}:
        raise _LiberoProtocolValueError("task is not a LIBERO benchmark")
    revision = LIBERO_REVISION if benchmark == "libero" else LIBEROPRO_REVISION
    if task.environment_version != environment_version(benchmark):
        raise _LiberoProtocolValueError(
            f"{benchmark} environment_version does not match the pinned runtime"
        )
    if benchmark == "liberopro":
        image_assets = os.environ.get("ALPHAAPOLLO_LIBEROPRO_ASSETS")
        if (
            asset_root is None
            or not asset_root.is_dir()
            or not image_assets
            or asset_root.resolve() != Path(image_assets).resolve()
        ):
            raise _LiberoEvidenceValueError(
                "LIBERO-Pro requires the verified asset root baked into its harness image"
            )
    checkout = source(benchmark)
    if not (checkout / ".git").exists():
        raise RuntimeError(
            f"official {benchmark} source is missing; run the pinned robotics container"
        )
    measured = git_output(checkout, "rev-parse", "HEAD")
    if measured != revision:
        raise RobotProtocolError(
            f"official {benchmark} checkout revision mismatch: expected {revision}, got {measured}"
        )
    _verify_source_tree(checkout, benchmark)
    if task.backend_metadata.get("source_revision") != measured:
        raise _LiberoProtocolValueError(
            f"{benchmark} runtime disagrees with prepared source_revision"
        )
    try:
        modules = {
            name: importlib.import_module(name)
            for name in (
                "libero",
                "libero.libero",
                "libero.libero.benchmark",
                "libero.libero.envs",
            )
        }
    except ImportError as exc:
        raise RuntimeError(
            f"the pinned {benchmark} checkout does not import in this runtime"
        ) from exc
    for name, module in modules.items():
        candidates = _module_paths(module)
        if not candidates or not all(
            _inside(candidate, checkout.resolve()) for candidate in candidates
        ):
            raise _LiberoEvidenceValueError(
                f"imported {name} is outside the pinned {benchmark} checkout {checkout}"
            )

    package = modules["libero.libero"]
    get_libero_path = getattr(package, "get_libero_path", None)
    if not callable(get_libero_path):
        raise _LiberoEvidenceValueError("imported libero.libero exposes no resource locator")
    package_root = (checkout / "libero" / "libero").resolve()
    task_root = package_root
    if benchmark == "liberopro":
        assert asset_root is not None
        task_root = asset_root.resolve()
    expected_resources = {
        "bddl_files": task_root / "bddl_files",
        "init_states": task_root / "init_files",
        "assets": package_root / "assets",
    }
    for key, expected in expected_resources.items():
        actual = Path(get_libero_path(key)).expanduser().resolve()
        if actual != expected or not actual.is_dir():
            raise _LiberoEvidenceValueError(
                f"{benchmark} resource {key} resolves to {actual}, expected {expected}"
            )

    provenance: dict[str, Any] = {"benchmark": benchmark, "revision": measured}
    if benchmark == "liberopro":
        assert asset_root is not None
        metadata = task.backend_metadata
        manifest_id, _ = _asset_manifest(asset_root, metadata)
        bddl_path = _asset(
            asset_root,
            metadata.get("asset_bddl_path"),
            metadata.get("asset_bddl_sha256"),
            label="BDDL",
        )
        if published_instruction(bddl_path) != task.instruction:
            raise _LiberoProtocolValueError(
                "LIBERO-Pro prepared instruction disagrees with the verified published BDDL"
            )
        _asset(
            asset_root,
            metadata.get("asset_init_states_path"),
            metadata.get("asset_init_states_sha256"),
            label="initial-state",
        )
        provenance.update(
            {
                "asset_revision": LIBEROPRO_ASSET_REVISION,
                "asset_manifest_id": manifest_id,
            }
        )
    return provenance


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _module_paths(module: Any) -> tuple[Path, ...]:
    values: list[Path] = []
    origin = getattr(module, "__file__", None)
    if isinstance(origin, str) and origin:
        values.append(Path(origin).resolve())
    locations = getattr(module, "__path__", ())
    try:
        values.extend(Path(value).resolve() for value in locations)
    except TypeError:
        return ()
    return tuple(values)


__all__ = [
    "LIBERO_REVISION",
    "LIBEROPRO_ASSET_REVISION",
    "LIBEROPRO_REVISION",
    "LIBERO_SUITES",
    "LIBEROPRO_SUITES",
    "SUITE_HORIZONS",
    "environment_version",
    "horizon",
    "load_initial_states",
    "published_instruction",
    "validate_asset_metadata",
    "verify",
]
