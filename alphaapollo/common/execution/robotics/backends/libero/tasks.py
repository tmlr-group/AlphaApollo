"""LIBERO/Pro prepared task identities and content-addressed asset contracts."""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotAction, RobotObservation, RobotTask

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
    """Prepared benchmark identity; distribution is None for official checkouts."""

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


_DISTRIBUTION_BY_BENCHMARK = {record.benchmark: record for record in LIBERO_DISTRIBUTIONS}
_DISTRIBUTION_BY_SUITE = {
    suite: record for record in LIBERO_DISTRIBUTIONS for suite in record.suites
}

ACTION_DIM = 7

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

_OFFICIAL_LIBERO_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"

_OFFICIAL_LIBEROPRO_REVISION = "13613f0cc90e3869b157d34f7a88e7d6041cd423"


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


def _distribution_for_suite(suite: str) -> LiberoDistribution:
    """Resolve a suite only after _task_spec validates its benchmark."""

    record = _DISTRIBUTION_BY_SUITE.get(suite)
    if record is None:
        raise ValueError(
            f"LIBERO suite {suite!r} belongs to no supported benchmark; expected one of "
            f"{sorted(_DISTRIBUTION_BY_SUITE)}"
        )
    return record


def _positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"LIBERO {name} must be a positive integer")
    return value


def _nonempty_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"LIBERO {name} must be a non-empty string")
    return value.strip()


def _required_identity_str(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _LiberoEvidenceValueError(f"LIBERO {name} must be a non-empty string")
    return value.strip()


def _required_identity_index(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _LiberoProtocolTypeError(f"LIBERO {name} must be an integer")
    if value < 0:
        raise _LiberoProtocolValueError(f"LIBERO {name} must be non-negative")
    return value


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
    spec: dict[str, Any] = {"suite": suite, "problem_folder": problem_folder}
    for field in _REQUIRED_SPEC_FIELDS:
        if field not in spec:
            validate = (
                _required_identity_index if field.endswith("_index") else _required_identity_str
            )
            spec[field] = validate(metadata[field], name=field)
    # Both supported benchmarks execute official checkouts, never packaged wheels.
    for field in ("package_distribution", "package_version"):
        if metadata.get(field) is not None:
            value = _required_identity_str(metadata[field], name=field)
            raise _LiberoProtocolValueError(
                f"benchmark {task.benchmark!r} executes an official checkout and cannot accept "
                f"{field}={value!r}"
            )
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
    if not candidate.is_relative_to(root):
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
        *(spec[field] for field in _REQUIRED_SPEC_FIELDS),
        spec.get("source_revision"),
        spec.get("asset_manifest_id"),
        spec.get("asset_bddl_sha256"),
        spec.get("asset_init_states_sha256"),
    )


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


def _action_values(action: RobotAction) -> tuple[float, ...]:
    if action.kind != "continuous":
        raise _LiberoProtocolValueError(
            f"LIBERO actions require kind='continuous', got {action.kind!r}"
        )
    raw = action.arguments.get("values")
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise _LiberoProtocolValueError("LIBERO actions require a numeric arguments.values array")
    if not raw:
        raise _LiberoProtocolValueError("LIBERO action values must not be empty")
    if any(
        isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)) for item in raw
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


def _resolve_pro_assets(
    distribution: LiberoDistribution,
    asset_root: Path | None,
    spec: Mapping[str, Any],
) -> tuple[Path | None, Path | None, Path | None]:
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
