# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Prepared-task and official registry identity validation for LIBERO/Pro."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alphaapollo.common.execution.robotics.backends.libero import runtime
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotTask

PROTOCOL = "openpi"
ACTION_FORMAT = "libero_7d"
ACTION_DIM = 7


class _Invalid(RobotProtocolError, ValueError):
    """A LIBERO prepared-task or runtime protocol error."""


def _canonical_string(metadata: Mapping[str, Any], field: str) -> str:
    value = metadata.get(field)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise _Invalid(f"LIBERO {field} must be a nonempty canonical string")
    return value


def validate(task: RobotTask) -> None:
    """Validate a task-level prepared row without importing a simulator."""

    if not isinstance(task, RobotTask):
        raise TypeError("task must be a RobotTask")
    if task.benchmark not in {"libero", "liberopro"}:
        raise _Invalid("LiberoBackend requires benchmark='libero' or 'liberopro'")
    metadata = task.backend_metadata
    if metadata.get("protocol") != PROTOCOL:
        raise _Invalid("LIBERO requires protocol='openpi'; rebuild the prepared dataset")
    revision = runtime.LIBERO_REVISION if task.benchmark == "libero" else runtime.LIBEROPRO_REVISION
    if metadata.get("source_revision") != revision:
        raise _Invalid(f"{task.benchmark} source_revision must equal {revision}")
    expected_version = runtime.environment_version(task.benchmark)
    if task.environment_version != expected_version:
        raise _Invalid(f"{task.benchmark} environment_version must equal {expected_version!r}")
    if metadata.get("action_format") != ACTION_FORMAT:
        raise _Invalid(f"LIBERO requires action_format={ACTION_FORMAT!r}")
    suites = runtime.LIBERO_SUITES if task.benchmark == "libero" else runtime.LIBEROPRO_SUITES
    suite = metadata.get("suite")
    if suite not in suites:
        raise _Invalid(f"{task.benchmark} requires an official published suite")
    if metadata.get("task_order_index") != 0:
        raise _Invalid("the pinned harness supports only task_order_index=0")
    task_index = metadata.get("task_index")
    expected_tasks = 90 if suite == "libero_90" else 10
    if type(task_index) is not int or not 0 <= task_index < expected_tasks:
        raise _Invalid(f"LIBERO task_index must be in [0, {expected_tasks})")
    identity_fields = (
        "task_name",
        "problem_folder",
        "bddl_file",
        "init_states_file",
    )
    missing = [field for field in identity_fields if field not in metadata]
    if missing:
        raise _Invalid(f"LIBERO task metadata is missing {missing}")
    for field in identity_fields:
        _canonical_string(metadata, field)
    count = metadata.get("initial_state_count")
    if type(count) is not int or count < 50:
        raise _Invalid("LIBERO initial_state_count must be an integer of at least 50")
    if {
        "initial_state_index",
        "max_episode_steps",
        "policy_horizon",
        "settling_action",
        "settling_steps",
        "simulator_seed",
    } & metadata.keys():
        raise _Invalid(
            "LIBERO task rows cannot carry rollout indexes, seeds, horizons, or "
            "settling policy; "
            "rebuild the prepared dataset"
        )
    if task.benchmark == "liberopro":
        runtime.validate_asset_metadata(metadata)


def validate_libero_task(task: RobotTask) -> None:
    validate(task)


def validate_identity(task: RobotTask, identity: Mapping[str, Any]) -> None:
    metadata = task.backend_metadata
    expected = {
        "suite": metadata["suite"],
        "task_index": metadata["task_index"],
        "name": metadata["task_name"],
        "language": task.instruction,
        "instruction": task.instruction,
        "problem_folder": metadata["problem_folder"],
        "bddl_file": metadata["bddl_file"],
        "init_states_file": metadata["init_states_file"],
    }
    mismatches = [key for key, value in expected.items() if identity.get(key) != value]
    if mismatches:
        raise _Invalid(
            f"LIBERO prepared task identity disagrees with the official registry: {mismatches}"
        )


__all__ = [
    "ACTION_DIM",
    "ACTION_FORMAT",
    "PROTOCOL",
    "validate",
    "validate_identity",
    "validate_libero_task",
]
