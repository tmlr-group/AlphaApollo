# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Schema constants, canonical JSON encoding, and scalar predicates for robotics manifests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

# v5 binds scope and RunManifest identity, preserves complete Driver evidence,
# and records controller-interactive execution semantics.
ROBOT_EPISODE_EVIDENCE_SCHEMA_VERSION = 5
ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION = 1

VALIDITIES = frozenset({"VALID", "EVIDENCE_INVALID", "PROTOCOL_INVALID", "SYSTEM_INVALID"})
FAILURE_STAGES = frozenset({"reset", "settling", "driver", "policy", "horizon", "finalization"})
PRE_FINALIZATION_FAILURE_STAGES = FAILURE_STAGES - {"finalization"}
REQUESTED_SCOPES = frozenset({"diagnostic", "formal"})
DRIVER_STOP_REASONS = frozenset({"completed", "method_budget_exhausted", "unrecoverable"})
ZERO_SETTLING_BENCHMARKS = frozenset({"robocasa", "robodojo", "robopaint", "vlabench"})


def canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_non_negative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def is_positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def projection_value_matches(actual: object, expected: object) -> bool:
    return type(actual) is type(expected) and actual == expected


def has_valid_settling_steps(episode: Mapping[str, Any]) -> bool:
    value = episode.get("settling_steps")
    task = episode.get("task")
    if isinstance(task, Mapping) and task.get("benchmark") in ZERO_SETTLING_BENCHMARKS:
        return type(value) is int and value == 0
    return is_positive_int(value)
