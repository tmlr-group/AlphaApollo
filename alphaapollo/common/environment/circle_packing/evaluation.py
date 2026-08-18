"""Trusted host-side validation and scoring for circle packing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

CIRCLE_COUNT = 26
TARGET_SUM_RADII = 2.635
CONSTRAINT_TOLERANCE = 1e-6


@dataclass(frozen=True, slots=True)
class PackingEvaluation:
    """One trusted evaluation, including diagnostics for invalid output."""

    sum_radii: float = 0.0
    target_ratio: float = 0.0
    validity: float = 0.0
    combined_score: float = 0.0
    reported_sum: float | None = None
    reported_sum_matches: bool | None = None
    failure_code: str | None = None
    failure_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return self.validity == 1.0

    def to_metadata(self) -> dict[str, Any]:
        value = {
            "sum_radii": self.sum_radii,
            "target_ratio": self.target_ratio,
            "validity": self.validity,
            "combined_score": self.combined_score,
            "reported_sum": self.reported_sum,
            "reported_sum_matches": self.reported_sum_matches,
            **self.metadata,
        }
        if self.failure_code is not None:
            value["failure_code"] = self.failure_code
        if self.failure_message is not None:
            value["failure_message"] = self.failure_message
        return value


def evaluate_packing(payload: Any) -> PackingEvaluation:
    """Validate an upstream-compatible ``run_packing`` result and score it."""

    if not isinstance(payload, dict):
        return _invalid("malformed_result", "candidate result must be an object")
    missing = {"centers", "radii", "reported_sum"} - payload.keys()
    if missing:
        return _invalid(
            "malformed_result",
            f"candidate result is missing fields: {', '.join(sorted(missing))}",
        )

    if _contains_boolean(payload["centers"]) or _contains_boolean(payload["radii"]):
        return _invalid("non_numeric_result", "centers and radii must not contain booleans")
    try:
        centers = np.asarray(payload["centers"], dtype=float)
        radii = np.asarray(payload["radii"], dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        return _invalid("non_numeric_result", f"centers and radii must be numeric: {exc}")

    if centers.shape != (CIRCLE_COUNT, 2) or radii.shape != (CIRCLE_COUNT,):
        return _invalid(
            "invalid_shape",
            f"expected centers shape ({CIRCLE_COUNT}, 2) and radii shape "
            f"({CIRCLE_COUNT},), got {centers.shape} and {radii.shape}",
        )
    if not np.isfinite(centers).all() or not np.isfinite(radii).all():
        return _invalid("non_finite_result", "centers and radii must contain only finite values")

    reported_raw = payload["reported_sum"]
    if isinstance(reported_raw, (bool, str, bytes)):
        return _invalid("non_numeric_result", "reported_sum must be a finite number")
    try:
        reported_sum = float(reported_raw)
    except (TypeError, ValueError, OverflowError):
        return _invalid("non_numeric_result", "reported_sum must be a finite number")
    if not math.isfinite(reported_sum):
        return _invalid("non_finite_result", "reported_sum must be finite")

    negative = np.flatnonzero(radii < 0.0)
    if negative.size:
        index = int(negative[0])
        return _invalid(
            "negative_radius",
            f"circle {index} has negative radius {radii[index]!r}",
            reported_sum=reported_sum,
        )

    x = centers[:, 0]
    y = centers[:, 1]
    boundary_violations = np.flatnonzero(
        (x - radii < -CONSTRAINT_TOLERANCE)
        | (x + radii > 1.0 + CONSTRAINT_TOLERANCE)
        | (y - radii < -CONSTRAINT_TOLERANCE)
        | (y + radii > 1.0 + CONSTRAINT_TOLERANCE)
    )
    if boundary_violations.size:
        index = int(boundary_violations[0])
        return _invalid(
            "outside_unit_square",
            f"circle {index} is outside the unit square",
            reported_sum=reported_sum,
        )

    for left in range(CIRCLE_COUNT):
        offsets = centers[left + 1 :] - centers[left]
        distances = np.sqrt(np.sum(offsets * offsets, axis=1))
        minimum = radii[left] + radii[left + 1 :] - CONSTRAINT_TOLERANCE
        overlaps = np.flatnonzero(distances < minimum)
        if overlaps.size:
            right = left + 1 + int(overlaps[0])
            return _invalid(
                "overlap",
                f"circles {left} and {right} overlap",
                reported_sum=reported_sum,
            )

    sum_radii = float(np.sum(radii))
    target_ratio = sum_radii / TARGET_SUM_RADII
    reported_sum_matches = abs(sum_radii - reported_sum) <= CONSTRAINT_TOLERANCE
    metadata: dict[str, Any] = {}
    if not reported_sum_matches:
        metadata["reported_sum_warning"] = (
            "reported_sum differs from the trusted recomputation by more than 1e-6"
        )
    return PackingEvaluation(
        sum_radii=sum_radii,
        target_ratio=target_ratio,
        validity=1.0,
        combined_score=target_ratio,
        reported_sum=reported_sum,
        reported_sum_matches=reported_sum_matches,
        metadata=metadata,
    )


def _invalid(
    code: str,
    message: str,
    *,
    reported_sum: float | None = None,
) -> PackingEvaluation:
    return PackingEvaluation(
        reported_sum=reported_sum,
        failure_code=code,
        failure_message=message,
    )


def _contains_boolean(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.bool_):
            return True
        if value.dtype == object:
            return any(isinstance(item, (bool, np.bool_)) for item in value.flat)
        return False
    if isinstance(value, (list, tuple)):
        return any(_contains_boolean(item) for item in value)
    return False
