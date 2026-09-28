"""Interpret known upstream limitations without repairing or replacing scores.

The Verifier persists these advisory notes beside its official fields and includes
the warnings in solver feedback. They are not an admission gate, a second grader,
or a certificate for the submitted candidate. Public evidence is linked in the
package README and the regression fixtures.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any


def result_diagnostics(
    *,
    task_id: str,
    mechanism: str,
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Describe only what the returned official result and range audit establish.

    In particular, the lattice/angle warnings identify affected tasks, not a
    detected defect in this candidate. No source is executed, no coordinates are
    reconstructed, and no score or validity field is changed here.
    """

    diagnostics: dict[str, Any] = {"interpretation": "official_result_only", "warnings": []}
    warnings = diagnostics["warnings"]
    if mechanism in {"numeric_constant", "numeric_function"}:
        diagnostics["interpretation"] = "numeric_only"
        warnings.append(
            "Numeric agreement does not verify the requested closed form, symbolic "
            "admissibility, or mathematical proof."
        )

    if task_id in {"lattice_packing_dim10", "lattice_packing_dim12"}:
        diagnostics["interpretation"] = "independent_geometry_check_required"
        warnings.append(
            "Equivalent lattice bases or uniform scaling have produced official score "
            "artifacts on this task. Independently check packing invariants before "
            "counting a score increase as mathematical improvement; no such check "
            "was performed for this candidate."
        )
    elif task_id == "periodic_packing_dim10":
        diagnostics["interpretation"] = "independent_geometry_check_required"
        warnings.append(
            "Equivalent periodic packings have produced false official improvements "
            "on this task. Independently check the lattice covolume and minimum center "
            "distance; a numerical improvement tolerance alone is not a certificate. "
            "No independent check was performed for this candidate."
        )
    elif task_id == "tammes_n15":
        diagnostics["interpretation"] = "independent_geometry_check_required"
        warnings.append(
            "Accepted radial rescaling has raised this task's official angle without "
            "improving spherical directions. Compare normalized directions before "
            "claiming a geometric improvement; no such check was performed for this "
            "candidate."
        )

    validator_metrics = metrics.get("validator_metrics")
    if not isinstance(validator_metrics, Mapping):
        return diagnostics

    if task_id == "dts_7_5_min_scope" and (
        baseline is None or baseline.get("achieved_value") is None
    ):
        diagnostics["interpretation"] = "official_objective_unavailable"
        warnings.append(
            "The official objective is missing. A nested scope, when present for a "
            "valid witness, is diagnostic only; it does not replace the official "
            "null score or establish benchmark success."
        )
        nested = validator_metrics.get("metrics")
        scope = nested.get("scope") if isinstance(nested, Mapping) else None
        if metrics.get("valid") is True and type(scope) is int and scope >= 0:
            diagnostics["reported_scope"] = {
                "value": scope,
                "direction": "minimize",
                "source": "validator_metrics.metrics.scope",
            }

    if task_id == "keich_thin_triangles_128" and baseline is not None:
        comparator_value = baseline.get("baseline_value")
        diagnostic_value = validator_metrics.get("baseline")
        if _finite_number(comparator_value) and _finite_number(diagnostic_value):
            diagnostics["baseline_identity"] = {
                "official_comparator": comparator_value,
                "validator_diagnostic": diagnostic_value,
            }
            if comparator_value != diagnostic_value:
                warnings.append(
                    "The validator's diagnostic baseline differs from the official "
                    "comparator baseline. Only baseline_comparison determines "
                    "benchmark success; neither value has been replaced."
                )
    return diagnostics


def _finite_number(value: object) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, float) and math.isfinite(value)
    )
