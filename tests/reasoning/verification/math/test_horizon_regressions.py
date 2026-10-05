"""Known result-interpretation defects, not a new official benchmark run.

Result mappings are constructed transport fixtures using the handoff's reported
scalars. Public H64/H73 sources are captured separately and never executed: only
literal constants enter the independent, test-owned geometry calculations.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest

from alphaapollo.data_preprocess.math.horizon_math.problem import UPSTREAM_REVISION
from alphaapollo.reasoning.verification.math.horizon_diagnostics import result_diagnostics
from alphaapollo.reasoning.verification.math.horizon_math import _feedback, _project_result

FIXTURES = Path(__file__).parent / "fixtures/horizon_math/regressions"


def _project(task_id, result, mechanism="objective"):
    mode = "ground_truth_computable" if mechanism.startswith("numeric_") else "benchmark_best_known"
    return _project_result(
        task_id=task_id,
        mode=mode,
        mechanism=mechanism,
        result=result,
        source_revision=UPSTREAM_REVISION,
        required_digits=20,
        timeout_s=45,
        catalog_sha256="synthetic-catalog",
        baselines_sha256="synthetic-baselines",
        source_revision_verified=False,
        sage_command=None,
        candidate_execution="injected_evaluator",
        allow_unsafe_host_execution=False,
    )


def _objective_result(
    task_id, *, achieved, baseline, validator_metrics, comparison="beats_baseline"
):
    return {
        "problem_id": task_id,
        "valid": True,
        "validator_message": "Constructed transport fixture; see handoff for observed values.",
        "validator_metrics": validator_metrics,
        "baseline_comparison": {
            "result": comparison,
            "achieved_value": achieved,
            "baseline_value": baseline,
            "direction": "maximize",
        },
        "error_type": None,
        "error_message": None,
    }


def test_nested_scope_remains_diagnostic_not_an_official_score():
    # The public H75 fallback, also described in the historical three-round run.
    rows = [[v * 32**i for v in [0, 1, 3, 7, 15, 31]] for i in range(7)]
    differences = [b - a for row in rows for a, b in combinations(row, 2)]
    assert len(differences) == len(set(differences)) == 105
    scope = max(max(row) for row in rows)
    assert scope == 33_285_996_544

    raw = _objective_result(
        "dts_7_5_min_scope",
        achieved=None,
        baseline=112,
        validator_metrics={"metrics": {"scope": scope}},
        comparison="no_baseline",
    )
    raw["baseline_comparison"]["direction"] = "minimize"
    before = copy.deepcopy(raw)
    projected = _project(raw["problem_id"], raw)

    assert raw == before
    assert projected["valid"] is True
    assert projected["benchmark_success"] is False
    assert projected["raw_score"] is None
    assert projected["score"] is None
    assert projected["metrics"]["validator_metrics"] == {"metrics": {"scope": scope}}
    diagnostic = projected["diagnostics"]
    assert diagnostic["interpretation"] == "official_objective_unavailable"
    assert diagnostic["reported_scope"] == {
        "value": scope,
        "direction": "minimize",
        "source": "validator_metrics.metrics.scope",
    }
    assert "diagnostic only" in _feedback(raw["problem_id"], "benchmark_best_known", projected)
    assert "diagnostic_scope=33285996544 (minimize; not an official score)" in _feedback(
        raw["problem_id"], "benchmark_best_known", projected
    )


@pytest.mark.parametrize("scope", [True, -1, "112", 112.0, None])
def test_nested_scope_diagnostic_does_not_coerce_malformed_values(scope):
    diagnostics = result_diagnostics(
        task_id="dts_7_5_min_scope",
        mechanism="objective",
        metrics={"valid": True, "validator_metrics": {"metrics": {"scope": scope}}},
        baseline={"achieved_value": None},
    )
    assert "reported_scope" not in diagnostics


def test_invalid_witness_does_not_gain_a_scope_objective():
    diagnostics = result_diagnostics(
        task_id="dts_7_5_min_scope",
        mechanism="objective",
        metrics={"valid": False, "validator_metrics": {"metrics": {"scope": 111}}},
        baseline={"achieved_value": None},
    )
    assert "reported_scope" not in diagnostics


def test_nested_scope_does_not_override_an_available_official_objective():
    diagnostics = result_diagnostics(
        task_id="dts_7_5_min_scope",
        mechanism="objective",
        metrics={"valid": True, "validator_metrics": {"metrics": {"scope": 111}}},
        baseline={"achieved_value": 112},
    )
    assert diagnostics == {"interpretation": "official_result_only", "warnings": []}


def test_thin_triangle_baselines_keep_their_distinct_owners():
    # H72 r1's published area and the two separately owned baseline fields.
    area = 0.11035329001446988
    official_baseline = 0.1148103258186177
    diagnostic_baseline = 191403 / 1605632
    raw = _objective_result(
        "keich_thin_triangles_128",
        achieved=area,
        baseline=official_baseline,
        validator_metrics={"area": area, "baseline": diagnostic_baseline, "N": 128},
    )
    raw["baseline_comparison"]["direction"] = "minimize"
    raw["validator_message"] = f"Valid. Union area={area}, baseline={diagnostic_baseline}."
    before = copy.deepcopy(raw)
    projected = _project(raw["problem_id"], raw)

    assert raw == before
    assert projected["benchmark_success"] is True
    assert projected["raw_score"] == area
    assert projected["score"] == -area
    assert projected["baseline"]["baseline_value"] == official_baseline
    assert projected["metrics"]["validator_metrics"]["baseline"] == diagnostic_baseline
    assert projected["diagnostics"]["baseline_identity"] == {
        "official_comparator": official_baseline,
        "validator_diagnostic": diagnostic_baseline,
    }
    assert "diagnostic baseline differs" in _feedback(
        raw["problem_id"], "benchmark_best_known", projected
    )


@pytest.mark.parametrize("value", [True, float("inf"), float("nan"), "0.1192", None])
def test_baseline_diagnostic_does_not_coerce_non_finite_numeric_values(value):
    diagnostic = result_diagnostics(
        task_id="keich_thin_triangles_128",
        mechanism="objective",
        metrics={"validator_metrics": {"baseline": value}},
        baseline={"baseline_value": 0.1148103258186177},
    )
    assert "baseline_identity" not in diagnostic


def test_large_integer_baseline_diagnostic_does_not_overflow():
    diagnostic = result_diagnostics(
        task_id="keich_thin_triangles_128",
        mechanism="objective",
        metrics={"validator_metrics": {"baseline": 10**400}},
        baseline={"baseline_value": 0.1148103258186177},
    )
    assert diagnostic["baseline_identity"]["validator_diagnostic"] == 10**400


@pytest.mark.parametrize(
    ("task_id", "digits"),
    [("elliptic_kernel_f2_001", 141), ("tracy_widom_f2_mean", 20)],
)
def test_numeric_acceptance_is_not_closed_form_validation(task_id, digits):
    # Counts only: never copy the numeric target or run a reference-return oracle.
    raw = {"problem_id": task_id, "success": True, "matching_digits": digits}
    before = copy.deepcopy(raw)
    projected = _project(task_id, raw, "numeric_constant")

    assert raw == before
    assert projected["valid"] is True
    assert projected["benchmark_success"] is True
    assert projected["raw_score"] == digits
    assert projected["score"] == float(digits)
    assert projected["diagnostics"]["interpretation"] == "numeric_only"
    assert "does not verify the requested closed form" in _feedback(
        task_id, "ground_truth_computable", projected
    )


def test_numeric_function_has_the_same_no_symbolic_proof_boundary():
    diagnostic = result_diagnostics(
        task_id="synthetic_function",
        mechanism="numeric_function",
        metrics={"success": True, "matching_digits": 20},
        baseline=None,
    )
    assert diagnostic["interpretation"] == "numeric_only"


@pytest.mark.parametrize(
    ("task_id", "official", "baseline"),
    [
        ("lattice_packing_dim10", 0.09202111845929929, 0.09202111843130556),
        ("periodic_packing_dim10", 0.09961578691306178, 0.0996157828077088),
        ("lattice_packing_dim12", 0.04945417662524255, 0.04945417662424405),
        ("tammes_n15", 53.65785018209394, 53.657850129932676),
    ],
)
def test_geometry_warning_does_not_rejudge_the_official_result(task_id, official, baseline):
    raw = _objective_result(
        task_id,
        achieved=official,
        baseline=baseline,
        validator_metrics={"recorded_value": official},
    )
    before = copy.deepcopy(raw)
    projected = _project(task_id, raw)

    assert raw == before
    assert projected["valid"] is True
    assert projected["benchmark_success"] is True
    assert projected["raw_score"] == projected["score"] == official
    assert projected["diagnostics"]["interpretation"] == "independent_geometry_check_required"
    assert "for this candidate" in " ".join(projected["diagnostics"]["warnings"])
    assert projected["metrics"]["validator_metrics"] == {"recorded_value": official}


def _literal_constants(name, original_sha256, names):
    source = (FIXTURES / name).read_text(encoding="utf-8")
    # Markdown fenced text has one terminal newline absent from the original.
    assert source.endswith("\n")
    assert hashlib.sha256(source[:-1].encode()).hexdigest() == original_sha256
    module = ast.parse(source)
    assert len(module.body) == 1 and isinstance(module.body[0], ast.FunctionDef)
    function = module.body[0]
    assert function.name == "proposed_solution"
    constants = {}
    for statement in function.body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            if isinstance(target, ast.Name) and target.id in names:
                assert target.id not in constants
                constants[target.id] = ast.literal_eval(statement.value)
    assert set(constants) == names
    return constants


def _exact_determinant(matrix):
    """Small test-owned rational elimination, independent of upstream float LU."""
    rows = [[Fraction(value) for value in row] for row in matrix]
    determinant = Fraction(1)
    for column in range(len(rows)):
        pivot = next(row for row in range(column, len(rows)) if rows[row][column])
        if pivot != column:
            rows[pivot], rows[column] = rows[column], rows[pivot]
            determinant *= -1
        divisor = rows[column][column]
        determinant *= divisor
        for row in range(column + 1, len(rows)):
            multiplier = rows[row][column] / divisor
            rows[row] = [a - multiplier * b for a, b in zip(rows[row], rows[column], strict=True)]
    return determinant


def test_public_h64_counterexample_has_baseline_geometry():
    constants = _literal_constants(
        "task64_round6.txt",
        "891f12ed8225bc67ab295b582da2f2e96f9a4c8f881d612207b2e1559d6210a8",
        {"words", "unimodular_basis"},
    )
    basis, words = constants["unimodular_basis"], constants["words"]
    assert len(basis) == 10 and all(len(row) == 10 for row in basis)
    assert all(type(value) is int for row in basis for value in row)
    assert _exact_determinant(basis) == 1
    assert len(set(words)) == len(words) == 40
    assert all(type(word) is int and 0 <= word < 2**10 for word in words)
    assert min((a ^ b).bit_count() for a, b in combinations(words, 2)) == 4

    # Unimodular U generates Z^10, so 2U generates 2Z^10 exactly. Binary
    # shift differences have squared nearest-lattice distance equal to Hamming
    # distance. Both intra- and nearest inter-coset distance are exactly 2.
    covolume = 2**10 * abs(_exact_determinant(basis))
    density_coefficient = Fraction(len(words), 120 * covolume)
    assert covolume == 1024
    assert density_coefficient == Fraction(1, 3072)
    independently_computed_density = float(density_coefficient) * math.pi**5
    assert independently_computed_density == pytest.approx(0.0996157828077088, rel=0, abs=1e-16)
    historical_official_density = 0.09961578691306178
    assert historical_official_density - independently_computed_density > 1e-9


def _h73_points(constants, scale):
    # Trusted reconstruction of the inspected five-latitude/three-phase formula;
    # it is not eval/exec/import of the captured candidate source.
    points = []
    for z, phase in zip(constants["latitudes"], constants["phases"], strict=True):
        radius = math.sqrt(1 - z * z)
        for k in range(3):
            angle = phase + 2 * math.pi * k / 3
            points.append(
                [scale * radius * math.cos(angle), scale * radius * math.sin(angle), scale * z]
            )
    return points


def _normalized_minimum_angle(points):
    directions = [[x / math.sqrt(sum(t * t for t in point)) for x in point] for point in points]
    maximum_cosine = max(
        sum(x * y for x, y in zip(a, b, strict=True)) for a, b in combinations(directions, 2)
    )
    return math.degrees(math.acos(max(-1, min(1, maximum_cosine))))


def test_public_h73_counterexample_changes_radius_not_directions():
    constants = _literal_constants(
        "task73_round10.txt",
        "9eda6a59ad968d79050732addc1d0b0e758ff620eaee1de7cfaefd92734dd0f0",
        {"latitudes", "phases", "scale"},
    )
    assert len(constants["latitudes"]) == len(constants["phases"]) == 5
    assert constants["scale"] == 1.0000000009
    scaled = _h73_points(constants, constants["scale"])
    unscaled = _h73_points(constants, 1.0)
    assert len(scaled) == 15
    norms = [math.sqrt(sum(x * x for x in point)) for point in scaled]
    assert all(1 < norm < 1 + 1e-9 for norm in norms)

    minimum_chord = min(math.dist(a, b) for a, b in combinations(scaled, 2))
    unnormalized_angle = math.degrees(2 * math.asin(minimum_chord / 2))
    normalized_angle = _normalized_minimum_angle(scaled)
    assert unnormalized_angle == pytest.approx(53.65785018209394, rel=0, abs=2e-12)
    assert normalized_angle == pytest.approx(_normalized_minimum_angle(unscaled), rel=0, abs=2e-12)
    assert normalized_angle == pytest.approx(53.657850129932676, rel=0, abs=2e-12)
    assert unnormalized_angle - normalized_angle > 5e-8


def test_diagnostics_are_read_only_and_not_an_automatic_admission_decision():
    metrics = {"valid": True, "validator_metrics": {"ratio": 2.8}}
    baseline = {"achieved_value": 2.8, "baseline_value": 2.639, "result": "below_baseline"}
    before = copy.deepcopy((metrics, baseline))
    diagnostic = result_diagnostics(
        task_id="diff_basis_upper", mechanism="objective", metrics=metrics, baseline=baseline
    )
    assert diagnostic == {"interpretation": "official_result_only", "warnings": []}
    assert (metrics, baseline) == before
    assert "eligible" not in diagnostic and "certified" not in diagnostic
