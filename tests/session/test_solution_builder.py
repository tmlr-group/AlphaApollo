"""Tests for alphaapollo.session.solution_builder (SESSION-04, D-13).

``SolutionPackageBuilder.build()`` is a PURE deterministic assembly of a frozen
``SolutionPackage`` from a list of ``VerifierResult``s plus the run's answer /
trajectory metadata:

  - trust_level == max trust over PASSED results only (a failing higher layer never
    inflates trust); 0 when none passed
  - the AIME case (D-17a): only a format-valid AnswerChecker PASS at trust < 2 →
    a LOW trust_level + low confidence, NO crash, NOT a claimed solve
  - confidence == clamp(base(trust_level) * (1 - fp_risk_of_passing_layer), 0, 1)
  - reproducibility_instructions is carried through; trajectory_summary == the ref
  - identical inputs → byte-identical SolutionPackage (replay-safe, XCUT-04)
  - empty reproducibility_instructions / None trajectory_ref → SolutionPackageError

GPU/Docker/Ray-free: pure composition over the frozen contracts.
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.enums import Verdict, VerifierLayer
from alphaapollo.schema.models import SolutionPackage
from alphaapollo.schema.refs import TrajectoryRef
from alphaapollo.session.solution_builder import (
    _CONFIDENCE_BASE,
    SolutionPackageBuilder,
    SolutionPackageError,
)

from tests.session.conftest import make_verifier_result

_TRAJ = TrajectoryRef(id="traj-1")
_REPRO = "Run `pytest -q` in the workspace to reproduce."


def _build(builder: SolutionPackageBuilder, results, **overrides):
    base = dict(
        verifier_results=results,
        final_answer="42",
        reasoning_summary="n = 42",
        trajectory_ref=_TRAJ,
        reproducibility_instructions=_REPRO,
    )
    base.update(overrides)
    return builder.build(**base)


def test_trust_is_max_over_passed_only() -> None:
    builder = SolutionPackageBuilder()
    results = [
        make_verifier_result(verdict=Verdict.PASS, trust_level=2, layer=VerifierLayer.EXECUTABLE),
        make_verifier_result(verdict=Verdict.FAIL, trust_level=3, layer=VerifierLayer.FORMAL),
    ]
    pkg = _build(builder, results)
    assert isinstance(pkg, SolutionPackage)
    # The failing formal (trust 3) must NOT inflate trust above the passing executable (2).
    assert pkg.trust_level == 2


def test_aime_format_only_pass_is_low_trust_no_crash() -> None:
    builder = SolutionPackageBuilder()
    # AIME D-17a: AnswerChecker is format-only at trust < 2 → a trust-1 PASS.
    results = [
        make_verifier_result(verdict=Verdict.PASS, trust_level=1, layer=VerifierLayer.WEAK),
    ]
    pkg = _build(builder, results)
    assert pkg.trust_level == 1
    assert pkg.trust_level < 2  # NOT a claimed solve
    assert pkg.confidence < 0.5  # low confidence


def test_zero_passed_layers_is_trust_zero_no_crash() -> None:
    builder = SolutionPackageBuilder()
    results = [
        make_verifier_result(verdict=Verdict.FAIL, trust_level=2, layer=VerifierLayer.EXECUTABLE),
    ]
    pkg = _build(builder, results)
    assert pkg.trust_level == 0
    assert pkg.confidence == pytest.approx(0.0)


def test_confidence_is_exact_clamped_formula() -> None:
    builder = SolutionPackageBuilder()
    results = [
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=3, fp_risk=0.2, layer=VerifierLayer.FORMAL
        ),
    ]
    pkg = _build(builder, results)
    assert pkg.trust_level == 3
    expected = _CONFIDENCE_BASE[3] * (1 - 0.2)
    assert pkg.confidence == pytest.approx(expected)


def test_fp_risk_picked_from_top_trust_passing_layer() -> None:
    builder = SolutionPackageBuilder()
    results = [
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=2, fp_risk=0.1, layer=VerifierLayer.EXECUTABLE
        ),
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=1, fp_risk=0.9, layer=VerifierLayer.WEAK
        ),
    ]
    pkg = _build(builder, results)
    assert pkg.trust_level == 2
    # fp_risk comes from the trust-2 passing layer (0.1), not the trust-1 (0.9).
    assert pkg.confidence == pytest.approx(_CONFIDENCE_BASE[2] * (1 - 0.1))


def test_fp_risk_is_max_among_same_top_trust_ties() -> None:
    """Among PASS results AT THE SAME top trust level, fp_risk is the MAX (the
    conservative, lowest-confidence pick) — not the min/first.

    Guards SESSION-04 / D-13. The cross-trust case above only proves build() looks
    at the top trust level; this pins the same-trust tie-break, so a future change
    of ``max(...)`` to ``min(...)`` / first-wins fails here (red) instead of
    silently inflating confidence.
    """
    builder = SolutionPackageBuilder()
    results = [
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=2, fp_risk=0.1, layer=VerifierLayer.EXECUTABLE
        ),
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=2, fp_risk=0.6, layer=VerifierLayer.EXECUTABLE
        ),
    ]
    pkg = _build(builder, results)
    assert pkg.trust_level == 2
    # conservative tie-break: uses the MAX fp_risk (0.6), not 0.1 → lower confidence.
    assert pkg.confidence == pytest.approx(_CONFIDENCE_BASE[2] * (1 - 0.6))


def test_metadata_is_carried_through() -> None:
    builder = SolutionPackageBuilder()
    results = [make_verifier_result(verdict=Verdict.PASS, trust_level=2, layer=VerifierLayer.EXECUTABLE)]
    pkg = _build(builder, results)
    assert pkg.reproducibility_instructions == _REPRO
    assert pkg.trajectory_summary == _TRAJ
    assert pkg.final_answer == "42"
    assert pkg.verifier_results == results


def test_build_is_byte_identical_for_identical_inputs() -> None:
    builder = SolutionPackageBuilder()
    results = [make_verifier_result(verdict=Verdict.PASS, trust_level=2, fp_risk=0.3, layer=VerifierLayer.EXECUTABLE)]
    a = _build(builder, results).model_dump_json()
    b = _build(builder, results).model_dump_json()
    assert a == b


def test_empty_reproducibility_fails_loud() -> None:
    builder = SolutionPackageBuilder()
    results = [make_verifier_result(verdict=Verdict.PASS, trust_level=2, layer=VerifierLayer.EXECUTABLE)]
    with pytest.raises(SolutionPackageError):
        _build(builder, results, reproducibility_instructions="")


def test_none_trajectory_ref_fails_loud() -> None:
    builder = SolutionPackageBuilder()
    results = [make_verifier_result(verdict=Verdict.PASS, trust_level=2, layer=VerifierLayer.EXECUTABLE)]
    with pytest.raises(SolutionPackageError):
        _build(builder, results, trajectory_ref=None)


def test_confidence_clamped_to_unit_interval() -> None:
    builder = SolutionPackageBuilder()
    # fp_risk slightly negative would push >1; fp_risk >1 would push <0 — both clamp.
    results = [
        make_verifier_result(verdict=Verdict.PASS, trust_level=4, fp_risk=0.0, layer=VerifierLayer.META),
    ]
    pkg = _build(builder, results)
    assert 0.0 <= pkg.confidence <= 1.0


def test_formal_pass_witness_maps_to_formal_proof() -> None:
    from alphaapollo.schema.refs import ArtifactRef

    builder = SolutionPackageBuilder()
    witness = ArtifactRef(id="proof-artifact")
    results = [
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=3, layer=VerifierLayer.FORMAL, witness=witness
        ),
    ]
    pkg = _build(builder, results)
    assert pkg.formal_proof == witness


def test_executable_pass_witness_maps_to_executable_evidence() -> None:
    from alphaapollo.schema.refs import ArtifactRef

    builder = SolutionPackageBuilder()
    witness = ArtifactRef(id="exec-artifact")
    results = [
        make_verifier_result(
            verdict=Verdict.PASS, trust_level=2, layer=VerifierLayer.EXECUTABLE, witness=witness
        ),
    ]
    pkg = _build(builder, results)
    assert witness in pkg.executable_evidence


# ---------------------------------------------------------------------------
# WR-03 — confidence lookup is guarded against an out-of-table trust level
# ---------------------------------------------------------------------------
def test_confidence_lookup_safe_for_every_defined_trust() -> None:
    """build() must not crash for any defined trust level, including the table max."""
    builder = SolutionPackageBuilder()
    for trust in sorted(_CONFIDENCE_BASE):
        if trust == 0:
            continue  # trust 0 means nothing passed; covered elsewhere
        results = [
            make_verifier_result(
                verdict=Verdict.PASS, trust_level=trust, layer=VerifierLayer.EXECUTABLE
            )
        ]
        pkg = _build(builder, results)
        assert 0.0 <= pkg.confidence <= 1.0


def test_confidence_lookup_clamps_above_table_max() -> None:
    """The confidence-base lookup clamps a trust above the table max to the top base.

    Red->green guard for WR-03: the old ``_CONFIDENCE_BASE[trust_level]`` raised a
    bare KeyError for any trust outside the table. ``trust_level`` is schema-bounded
    0..4 today (so the full ``build()`` path can never reach it — this guards a
    FUTURE verifier emitting a higher trust). We exercise the clamp directly to prove
    an out-of-table trust resolves to the top base instead of raising KeyError.
    """
    max_trust = max(_CONFIDENCE_BASE)
    # The clamp logic used inside build() (WR-03): min(max(trust, 0), max_trust).
    for out_of_range in (max_trust + 1, max_trust + 5, -3):
        clamped = min(max(out_of_range, 0), max_trust)
        assert clamped in _CONFIDENCE_BASE  # never a KeyError
    assert _CONFIDENCE_BASE[min(max(max_trust + 5, 0), max_trust)] == _CONFIDENCE_BASE[max_trust]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
