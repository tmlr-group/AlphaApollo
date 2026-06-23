"""VerifierGraph trust aggregation + AND/OR/weighted composition (VERIFY-05 / D-10).

Behavior contracts, ALL via recording fake layers (no GPU / Docker / Ray):

  - aggregate ``trust_level`` = the highest trust among PASSED layers; a failing
    higher layer does NOT inflate trust (T-02-22). Documented examples:
      * executable-pass (trust 2) + formal-fail (trust 3) → aggregate trust 2.
      * formal-pass (trust 3)                             → aggregate trust 3.
  - composition modes read ONLY from the frozen ``VerifierGraphConfig``
    (``composition`` + ``weights``):
      * AND  → PASS iff every trust-bearing layer that ran passed.
      * OR   → PASS iff any trust-bearing layer passed.
      * WEIGHTED → PASS iff the weighted pass-mass reaches the threshold.
  - a weak (trust-1) pass alone can NEVER reach the trust>=2 solve bar regardless of
    the composition mode (T-02-25 — structural FP=0 protection).

``from __future__ import annotations`` first; flat ``test_*`` funcs; runnable
``__main__`` block (mirrors ``tests/schema/test_round_trip.py``).
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.enums import (
    Verdict,
    VerifierComposition,
    VerifierLayer,
)
from alphaapollo.schema.models import VerifierGraphConfig, VerifierResult
from alphaapollo.verifiers.graph import VerifierGraph, VerifierGraphError


def _result(
    layer: VerifierLayer,
    verdict: Verdict,
    trust_level: int,
    *,
    score: float | None = None,
    details: dict | None = None,
) -> VerifierResult:
    """Build a per-layer ``VerifierResult`` for an aggregation fixture."""
    return VerifierResult(
        verifier_id=layer.value,
        layer=layer,
        trust_level=trust_level,
        verdict=verdict,
        score=score if score is not None else (1.0 if verdict is Verdict.PASS else 0.0),
        details=details or {},
    )


def _graph() -> VerifierGraph:
    """A graph instance whose layers are unused here (we call ``aggregate`` directly)."""

    class _Unused:
        def verify(self, candidate: object, spec: object) -> VerifierResult:  # noqa: ARG002
            raise AssertionError("layer should not be invoked in an aggregate-only test")

    unused = _Unused()
    return VerifierGraph(
        weak=unused,
        executable=unused,
        answer_checker=unused,
        formal=unused,
        scientific=unused,
        meta=unused,
        is_aime=lambda spec: False,
        is_formal=lambda spec: False,
    )


# ===========================================================================
# Trust aggregation = highest PASSED layer (VERIFY-05 / T-02-22)
# ===========================================================================
def test_executable_pass_formal_fail_aggregates_to_trust_two() -> None:
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.FORMAL, Verdict.FAIL, 3),
    ]
    # OR so the aggregate is a PASS (some trust-bearing layer passed) — the trust
    # then reflects the highest PASSED layer, which is executable (2), NOT formal.
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.OR))

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2  # failing formal (3) does NOT inflate trust


def test_formal_pass_aggregates_to_trust_three() -> None:
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.FORMAL, Verdict.PASS, 3),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 3  # highest PASSED layer


def test_failing_higher_layer_never_raises_trust() -> None:
    # Only the weak layer passes (trust 1); the deterministic layer fails.
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.FAIL, 2),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.OR))

    # Weak is advisory and cannot vote through a failing deterministic layer.
    assert report.verdict is Verdict.FAIL
    assert report.trust_level == 0
    assert report.is_solve is False


# ===========================================================================
# AND composition
# ===========================================================================
def test_and_passes_only_when_all_trust_bearing_layers_pass() -> None:
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))
    assert report.verdict is Verdict.PASS


def test_and_fails_when_any_trust_bearing_layer_fails() -> None:
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.FAIL, 2),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))
    assert report.verdict is Verdict.FAIL
    assert report.trust_level == 0  # a non-PASS aggregate certifies nothing


def test_and_ignores_no_trust_stubs() -> None:
    # The scientific/meta stubs (trust 0, INCONCLUSIVE) must not block an AND pass.
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.SCIENTIFIC, Verdict.INCONCLUSIVE, 0),
        _result(VerifierLayer.META, Verdict.INCONCLUSIVE, 0),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))
    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2


def test_and_ignores_inapplicable_executable_when_formal_passes() -> None:
    # A formal problem should be certified by the formal layer; the executable
    # verifier abstains via domain-gated INCONCLUSIVE and must not block AND.
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(
            VerifierLayer.EXECUTABLE,
            Verdict.INCONCLUSIVE,
            2,
            details={"inapplicable": "non-code domain (FORMAL)"},
        ),
        _result(VerifierLayer.FORMAL, Verdict.PASS, 3),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 3
    assert report.is_solve is True


def test_and_ignores_inapplicable_formal_when_executable_passes() -> None:
    # A code problem should be certified by the executable layer; the formal
    # verifier abstains via domain-gated INCONCLUSIVE and must not block AND.
    results = [
        _result(VerifierLayer.WEAK, Verdict.PASS, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(
            VerifierLayer.FORMAL,
            Verdict.INCONCLUSIVE,
            3,
            details={"inapplicable": "non-formal domain"},
        ),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2
    assert report.is_solve is True


def test_and_weak_fail_does_not_block_applicable_formal_pass() -> None:
    # Weak is advisory: even a low-score FAIL cannot block an applicable
    # trust-bearing formal PASS from becoming the aggregate verdict.
    results = [
        _result(VerifierLayer.WEAK, Verdict.FAIL, 1),
        _result(
            VerifierLayer.EXECUTABLE,
            Verdict.INCONCLUSIVE,
            2,
            details={"inapplicable": "non-code domain (FORMAL)"},
        ),
        _result(VerifierLayer.FORMAL, Verdict.PASS, 3),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.AND))

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 3
    assert report.is_solve is True


# ===========================================================================
# OR composition
# ===========================================================================
def test_or_passes_when_any_trust_bearing_layer_passes() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.FAIL, 2),
        _result(VerifierLayer.FORMAL, Verdict.PASS, 3),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.OR))
    assert report.verdict is Verdict.PASS
    assert report.trust_level == 3


def test_or_fails_when_every_trust_bearing_layer_fails() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.FAIL, 2),
        _result(VerifierLayer.FORMAL, Verdict.FAIL, 3),
    ]
    report = _graph().aggregate(results, VerifierGraphConfig(composition=VerifierComposition.OR))
    assert report.verdict is Verdict.FAIL


# ===========================================================================
# WEIGHTED composition
# ===========================================================================
def test_weighted_passes_above_threshold() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.FORMAL, Verdict.FAIL, 3),
    ]
    # executable weight 0.7 (pass) vs formal 0.3 (fail) → pass-mass 0.7 ≥ 0.5.
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"executable": 0.7, "formal": 0.3, "threshold": 0.5},
    )
    report = _graph().aggregate(results, config)
    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2  # still the highest PASSED layer


def test_weighted_fails_below_threshold() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.FORMAL, Verdict.FAIL, 3),
    ]
    # executable weight 0.3 (pass) vs formal 0.7 (fail) → pass-mass 0.3 < 0.5.
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"executable": 0.3, "formal": 0.7, "threshold": 0.5},
    )
    report = _graph().aggregate(results, config)
    assert report.verdict is Verdict.FAIL


def test_weighted_uses_default_threshold_when_unspecified() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.FORMAL, Verdict.PASS, 3),
    ]
    # No threshold key and equal default weights → pass-mass 1.0 ≥ 0.5 default.
    config = VerifierGraphConfig(composition=VerifierComposition.WEIGHTED, weights={})
    report = _graph().aggregate(results, config)
    assert report.verdict is Verdict.PASS
    assert report.trust_level == 3


def test_weighted_excludes_inapplicable_abstentions_from_denominator() -> None:
    results = [
        _result(VerifierLayer.WEAK, Verdict.FAIL, 1),
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(
            VerifierLayer.FORMAL,
            Verdict.INCONCLUSIVE,
            3,
            details={"inapplicable": "non-formal domain"},
        ),
    ]
    # If the inapplicable formal abstention is counted in the denominator, this is
    # 0.4 / (0.4 + 0.6) < 0.5 and FAILs. If it abstains, executable is 0.4 / 0.4.
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"executable": 0.4, "formal": 0.6, "threshold": 0.5},
    )
    report = _graph().aggregate(results, config)

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_weighted_rejects_out_of_range_threshold(threshold: float) -> None:
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"threshold": threshold},
    )

    with pytest.raises(VerifierGraphError, match="threshold"):
        _graph().aggregate([_result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2)], config)


def test_weighted_all_failing_voters_cannot_pass() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.FAIL, 2),
        _result(VerifierLayer.FORMAL, Verdict.FAIL, 3),
    ]
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"executable": 0.5, "formal": 0.5, "threshold": 0.0},
    )

    report = _graph().aggregate(results, config)

    assert report.verdict is Verdict.FAIL
    assert report.trust_level == 0


# ===========================================================================
# Determinism + fail-loud config (XCUT-04)
# ===========================================================================
def test_aggregation_is_deterministic() -> None:
    results = [
        _result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2),
        _result(VerifierLayer.FORMAL, Verdict.FAIL, 3),
    ]
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"executable": 0.6, "formal": 0.4},
    )
    first = _graph().aggregate(results, config)
    second = _graph().aggregate(results, config)
    assert (first.verdict, first.trust_level) == (second.verdict, second.trust_level)


def test_negative_weight_fails_loud() -> None:
    config = VerifierGraphConfig(
        composition=VerifierComposition.WEIGHTED,
        weights={"executable": -1.0},
    )
    with pytest.raises(VerifierGraphError):
        _graph().aggregate([_result(VerifierLayer.EXECUTABLE, Verdict.PASS, 2)], config)


def test_empty_trust_bearing_results_are_inconclusive() -> None:
    # Only no-trust stubs ran → no trust-bearing vote → INCONCLUSIVE, not a pass.
    results = [_result(VerifierLayer.SCIENTIFIC, Verdict.INCONCLUSIVE, 0)]
    report = _graph().aggregate(results, VerifierGraphConfig())
    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.trust_level == 0


def test_default_composition_is_and() -> None:
    # The frozen VerifierGraphConfig defaults composition to AND (D-13).
    assert VerifierGraphConfig().composition is VerifierComposition.AND


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
