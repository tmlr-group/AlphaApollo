"""The ``VerifierGraph`` — the cheap→expensive truth-oracle composition core.

This is the cross-module truth oracle everything downstream trusts (VERIFY-01 /
VERIFY-05 / D-10). It composes the per-layer verifiers (``weak`` → ``executable``
→ ``scientific`` → ``formal`` → ``meta``) built in plans 02-04/02-05 into a single
ordered judgement over a candidate solution + its ``ProblemSpec``:

  - **Fixed cheap→expensive order** (VERIFY-01). The layers run in the frozen order
    ``WEAK → EXECUTABLE → SCIENTIFIC → FORMAL → META`` — the weak (advisory) layer
    always runs first, the expensive (formal / scientific / meta) layers run last.
    Budget discipline: a single candidate runs ≤ (weak + executable + formal) = 3
    trust-bearing verifier calls, well within the standard-B ≤8 cap (RESEARCH A6).
  - **Non-repairable-fail short-circuit** (VERIFY-01 / D-10). On a NON-repairable
    fail at an early layer (an unparseable proof / a crashing or malformed input —
    a fail with NO concrete actionable failing case), the graph STOPS before
    invoking the expensive formal/scientific/meta layers. Running an expensive Lean
    compile on a doomed attempt is both a correctness waste and a budget burn.
  - **Repairable fail is flagged, not retried** (D-10). A REPAIRABLE fail (one
    carrying a concrete actionable failing case in ``details`` — e.g. a specific
    failing pytest case) is FLAGGED in the aggregate ``details`` for Phase 3 to act
    on, but Phase 2 does NOT retry and does NOT short-circuit on it: the remaining
    layers still run so the full per-layer picture is recorded.
  - **success_criteria routing** (Pattern 4 / D-13). The deterministic executable
    layer is chosen by ``ProblemSpec``: ``domain == MATH`` + ``final_answer == N``
    routes to the ``AnswerChecker`` (trust 2); ``domain == FORMAL`` +
    ``lean4 ... compiles`` routes to the formal layer (trust 3).
  - **Trust aggregation + AND/OR/weighted composition** (VERIFY-05 / D-10). The
    aggregate ``trust_level`` is the highest trust among PASSED layers (a failing
    higher layer never inflates trust); the AND/OR/WEIGHTED composition mode is read
    from the frozen ``VerifierGraphConfig`` (composition + weights ONLY — no field
    is ever added to the contract). See :class:`VerifierGraph.aggregate`.

Every per-layer ``VerifierResult`` is collected unchanged so Phase-3 ``emit()`` can
map it to ``VerifierPassed/Failed/ClaimVerified`` without reshaping (HLD §5.8) — but
Phase 2 does NOT emit lifecycle events here. The layer verifiers are injected
dependencies so tests drive fast recording fakes (no GPU / Docker / Ray).

Conventions (CONVENTIONS.md): ``from __future__ import annotations`` first; stdlib
-> ``alphaapollo.*`` import groups; ``%``-style lazy logger args; custom exceptions
end in ``Error``; fail-loud on bad config; no field added to the frozen schema.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from alphaapollo.schema.enums import Verdict, VerifierComposition, VerifierLayer
from alphaapollo.schema.models import ProblemSpec, VerifierGraphConfig, VerifierResult
from alphaapollo.verifiers.base import Verifier

logger = logging.getLogger(__name__)

# The frozen cheap→expensive ordering (RESEARCH.md System Architecture / D-10).
# Layers at or before EXECUTABLE are "cheap"; SCIENTIFIC/FORMAL/META are "expensive"
# and must NOT run after a non-repairable early fail (VERIFY-01).
_LAYER_ORDER: tuple[VerifierLayer, ...] = (
    VerifierLayer.WEAK,
    VerifierLayer.EXECUTABLE,
    VerifierLayer.SCIENTIFIC,
    VerifierLayer.FORMAL,
    VerifierLayer.META,
)

# The expensive layers a non-repairable early fail short-circuits BEFORE (VERIFY-01).
_EXPENSIVE_LAYERS: frozenset[VerifierLayer] = frozenset(
    {VerifierLayer.SCIENTIFIC, VerifierLayer.FORMAL, VerifierLayer.META}
)

# The keys in a fail's ``details`` that mark a REPAIRABLE fail — a concrete,
# actionable failing case the revise step can act on. A fail WITHOUT any of these
# (an unparseable proof / a crashing input / a format-invalid AnswerChecker FAIL) is
# NON-repairable and short-circuits (D-10).
#
# Post-D-17 the repairable-on-FAIL surface is:
#   - ``failing_test``        — the ExecutableVerifier's concrete failing pytest case.
#   - ``weak_step_feedback``  — the weak LLM step-judge's structured "which step is
#                               wrong" feedback (D-17c). This routes a WEAK FAIL into
#                               ``repairable_failures`` so it drives revise — WITHOUT
#                               letting weak short-circuit (the WEAK short-circuit
#                               EXEMPTION below) or vote/raise trust (``_aggregate_voters``
#                               filters trust < 2). FP≈0 invariants are unchanged.
#   - ``extracted``           — RETAINED as a documented HARMLESS **DEAD** key. After
#                               D-17a the format-only AnswerChecker emits ``extracted``
#                               ONLY on a PASS (``{"extracted": N, "format_valid": True}``)
#                               and emits ``{"format_valid": False, "error": ...}`` (NO
#                               ``extracted``) on a FAIL. Since ``_is_repairable_fail``
#                               returns early on any non-FAIL verdict, an AnswerChecker
#                               PASS is NEVER routed through the repairable gate — so
#                               ``extracted`` can never make a real result repairable; it
#                               is INERT. It is kept (NOT deleted) so that a FUTURE stray
#                               ``extracted`` key landing on some OTHER layer's FAIL
#                               cannot SILENTLY become repairable without a reviewer first
#                               reading this note. (A reviewer MAY instead delete it; the
#                               chosen disposition is KEEP-AS-DOCUMENTED-DEAD — D-17 / T-03-08-06.)
_REPAIRABLE_DETAIL_KEYS: frozenset[str] = frozenset(
    {"failing_test", "weak_step_feedback", "extracted"}
)

# The trust floor a candidate must reach to count as a verified solve (D-07/D-11):
# trust >= 2 from a deterministic layer. A weak (trust-1) pass alone never reaches it.
# PUBLIC single source of truth (WR-04): downstream modules (program_graph,
# reasoning.loop) import this PUBLIC constant so a refactor here can never silently
# diverge a private copy. ``_SOLVE_TRUST_BAR`` is retained as a backward-compatible
# alias.
SOLVE_TRUST_BAR = 2
_SOLVE_TRUST_BAR = SOLVE_TRUST_BAR  # backward-compatible private alias


class VerifierGraphError(Exception):
    """Raised on a malformed VerifierGraph configuration (fail-loud, not silent)."""


@dataclass
class VerifierGraphReport:
    """The aggregate outcome of a full ``VerifierGraph.verify`` run.

    Holds BOTH the per-layer results (for Phase-3 ``emit()`` to map to
    ``VerifierPassed/Failed/ClaimVerified`` without reshaping, §5.8) and the
    composed aggregate (``verdict`` / ``trust_level`` per the
    ``VerifierGraphConfig`` composition mode). ``short_circuited`` records whether a
    non-repairable early fail skipped the expensive layers, and
    ``repairable_failures`` carries the concrete failing cases flagged for Phase 3
    (Phase 2 records them only — it never retries).

    This is a plain dataclass (NOT a frozen schema model) — it is an in-process
    aggregate, not a §3 bus contract, so it adds no field to ``VerifierResult`` /
    ``VerifierGraphConfig``.
    """

    verdict: Verdict
    trust_level: int
    results: list[VerifierResult] = field(default_factory=list)
    short_circuited: bool = False
    repairable_failures: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def is_solve(self) -> bool:
        """True iff the run is a verified solve: PASS at trust >= 2 (D-07/D-11).

        A weak (trust-1) pass alone can NEVER reach this bar regardless of the
        composition mode — the structural FP=0 protection (threat T-02-12/T-02-25).
        """
        return self.verdict is Verdict.PASS and self.trust_level >= _SOLVE_TRUST_BAR


def _is_repairable_fail(result: VerifierResult) -> bool:
    """True iff a FAIL carries a concrete actionable failing case (D-10 / D-17c).

    A repairable fail (a specific failing pytest case ``failing_test``, or the weak
    LLM step-judge's ``weak_step_feedback``) is flagged for revise but does NOT
    short-circuit. A fail with no such detail (an unparseable proof / a crashing
    input / a format-invalid AnswerChecker FAIL carrying no ``extracted``) is
    NON-repairable and DOES short-circuit before the expensive layers (VERIFY-01).
    The early ``verdict is not FAIL`` return is what keeps the documented dead
    ``extracted`` key inert (it only ever appears on a PASS — see
    ``_REPAIRABLE_DETAIL_KEYS``).
    """
    if result.verdict is not Verdict.FAIL:
        return False
    return any(key in result.details for key in _REPAIRABLE_DETAIL_KEYS)


class VerifierGraph:
    """Cheap→expensive verifier composition with short-circuit + trust aggregation.

    Construct with the per-layer verifiers as injected dependencies (so tests pass
    fast recording fakes — no GPU/Docker/Ray). The graph routes the deterministic
    layer by ``ProblemSpec`` (Pattern 4): an AIME spec is judged by ``answer_checker``
    in the executable slot; a miniF2F spec by the formal layer.

    ``verify(candidate, spec)`` runs the layers in the frozen order
    ``weak → executable → scientific → formal → meta``, short-circuits before the
    expensive layers on a non-repairable early fail (VERIFY-01), flags repairable
    fails for Phase 3 (no retry), and returns a :class:`VerifierGraphReport` whose
    aggregate ``trust_level`` is the highest PASSED layer composed per the frozen
    ``VerifierGraphConfig`` (VERIFY-05).
    """

    def __init__(
        self,
        *,
        weak: Verifier,
        executable: Verifier,
        answer_checker: Verifier,
        formal: Verifier,
        scientific: Verifier,
        meta: Verifier,
        is_aime: Any | None = None,
        is_formal: Any | None = None,
    ) -> None:
        self._weak = weak
        self._executable = executable
        self._answer_checker = answer_checker
        self._formal = formal
        self._scientific = scientific
        self._meta = meta
        # Routers are injected so the graph stays import-light and testable; they
        # default to the production Pattern-4 predicates.
        if is_aime is None:
            from alphaapollo.verifiers.executable import is_aime_answer_problem

            is_aime = is_aime_answer_problem
        if is_formal is None:
            from alphaapollo.verifiers.formal import is_formal_problem

            is_formal = is_formal_problem
        self._is_aime = is_aime
        self._is_formal = is_formal

    # -----------------------------------------------------------------------
    # Routing (Pattern 4 / D-13)
    # -----------------------------------------------------------------------
    def _executable_layer(self, spec: ProblemSpec) -> Verifier:
        """Pick the executable-slot verifier for ``spec`` (AnswerChecker for AIME).

        Domain-gating lives IN the trust-bearing verifiers (each votes INCONCLUSIVE
        for a spec outside its domain), so the fixed weak→…→meta ordering still runs
        ALL layers (D-05 stubs + inapplicable layers simply do not vote).
        """
        if self._is_aime(spec):
            return self._answer_checker
        return self._executable

    def _layer_verifier(self, layer: VerifierLayer, spec: ProblemSpec) -> Verifier:
        """Map an ordered layer to its (possibly routed) concrete verifier."""
        if layer is VerifierLayer.WEAK:
            return self._weak
        if layer is VerifierLayer.EXECUTABLE:
            return self._executable_layer(spec)
        if layer is VerifierLayer.SCIENTIFIC:
            return self._scientific
        if layer is VerifierLayer.FORMAL:
            return self._formal
        if layer is VerifierLayer.META:
            return self._meta
        raise VerifierGraphError(f"unknown verifier layer: {layer!r}")

    # -----------------------------------------------------------------------
    # The ordered run with short-circuit (VERIFY-01 / D-10)
    # -----------------------------------------------------------------------
    def verify(
        self,
        candidate: Any,
        spec: ProblemSpec,
        config: VerifierGraphConfig | None = None,
    ) -> VerifierGraphReport:
        """Run the layers cheap→expensive and return the composed aggregate.

        Args:
            candidate: The candidate solution (free-text / code+test / Lean proof —
                the routed layer interprets it).
            spec: The frozen ``ProblemSpec`` used for routing.
            config: The composition config; defaults to ``spec.verifier_config``
                (itself defaulting to ``AND`` per the frozen schema).

        Returns:
            A :class:`VerifierGraphReport` carrying the per-layer ``VerifierResult``
            list (shaped for Phase-3 ``emit()``, §5.8), the composed aggregate
            verdict + trust_level (VERIFY-05), the short-circuit flag, and any
            repairable failures flagged for Phase 3 (no retry — D-10).
        """
        if config is None:
            config = spec.verifier_config
        self._validate_config(config)

        results: list[VerifierResult] = []
        repairable_failures: list[dict[str, Any]] = []
        short_circuited = False

        for layer in _LAYER_ORDER:
            # VERIFY-01: a prior non-repairable fail must stop the graph BEFORE the
            # expensive layers are even constructed/invoked (assert-able by a
            # never-called fake formal layer).
            if short_circuited and layer in _EXPENSIVE_LAYERS:
                logger.debug("VerifierGraph short-circuited before %s", layer.value)
                break

            verifier = self._layer_verifier(layer, spec)
            result = verifier.verify(candidate, spec)
            results.append(result)

            if result.verdict is Verdict.FAIL:
                if _is_repairable_fail(result):
                    # Repairable: flag the concrete actionable case for revise, keep
                    # running the remaining layers (Phase 2 does NOT retry — D-10).
                    # Post-D-17c this path ALSO covers a WEAK FAIL carrying the LLM
                    # step-judge's ``weak_step_feedback`` — it is routed into
                    # ``repairable_failures`` so it drives revise, while the WEAK
                    # short-circuit EXEMPTION below still guarantees weak can never
                    # block the deterministic layers (and ``_aggregate_voters`` keeps
                    # it from voting/raising trust). Weak neither certifies nor blocks.
                    repairable_failures.append(
                        {"layer": layer.value, "details": dict(result.details)}
                    )
                    logger.debug(
                        "VerifierGraph flagged repairable fail at %s (no retry)",
                        layer.value,
                    )
                elif layer is not VerifierLayer.WEAK:
                    # Non-repairable: short-circuit before the expensive layers.
                    # The advisory WEAK layer is EXEMPT: an advisory weak FAIL (a low
                    # judge verdict with no actionable step feedback) is not a
                    # structural/unparseable failure and must never block the
                    # trust-bearing layers (D-07 — weak can neither certify nor
                    # block; symmetric to "weak alone can never certify a solve").
                    short_circuited = True
                    logger.debug(
                        "VerifierGraph non-repairable fail at %s → short-circuit",
                        layer.value,
                    )

        report = self.aggregate(results, config)
        report.short_circuited = short_circuited
        report.repairable_failures = repairable_failures
        report.details = {
            "short_circuited": short_circuited,
            "repairable_failures": repairable_failures,
            "composition": config.composition.value,
        }
        return report

    # -----------------------------------------------------------------------
    # Trust aggregation + AND/OR/weighted composition (VERIFY-05 / D-10)
    # -----------------------------------------------------------------------
    def aggregate(
        self,
        results: list[VerifierResult],
        config: VerifierGraphConfig,
    ) -> VerifierGraphReport:
        """Compose per-layer results into the aggregate verdict + trust (VERIFY-05).

        ``trust_level`` is ALWAYS the highest trust among PASSED layers (a failing
        higher layer never raises trust — threat T-02-22). The aggregate ``verdict``
        is driven by ``config.composition`` (read from the frozen
        ``VerifierGraphConfig`` — composition + weights ONLY):

          - ``AND``: PASS iff every applicable deterministic voting layer that ran
            passed AND at least one such layer ran.
          - ``OR``: PASS iff any applicable deterministic voting layer passed.
          - ``WEIGHTED``: PASS iff the weighted sum of per-layer scores (weighted by
            ``config.weights`` keyed by layer name) reaches the threshold
            (``weights["threshold"]`` if given, else 0.5 of the weighted mass).

        The aggregation is PURE and DETERMINISTIC (XCUT-04): same results + config →
        same aggregate, no I/O, no ordering dependence beyond the fixed layer order.
        """
        self._validate_config(config)

        # Trust = highest trust among PASSED layers ONLY (VERIFY-05 / T-02-22).
        passed = [r for r in results if r.verdict is Verdict.PASS]
        trust_level = max((r.trust_level for r in passed), default=0)

        composition = config.composition
        if composition is VerifierComposition.AND:
            verdict = self._aggregate_and(results)
        elif composition is VerifierComposition.OR:
            verdict = self._aggregate_or(results)
        elif composition is VerifierComposition.WEIGHTED:
            verdict = self._aggregate_weighted(results, config.weights)
        else:  # pragma: no cover - guarded by _validate_config
            raise VerifierGraphError(f"unknown composition: {composition!r}")

        # A non-PASS aggregate contributes no trust (only a PASS certifies). When the
        # aggregate verdict is not PASS, the trust_level still reports the highest
        # passed *layer* for diagnostics, but is_solve gates on PASS so it cannot
        # certify (T-02-22/T-02-25).
        return VerifierGraphReport(
            verdict=verdict,
            trust_level=trust_level if verdict is Verdict.PASS else 0,
            results=list(results),
        )

    @staticmethod
    def _is_inapplicable_abstention(result: VerifierResult) -> bool:
        """True iff a domain-gated verifier explicitly abstained outside its domain."""
        return result.verdict is Verdict.INCONCLUSIVE and "inapplicable" in result.details

    @classmethod
    def _aggregate_voters(cls, results: list[VerifierResult]) -> list[VerifierResult]:
        """Applicable deterministic results that participate in aggregate voting.

        ``WEAK`` is advisory (trust 1) and never votes in aggregate PASS/FAIL.
        Domain-gated trust-bearing verifiers return ``INCONCLUSIVE`` with an
        ``inapplicable`` detail outside their domain; those are abstentions, not
        FAILs, and must not count in AND/OR/weighted composition.
        """
        return [
            r
            for r in results
            if r.layer is not VerifierLayer.WEAK
            and r.trust_level >= _SOLVE_TRUST_BAR
            and not cls._is_inapplicable_abstention(r)
        ]

    @classmethod
    def _aggregate_and(cls, results: list[VerifierResult]) -> Verdict:
        """AND: PASS iff every aggregate voting layer that ran passed (and ≥1 ran)."""
        voters = cls._aggregate_voters(results)
        if not voters:
            return Verdict.INCONCLUSIVE
        if all(r.verdict is Verdict.PASS for r in voters):
            return Verdict.PASS
        return Verdict.FAIL

    @classmethod
    def _aggregate_or(cls, results: list[VerifierResult]) -> Verdict:
        """OR: PASS iff any aggregate voting layer passed."""
        voters = cls._aggregate_voters(results)
        if not voters:
            return Verdict.INCONCLUSIVE
        if any(r.verdict is Verdict.PASS for r in voters):
            return Verdict.PASS
        # No pass; a definite fail if every aggregate voting layer failed, else
        # inconclusive (e.g. only inconclusive results).
        if all(r.verdict is Verdict.FAIL for r in voters):
            return Verdict.FAIL
        return Verdict.INCONCLUSIVE

    @classmethod
    def _aggregate_weighted(
        cls,
        results: list[VerifierResult],
        weights: dict[str, float],
    ) -> Verdict:
        """WEIGHTED: PASS iff the weighted pass-mass reaches the threshold.

        Each aggregate voting layer contributes ``weight[layer] * (1.0 if PASS else
        0.0)``; advisory weak results and inapplicable domain-gated abstentions do
        not count in the denominator. The aggregate PASSes iff the accumulated
        pass-mass divided by the total weight mass of voting layers reaches the
        threshold (``weights["threshold"]`` if provided, else 0.5). Deterministic
        and pure.
        """
        voters = cls._aggregate_voters(results)
        if not voters:
            return Verdict.INCONCLUSIVE

        threshold = float(weights.get("threshold", 0.5))
        total_mass = 0.0
        pass_mass = 0.0
        for r in voters:
            weight = float(weights.get(r.layer.value, 1.0))
            total_mass += weight
            if r.verdict is Verdict.PASS:
                pass_mass += weight

        if total_mass <= 0.0:
            return Verdict.INCONCLUSIVE
        if pass_mass <= 0.0:
            return Verdict.FAIL
        return Verdict.PASS if (pass_mass / total_mass) >= threshold else Verdict.FAIL

    @staticmethod
    def _validate_config(config: VerifierGraphConfig) -> None:
        """Fail loud on a malformed config (bad threshold / weight)."""
        if not isinstance(config, VerifierGraphConfig):
            raise VerifierGraphError(
                f"config must be a VerifierGraphConfig, got {type(config)!r}"
            )
        for key, value in config.weights.items():
            fvalue = float(value)
            if fvalue != fvalue or fvalue in (float("inf"), float("-inf")):
                raise VerifierGraphError(f"non-finite weight for {key!r}: {value!r}")
            if key == "threshold":
                if not 0.0 <= fvalue <= 1.0:
                    raise VerifierGraphError(
                        f"threshold must be in [0.0, 1.0], got {value!r}"
                    )
                continue
            if fvalue < 0.0:
                raise VerifierGraphError(f"negative weight for {key!r}: {value!r}")


__all__ = [
    "VerifierGraph",
    "VerifierGraphReport",
    "VerifierGraphError",
    "SOLVE_TRUST_BAR",
]
