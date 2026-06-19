"""The TRACK-01 headline ledger + the STATISTICAL XCUT-06 non-regression gate +
the eval-layer GT oracle + the AIME revise-vs-pass@1 harness (03-07 Task 1).

This module is the north-star number's home: the FIRST tracked verified solve rate
@ fixed budget B, committed in-repo so the cross-phase non-regression gate is a real
code-level check (D-10). Four surfaces:

  - ``append_row(row)`` — append one validated metrics row to the committed
    ``HEADLINE.json`` (the XCUT-06 source of truth, D-10). The row has EXACTLY the 10
    top-level keys ``{phase, model_id, slice, B, solve_rate, pass@1_baseline, fp_rate,
    improvement_rate, date, trajectory_refs}`` — ``improvement_rate`` is now a REQUIRED
    key (D-18b). A missing/extra key fails loud (``HeadlineError``). NOTE this is a
    committed metrics FILE, NOT a frozen Pydantic §3 bus contract — it adds NO
    frozen-schema field (XCUT-03).

  - ``check_non_regression(*, slice)`` — the STATISTICAL XCUT-06 gate (D-18a). It is
    NOT a strict point ``current >= previous`` check. AIME's 30-problem binary solve
    rate has 1/30 ≈ 3.3% granularity + vLLM batch non-determinism, so a strict gate
    fires false regressions on noise. The gate returns ``True`` iff Δsolve_rate vs the
    immediately-prior phase is NOT a statistically significant regression — a paired
    McNemar test on the same problem set when per-problem solve vectors are recorded,
    else a bootstrap CI on Δsolve_rate. It raises ``HeadlineRegressionError`` ONLY on a
    statistically significant drop. Solve_rate stays the tracked north-star number per
    slice; ONLY the pass/fail RULE is statistical (D-18a). The stats are stdlib
    (``statistics`` + a hand-rolled bootstrap) — NO new package install (threat
    T-03-07-SC).

  - ``score_aime(*, extracted, gold)`` — the eval-layer GT oracle (D-16): the ONLY
    place ground truth is read for a correctness decision. It exact-matches the model's
    EXTRACTED answer against the AIME gold integer. The verifier NEVER sees ``gold``;
    correctness provenance is this eval-layer oracle (D-15/D-16). The extracted answer
    is produced by the per-benchmark ``</think>``-robust ``AimeBoxedStrategy`` (D-19b),
    so a thinking-block scratch answer is never scored.

  - ``run_aime_harness(*, build_loop, problems, ...)`` — drive the injected revise loop
    over AIME and return ``{solve_rate, pass@1_baseline, fp_rate, per_problem_solve}``.
    ``solve_rate`` is computed by the GT ORACLE over the model's EXTRACTED answers, NOT
    by reading the verifier verdict (D-16). For AIME, revise can only repair *format*
    (D-16) — solve_rate is reported WITHOUT attributing a revise-driven correctness
    gain; the revise-beats-pass@1 correctness claim lives on the executable (Python +
    pytest) line, and when acc is saturated/noisy the D-18b ``improvement_rate``
    (improvement.py) is the primary evidence the revise loop adds value.

Conventions: ``from __future__ import annotations`` first; stdlib (``json``,
``datetime``, ``pathlib``, ``statistics``, ``random``) + ``alphaapollo`` only; NO verl
import (XCUT-02); custom exceptions end in ``Error``; fail-loud on bad config.
"""

from __future__ import annotations

import json
import logging
import pathlib
import random
from typing import Any, Callable, Iterable

from alphaapollo.reasoning.loop import AimeBoxedStrategy, AnswerExtractStrategy

logger = logging.getLogger(__name__)

# The committed in-repo ledger (NOT under .planning/ which is gitignored, so XCUT-06
# is a real code gate). Lives next to this module (D-10/T-03-07-05).
LEDGER_PATH = pathlib.Path(__file__).resolve().parent / "HEADLINE.json"

# The EXACT 10 top-level keys a ledger row must carry (D-10 + D-18b improvement_rate).
# A row with a missing OR extra key fails loud (T-03-07-01: a forged/inflated row).
_ROW_KEYS = frozenset(
    {
        "phase",
        "model_id",
        "slice",
        "B",
        "solve_rate",
        "pass@1_baseline",
        "fp_rate",
        "improvement_rate",
        "date",
        "trajectory_refs",
    }
)

# Bootstrap resamples for the fallback Δsolve_rate CI (deterministic seed below).
_BOOTSTRAP_RESAMPLES = 2000
_BOOTSTRAP_SEED = 0xA11A  # fixed seed → deterministic gate decision (XCUT-04).


class HeadlineError(Exception):
    """Raised on a malformed ledger row / file (fail-loud, never a silent mis-record)."""


class HeadlineRegressionError(Exception):
    """Raised by ``check_non_regression`` ONLY on a statistically significant drop."""


# ===========================================================================
# append_row — the committed ledger writer (D-10/D-18b)
# ===========================================================================
def append_row(row: dict[str, Any], *, ledger_path: pathlib.Path = LEDGER_PATH) -> None:
    """Append one validated metrics ``row`` to the committed ledger (D-10/D-18b).

    ``row`` MUST carry EXACTLY the 10 keys in ``_ROW_KEYS`` (``improvement_rate`` is now
    REQUIRED, D-18b) — a missing or extra key raises ``HeadlineError`` (fail-loud, so a
    forged/inflated row cannot slip past, T-03-07-01). The ledger is loaded, the row
    appended, and written back with ``json.dump(..., indent=2, ensure_ascii=False,
    default=str)`` (mirroring api_generation.py's metrics-dump shape). NO frozen-schema
    field is added — this is a committed metrics FILE, not a §3 bus contract (XCUT-03).
    """
    if not isinstance(row, dict):
        raise HeadlineError(f"row must be a dict, got {type(row).__name__}")
    keys = set(row.keys())
    missing = _ROW_KEYS - keys
    extra = keys - _ROW_KEYS
    if missing or extra:
        raise HeadlineError(
            f"ledger row must carry EXACTLY {sorted(_ROW_KEYS)}; "
            f"missing={sorted(missing)} extra={sorted(extra)}"
        )

    ledger = _load_ledger(ledger_path)
    ledger["rows"].append(dict(row))
    path = pathlib.Path(ledger_path)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=2, ensure_ascii=False, default=str)
        fh.write("\n")
    logger.debug("HEADLINE: appended row phase=%s slice=%s", row.get("phase"), row.get("slice"))


def _load_ledger(ledger_path: pathlib.Path) -> dict[str, Any]:
    """Load the ledger JSON (``{"rows": [...]}``), fail-loud on a malformed file."""
    path = pathlib.Path(ledger_path)
    if not path.exists():
        return {"rows": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HeadlineError(f"malformed ledger JSON at {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise HeadlineError(f"ledger at {path} must be an object with a 'rows' array")
    return data


# ===========================================================================
# check_non_regression — the STATISTICAL XCUT-06 gate (D-18a)
# ===========================================================================
def check_non_regression(
    *,
    slice: str,  # noqa: A002 - the ledger's "slice" column name is intentional
    ledger_path: pathlib.Path = LEDGER_PATH,
    alpha: float = 0.05,
) -> bool:
    """The STATISTICAL XCUT-06 non-regression gate (D-18a) — NOT a strict point gate.

    Reads all rows for ``slice`` ordered by phase and compares the latest row's
    solve_rate against the immediately-prior phase's. The gate is STATISTICAL:

      - When both rows carry a per-problem solve vector (under
        ``trajectory_refs["per_problem_solve"]``) over the same problem set, run a
        paired McNemar test on the two vectors. A regression is significant iff the
        McNemar two-sided p-value is below ``alpha`` AND the direction is a DROP
        (more problems regressed than improved).
      - Else fall back to a bootstrap CI on Δsolve_rate (resample the pooled per-phase
        solve counts). A regression is significant iff the CI on Δsolve_rate lies
        entirely below 0 at ``alpha``.

    Returns ``True`` (no significant regression) otherwise — a single 1/30-granularity
    noise wobble (one problem flipping) is within noise and does NOT raise. A single
    tracked row (no prior phase) trivially passes (it establishes the floor). Raises
    ``HeadlineRegressionError`` ONLY on a statistically significant drop. Solve_rate
    stays the tracked north-star number; ONLY the pass/fail RULE is statistical.
    """
    ledger = _load_ledger(ledger_path)
    rows = [r for r in ledger["rows"] if r.get("slice") == slice]
    rows.sort(key=lambda r: str(r.get("phase")))
    if len(rows) < 2:
        return True  # first tracked row establishes the floor (passes trivially).

    prev_row, cur_row = rows[-2], rows[-1]
    prev_vec = _solve_vector(prev_row)
    cur_vec = _solve_vector(cur_row)

    if prev_vec is not None and cur_vec is not None and len(prev_vec) == len(cur_vec):
        significant = _mcnemar_significant_drop(prev_vec, cur_vec, alpha=alpha)
        method = "mcnemar"
    else:
        significant = _bootstrap_significant_drop(prev_row, cur_row, alpha=alpha)
        method = "bootstrap"

    if significant:
        raise HeadlineRegressionError(
            f"slice={slice!r}: solve_rate dropped from {prev_row.get('solve_rate')} "
            f"to {cur_row.get('solve_rate')} — a STATISTICALLY SIGNIFICANT regression "
            f"({method}, alpha={alpha}). XCUT-06 non-regression gate failed (D-18a)."
        )
    logger.debug(
        "XCUT-06 gate PASS (%s): %s -> %s within noise",
        method,
        prev_row.get("solve_rate"),
        cur_row.get("solve_rate"),
    )
    return True


def _solve_vector(row: dict[str, Any]) -> list[bool] | None:
    """Pull the per-problem boolean solve vector from a row, or ``None`` if absent."""
    refs = row.get("trajectory_refs")
    if isinstance(refs, dict):
        vec = refs.get("per_problem_solve")
        if isinstance(vec, list):
            return [bool(v) for v in vec]
    return None


def _mcnemar_significant_drop(
    prev_vec: list[bool], cur_vec: list[bool], *, alpha: float
) -> bool:
    """Paired McNemar test on the same problem set — significant DROP only (D-18a).

    ``b`` = # problems solved before but NOT now (regressed); ``c`` = # solved now but
    not before (improved). McNemar's statistic uses the discordant pairs ``(b, c)``.
    We only treat a DROP as a regression: if ``b <= c`` the change is not a net
    regression, so return ``False`` regardless of significance. With small discordant
    counts we use the exact binomial two-sided p-value (no SciPy — stdlib only).
    """
    b = sum(1 for p, c in zip(prev_vec, cur_vec) if p and not c)  # solved->unsolved
    c = sum(1 for p, c in zip(prev_vec, cur_vec) if c and not p)  # unsolved->solved
    if b <= c:
        return False  # net improvement or tie — never a regression.
    n = b + c
    if n == 0:
        return False
    # Exact two-sided binomial p-value under H0: each discordant pair is 50/50.
    p_value = _binomial_two_sided_p(min(b, c), n)
    return p_value < alpha


def _binomial_two_sided_p(k: int, n: int, p: float = 0.5) -> float:
    """Exact two-sided binomial p-value for ``k`` successes in ``n`` (stdlib math)."""
    from math import comb

    def pmf(i: int) -> float:
        return comb(n, i) * (p**i) * ((1 - p) ** (n - i))

    observed = pmf(k)
    # Two-sided: sum the probability of every outcome at most as likely as observed.
    tail = sum(pmf(i) for i in range(n + 1) if pmf(i) <= observed + 1e-12)
    return min(1.0, tail)


def _bootstrap_significant_drop(
    prev_row: dict[str, Any], cur_row: dict[str, Any], *, alpha: float
) -> bool:
    """Bootstrap CI on Δsolve_rate when no paired vectors are available (D-18a).

    Reconstruct per-phase Bernoulli solve samples from each row's solve_rate (and a
    per-problem vector when present), resample both with replacement, and build a
    two-sided CI on Δ = cur_rate - prev_rate. A regression is significant iff the
    entire CI lies below 0. Deterministic via a fixed seed (XCUT-04).
    """
    prev_samples = _bernoulli_samples(prev_row)
    cur_samples = _bernoulli_samples(cur_row)
    if not prev_samples or not cur_samples:
        # No reconstructable samples — fall back to a conservative point comparison
        # with a 1/30 granularity tolerance so a single-problem wobble never fires.
        tol = 1.0 / 30.0
        delta = float(cur_row.get("solve_rate", 0.0)) - float(prev_row.get("solve_rate", 0.0))
        return delta < -tol

    rng = random.Random(_BOOTSTRAP_SEED)
    deltas: list[float] = []
    for _ in range(_BOOTSTRAP_RESAMPLES):
        prev_mean = _resample_mean(prev_samples, rng)
        cur_mean = _resample_mean(cur_samples, rng)
        deltas.append(cur_mean - prev_mean)
    deltas.sort()
    lo_idx = int((alpha / 2.0) * len(deltas))
    hi_idx = int((1.0 - alpha / 2.0) * len(deltas)) - 1
    ci_high = deltas[max(0, min(hi_idx, len(deltas) - 1))]
    # Significant regression iff the whole CI is below 0 (upper bound < 0).
    return ci_high < 0.0


def _bernoulli_samples(row: dict[str, Any]) -> list[int]:
    """Reconstruct a 0/1 solve sample list for a row (vector if present, else rate)."""
    vec = _solve_vector(row)
    if vec is not None:
        return [1 if v else 0 for v in vec]
    rate = row.get("solve_rate")
    if not isinstance(rate, (int, float)):
        return []
    n = 30  # AIME 2024 slice size (the standard tracked slice).
    n_solved = round(float(rate) * n)
    return [1] * n_solved + [0] * (n - n_solved)


def _resample_mean(samples: list[int], rng: random.Random) -> float:
    """Mean of a with-replacement resample of ``samples`` (bootstrap inner loop)."""
    n = len(samples)
    return sum(samples[rng.randrange(n)] for _ in range(n)) / n


# ===========================================================================
# score_aime — the eval-layer GT oracle (D-16)
# ===========================================================================
def score_aime(*, extracted: str | int | None, gold: int) -> bool:
    """The eval-layer GT oracle (D-16): exact-match the EXTRACTED answer against gold.

    This is the ONLY place ground truth is read for a correctness decision. ``extracted``
    is the canonical integer the per-benchmark ``</think>``-robust extract strategy
    pulled (NOT a verifier verdict, D-16/D-19b). ``None`` (no extractable answer) is
    NEVER a solve. The verifier never sees ``gold``; correctness provenance is this
    eval-layer oracle (D-15/D-16). A non-integer-coercible ``extracted`` is not a solve.
    """
    if extracted is None:
        return False
    try:
        return int(extracted) == int(gold)
    except (TypeError, ValueError):
        return False


# ===========================================================================
# run_aime_harness — solve_rate via the GT oracle, NOT the verifier verdict (D-16)
# ===========================================================================
def run_aime_harness(
    *,
    build_loop: Callable[[Any], Any],
    problems: Iterable[Any],
    gold_of: Callable[[Any], int],
    build_session: Callable[[Any], Any] | None = None,  # noqa: ARG001 - real-run seam
    extract_strategy: AnswerExtractStrategy | None = None,
    completion_of: Callable[[Any], str] | None = None,
    verifier_verified_of: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    """Drive the injected revise loop over AIME; score solve_rate via the GT oracle.

    For each AIME problem, ``build_loop(problem)`` returns a ``LoopResult`` (the injected
    loop — tests pass a fake/recorded loop, Task 3 passes the real OpenAISessionLLM-backed
    loop). The model's EXTRACTED answer is pulled from the LoopResult's FINAL round via
    the injected per-benchmark ``extract_strategy`` (default ``AimeBoxedStrategy``, D-16
    seam — ``</think>``-robust per D-19b), so a leaked thinking block never corrupts it.

    Returns ``{solve_rate, pass@1_baseline, fp_rate, per_problem_solve}``:

      - ``solve_rate`` = (# whose ``score_aime(extracted, gold)`` is True) / N — the GT
        ORACLE decides correctness, NOT the verifier verdict (D-16).
      - ``pass@1_baseline`` = (# whose ROUND-0 greedy extracted answer the oracle scores
        correct, no revise) / N (equal-B comparison; round-0 extracted is
        ``rounds[0].extracted``).
      - ``fp_rate`` = (# the verifier marked VERIFIED/format-valid but the GT oracle
        scores WRONG) / N (must be ≈ 0).
      - ``per_problem_solve`` = the boolean vector the McNemar gate consumes (D-18a).

    Extraction strategy: by default the harness reads ``round.extracted`` (already
    pulled by the loop's strategy). When a ``completion_of`` callable is supplied the
    harness RE-EXTRACTS from the raw completion via ``extract_strategy`` (proving the
    answer comes through the ``</think>``-robust strategy, never a naive regex). For
    AIME, revise can only repair *format* (D-16) — solve_rate is reported WITHOUT
    attributing a revise-driven correctness gain; the revise-beats-pass@1 correctness
    claim lives on the executable (Python+pytest) line, and when acc is saturated/noisy
    the D-18b improvement_rate is the primary loop-works evidence.
    """
    strategy = extract_strategy or AimeBoxedStrategy()

    per_problem_solve: list[bool] = []
    n_pass_at_1 = 0
    n_fp = 0
    total = 0

    for problem in problems:
        total += 1
        gold = int(gold_of(problem))
        result = build_loop(problem)
        rounds = list(getattr(result, "rounds", []) or [])
        if not rounds:
            per_problem_solve.append(False)
            continue

        final_round = rounds[-1]
        first_round = rounds[0]

        final_extracted = _round_extracted(final_round, strategy, completion_of)
        round0_extracted = _round_extracted(first_round, strategy, completion_of)

        solved = score_aime(extracted=final_extracted, gold=gold)
        per_problem_solve.append(solved)

        if score_aime(extracted=round0_extracted, gold=gold):
            n_pass_at_1 += 1

        # fp_rate: the verifier marked this VERIFIED/format-valid but it is WRONG.
        verifier_verified = (
            verifier_verified_of(result)
            if verifier_verified_of is not None
            else bool(getattr(final_round, "format_valid", False))
        )
        if verifier_verified and not solved:
            n_fp += 1

    denom = float(total) if total else 1.0
    return {
        "solve_rate": sum(per_problem_solve) / denom,
        "pass@1_baseline": n_pass_at_1 / denom,
        "fp_rate": n_fp / denom,
        "per_problem_solve": per_problem_solve,
    }


def _round_extracted(
    round_record: Any,
    strategy: AnswerExtractStrategy,
    completion_of: Callable[[Any], str] | None,
) -> str | int | None:
    """Obtain a round's extracted answer ONLY through the </think>-robust strategy.

    When ``completion_of`` is supplied the answer is RE-EXTRACTED from the raw completion
    via ``strategy`` (proving D-19b extraction, never a naive regex); otherwise the
    loop's already-strategy-extracted ``round.extracted`` is used.
    """
    if completion_of is not None:
        completion = completion_of(round_record)
        extracted, _format_valid = strategy.extract_and_validate(completion)
        return extracted
    return getattr(round_record, "extracted", None)


__all__ = [
    "LEDGER_PATH",
    "HeadlineError",
    "HeadlineRegressionError",
    "append_row",
    "check_non_regression",
    "score_aime",
    "run_aime_harness",
]
