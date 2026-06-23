"""The D-18b pairwise feedback-driven improvement evaluator (03-07 Task 2).

This is the PRIMARY early-phase "loop-works" evidence (D-18b). When solve-rate accuracy
is saturated (all-0 / all-1) or noisy, the question becomes "看输出有没有改善" (did the
output get BETTER given the feedback?) rather than "盯 acc". This module answers it per
problem, per revise round, by combining TWO sources:

  (i)  a **pairwise** coding-agent / LLM judge that, given ``(feedback, round-k output,
       round-(k+1) output)``, returns ``improved | same | worse`` — a PAIRWISE
       comparison (far more stable for an LLM judge than absolute scoring, D-18b-i). It
       is an INJECTED, GPU-free-testable seam: production binds a coding-agent (Claude
       Code / Codex) via an ``ALPHAAPOLLO_PAIRWISE_JUDGE_CMD`` subprocess adapter OR a
       strong pairwise LLM over the ``SessionLLM`` seam; tests inject a fake judge. This
       module ships ONLY the ``PairwiseJudge`` Protocol + a ``NullPairwiseJudge`` (always
       ``"same"`` — the no-judge default so the objective-only signal still works). The
       real binding runs only in the Task 3 real checkpoint.

  (ii) **objective signals** needing no judge, computed from the recorded trajectory /
       ``LoopResult.rounds`` (D-18b-ii): trust went up, failing-test count dropped,
       weak-judge step-issue count dropped, distance-to-spec shrank.

These aggregate into an ``improvement_rate`` (fraction of revise rounds judged
improving) recorded next to solve_rate in the ledger, with a ``by_judge`` / ``by_objective``
breakdown (D-18c). The judge is **advisory/diagnostic — it NEVER certifies correctness**:
FP≈0 stays the GT oracle's (``score_aime``) job (D-16/D-18c). A "less-wrong-but-still-wrong"
revise can be ``improved == True`` while the answer stays wrong — improvement_rate is
ORTHOGONAL to correctness.

The judge compares the actual per-round OUTPUTS: it dereferences each
``RoundRecord.output_ref`` via ``store.get_blob(ref)`` to the round's completion bytes
(NO model re-run), GPU-free in tests via a fake store + recorded blobs.

Conventions: ``from __future__ import annotations`` first; stdlib + ``alphaapollo`` only;
NO verl import (XCUT-02); custom exceptions end in ``Error``; ``%``-style lazy logging.
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, runtime_checkable

from alphaapollo.reasoning.loop import LoopResult, RoundRecord

logger = logging.getLogger(__name__)


class ImprovementError(Exception):
    """Raised on a malformed improvement-evaluator input (fail-loud, never silent)."""


# ===========================================================================
# The injected pairwise judge seam (D-18b-i) — GPU-free-testable
# ===========================================================================
@runtime_checkable
class PairwiseJudge(Protocol):
    """The injected PAIRWISE judge seam: ``improved | same | worse`` (D-18b-i).

    A PAIRWISE comparison (given the feedback, is ``next_output`` BETTER than
    ``prev_output``?) is far more stable for an LLM judge than absolute scoring. Any
    object exposing ``judge(*, feedback, prev_output, next_output) -> str`` satisfies the
    seam (structural typing). Production binds a coding-agent (Claude Code / Codex) via an
    ``ALPHAAPOLLO_PAIRWISE_JUDGE_CMD`` subprocess adapter OR a strong pairwise LLM over the
    ``SessionLLM`` seam (run ONLY in the Task 3 real checkpoint); tests inject a fake. The
    judge is ADVISORY/diagnostic and NEVER certifies correctness (D-18c).
    """

    def judge(self, *, feedback: str, prev_output: str, next_output: str) -> str:
        """Return ``"improved" | "same" | "worse"`` for the (prev, next) pair."""
        ...


class NullPairwiseJudge:
    """The no-judge default: always ``"same"`` so the OBJECTIVE-only signal still works.

    When no coding-agent / pairwise LLM is configured (e.g. ``ALPHAAPOLLO_PAIRWISE_JUDGE_CMD``
    unset in the Task 3 real run) the evaluator falls back to this judge — the judge source
    contributes nothing (``by_judge`` stays 0) and ``round_improved`` is driven purely by the
    judge-free objective signals. The judge is advisory and NEVER gates (D-18c).
    """

    def judge(self, *, feedback: str, prev_output: str, next_output: str) -> str:  # noqa: ARG002 - seam shape
        return "same"


_VALID_VERDICTS = frozenset({"improved", "same", "worse"})


# ===========================================================================
# objective_signals — judge-FREE trajectory signals (D-18b-ii)
# ===========================================================================
def objective_signals(prev: RoundRecord, next_: RoundRecord) -> dict[str, bool]:
    """Compute the judge-FREE objective improvement signals from two ``RoundRecord``s.

    Pure / deterministic — NO I/O, NO judge call (D-18b-ii). Reads only the retained
    per-round view (``LoopResult.rounds``):

      - ``trust_up`` = ``next_.trust_level > prev.trust_level``.
      - ``failing_tests_down`` = (# executable failing-pytest entries in
        ``next_.repairable_failures``) < (same for ``prev``).
      - ``step_issues_down`` = (# weak-judge ``weak_step_feedback`` entries in
        ``next_.repairable_failures``) < (same for ``prev``).
      - ``distance_to_spec_shrank`` = ``next_.format_valid and not prev.format_valid`` OR
        (total repairable entries dropped) — a monotone "closer to a valid solution" proxy.
    """
    prev_failing = _count_failing_tests(prev.repairable_failures)
    next_failing = _count_failing_tests(next_.repairable_failures)
    prev_issues = _count_step_issues(prev.repairable_failures)
    next_issues = _count_step_issues(next_.repairable_failures)
    prev_total = len(prev.repairable_failures or [])
    next_total = len(next_.repairable_failures or [])

    became_valid = bool(next_.format_valid) and not bool(prev.format_valid)
    fewer_entries = next_total < prev_total

    return {
        "trust_up": int(next_.trust_level) > int(prev.trust_level),
        "failing_tests_down": next_failing < prev_failing,
        "step_issues_down": next_issues < prev_issues,
        "distance_to_spec_shrank": became_valid or fewer_entries,
    }


def _count_failing_tests(repairable_failures: list[dict[str, Any]] | None) -> int:
    """Count executable failing-pytest entries (``details["failing_test"]``, D-17 shape)."""
    count = 0
    for failure in repairable_failures or []:
        details = failure.get("details", {}) if isinstance(failure, dict) else {}
        if details.get("failing_test"):
            count += 1
    return count


def _count_step_issues(repairable_failures: list[dict[str, Any]] | None) -> int:
    """Count weak-judge step-issue entries (``details["weak_step_feedback"]``, D-17 shape)."""
    count = 0
    for failure in repairable_failures or []:
        details = failure.get("details", {}) if isinstance(failure, dict) else {}
        if details.get("weak_step_feedback"):
            count += 1
    return count


# ===========================================================================
# round_improved — combine the pairwise judge + objective signals (D-18c)
# ===========================================================================
def round_improved(
    prev: RoundRecord,
    next_: RoundRecord,
    *,
    judge: PairwiseJudge,
    feedback: str,
    store: Any,
) -> dict[str, Any]:
    """Decide whether round k+1 improved over round k GIVEN the feedback (D-18b/c).

    Dereferences ``prev.output_ref`` / ``next_.output_ref`` via ``store.get_blob(...)`` to
    the two rounds' completion bytes (decoded to ``str`` — the per-round OUTPUTS the judge
    compares; NO model re-run), calls ``judge.judge(feedback=..., prev_output=...,
    next_output=...)``, computes ``objective_signals(prev, next_)``, and combines per the
    documented rule:

      - **improved** if the judge says ``"improved"`` OR a strict MAJORITY of the four
        objective signals improved.
      - **NOT improved** if the judge says ``"worse"`` AND no objective signal improved.

    The judge is ONE advisory input, NOT the sole arbiter (D-18c). Returns
    ``{"improved": bool, "judge_verdict": str, "objective": dict}``.

    Blob deref happens ONLY for a real judge: the objective signals (D-18b-ii) are
    judge-FREE (read purely from the two ``RoundRecord``s, never the output blobs), and the
    :class:`NullPairwiseJudge` no-op default ignores its outputs, so the objective-only
    fallback (what the Task-3 real run uses) is NOT coupled to blob availability. A REAL
    pairwise judge still derefs both outputs, so it still requires every round's blob to be
    resolvable from the single ``store`` — i.e. ONE shared artifact backend across all
    problems (the F6 invariant; see ``test_improvement_rate_*_backend`` / issue #F6).
    """
    if isinstance(judge, NullPairwiseJudge):
        # Objective-only: the no-op judge never reads the outputs — skip the deref so a
        # null-judge run cannot fail on a blob that lives in another problem's backend.
        prev_output = next_output = ""
    else:
        prev_output = _deref_output(store, prev)
        next_output = _deref_output(store, next_)

    verdict = judge.judge(feedback=feedback, prev_output=prev_output, next_output=next_output)
    if verdict not in _VALID_VERDICTS:
        raise ImprovementError(
            f"pairwise judge returned {verdict!r}; expected one of {sorted(_VALID_VERDICTS)}"
        )

    objective = objective_signals(prev, next_)
    n_objective_improved = sum(1 for v in objective.values() if v)
    objective_majority = n_objective_improved > (len(objective) / 2)
    any_objective_improved = n_objective_improved > 0

    if verdict == "worse" and not any_objective_improved:
        improved = False
    else:
        improved = verdict == "improved" or objective_majority

    return {"improved": improved, "judge_verdict": verdict, "objective": objective}


def _deref_output(store: Any, round_record: RoundRecord) -> str:
    """Dereference a round's ``output_ref`` to its completion str via ``store.get_blob``."""
    blob = store.get_blob(round_record.output_ref)
    if isinstance(blob, bytes):
        return blob.decode("utf-8", errors="replace")
    return str(blob)


# ===========================================================================
# improvement_rate — aggregate over all revise transitions (D-18b)
# ===========================================================================
def improvement_rate(
    loop_results: list[LoopResult],
    *,
    judge: PairwiseJudge,
    store: Any,
) -> dict[str, Any]:
    """Aggregate the per-round improvement decision into an ``improvement_rate`` (D-18b).

    Across every problem's ``LoopResult.rounds``, for each consecutive ``(k, k+1)`` revise
    transition call :func:`round_improved` (feedback = the revise feedback that produced
    round k+1, reconstructed from ``prev.repairable_failures``). Returns::

        {"improvement_rate": improving / total,
         "by_judge":         judge-improved / total,
         "by_objective":     objective-majority-improved / total,
         "n_revise_rounds":  total}

    where ``total`` is the number of revise transitions. The ``improvement_rate`` is what
    ``run_aime_harness`` / the Task 3 real run writes into the ledger row; ``by_judge`` /
    ``by_objective`` are the D-18c breakdown (carried in the row's ``trajectory_refs`` /
    a sidecar, NOT a new top-level ledger key). If there are ZERO revise transitions
    (every problem solved/converged at round 0) returns ``improvement_rate == 0.0`` with
    ``n_revise_rounds == 0`` (a documented edge case, NOT an error).
    """
    total = 0
    n_improved = 0
    n_judge_improved = 0
    n_objective_majority = 0

    for result in loop_results:
        rounds = list(getattr(result, "rounds", []) or [])
        for k in range(len(rounds) - 1):
            prev, next_ = rounds[k], rounds[k + 1]
            feedback = _reconstruct_feedback(prev)
            decision = round_improved(prev, next_, judge=judge, feedback=feedback, store=store)
            total += 1
            if decision["improved"]:
                n_improved += 1
            if decision["judge_verdict"] == "improved":
                n_judge_improved += 1
            objective = decision["objective"]
            if sum(1 for v in objective.values() if v) > (len(objective) / 2):
                n_objective_majority += 1

    if total == 0:
        return {
            "improvement_rate": 0.0,
            "by_judge": 0.0,
            "by_objective": 0.0,
            "n_revise_rounds": 0,
        }
    return {
        "improvement_rate": n_improved / total,
        "by_judge": n_judge_improved / total,
        "by_objective": n_objective_majority / total,
        "n_revise_rounds": total,
    }


def _reconstruct_feedback(prev: RoundRecord) -> str:
    """Reconstruct the GT-free revise feedback that produced the next round (D-18b).

    The feedback is the model-visible "which step/test is wrong" text derived from the
    round's ``repairable_failures`` (the SAME GT-free signal the loop's ``_revise_feedback``
    builds). It NEVER carries ground truth — the judge is handed only ``(feedback,
    prev_output, next_output)``, never ``final_answer`` (T-03-07-02 / D-18c).
    """
    parts: list[str] = []
    for failure in prev.repairable_failures or []:
        details = failure.get("details", {}) if isinstance(failure, dict) else {}
        if details.get("weak_step_feedback"):
            parts.append(str(details["weak_step_feedback"]))
        elif details.get("failing_test"):
            parts.append(f"failing test: {details['failing_test']}")
    return " | ".join(parts)


__all__ = [
    "ImprovementError",
    "NullPairwiseJudge",
    "PairwiseJudge",
    "improvement_rate",
    "objective_signals",
    "round_improved",
]
