"""``alphaapollo.eval`` — the TRACK-01 headline ledger + GT oracle + improvement signal.

Re-exports the 03-07 eval-layer surfaces:

  - ``headline``: the committed ``HEADLINE.json`` ledger writer (``append_row``), the
    STATISTICAL XCUT-06 non-regression gate (``check_non_regression``, D-18a), the
    eval-layer GT oracle (``score_aime``, D-16) and the AIME revise-vs-pass@1 harness
    (``run_aime_harness``).
  - ``improvement``: the D-18b pairwise feedback-driven improvement evaluator
    (``improvement_rate`` + the injected ``PairwiseJudge`` seam + ``objective_signals``).
"""

from __future__ import annotations

from alphaapollo.eval.headline import (
    LEDGER_PATH,
    HeadlineError,
    HeadlineRegressionError,
    append_row,
    check_non_regression,
    run_aime_harness,
    score_aime,
)
# NOTE: the D-18b improvement.py surfaces (``improvement_rate``, ``PairwiseJudge`` …)
# are added to this re-export by Task 2.

__all__ = [
    # headline.py (Task 1)
    "LEDGER_PATH",
    "HeadlineError",
    "HeadlineRegressionError",
    "append_row",
    "check_non_regression",
    "score_aime",
    "run_aime_harness",
]
