"""Score a prediction against held-out real cells with Arc's own cell-eval.

v1 scores locally in ``score.py`` and says so: those numbers drive the loop
and are not published (plan.md 4.4). cell-eval is the external evaluator that
replaces them, and swapping it in will move the numbers.

Scaffold: no implementation. Tool name: ``cell_eval.evaluate``.
"""

from __future__ import annotations

from typing import Any


def evaluate_cells(**kwargs: Any) -> Any:
    raise NotImplementedError("cell_eval.evaluate is a v2 scaffold; see design.md 4.1")
