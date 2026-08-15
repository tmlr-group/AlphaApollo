"""Symbolic math grading for answers that are expressions, not integers.

Two forms count as equal here: exact rational equality after normalization, and
symbolic equality under ``sympy.simplify``. Numeric comparison is tried first
because it is cheap and covers most answers; simplification only runs when the
pair is not obviously equal.

``sympy`` is an optional dependency (``pip install -e '.[math]'``). Importing it
is deferred so that integer-answer benchmarks -- the common case -- never pay for
it and never require it to be installed.

**Timeouts run in a subprocess, never via ``signal``.** ``signal.setitimer`` can
only be armed on the main thread, and evaluation drives cells from a thread
pool, so a signal-based guard would raise ``ValueError`` in every worker; the
usual ``except`` around it then reports a correct answer as wrong. Simplification
can also spin inside sympy's C-level loops where a Python-level flag would never
be checked. A separate process is the only guard that actually interrupts it.

The worker is created per call and torn down again rather than cached. A
long-lived pool would keep management threads alive in every host process, and
this repository forks elsewhere; forking from a multi-threaded parent risks
deadlock in the child. Process startup is paid only when the cheap rational
comparison below has already failed, which is the rare case.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, ClassVar

from alphaapollo.common.grader.base import Verdict
from alphaapollo.common.grader.equivalence import answers_equivalent, normalize_final_answer

__all__ = ["MathExpressionGrader", "check_math_expression"]

DEFAULT_TIMEOUT_S = 10.0


def _require_sympy() -> Any:
    try:
        import sympy
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "symbolic grading requires sympy; install AlphaApollo with `pip install -e '.[math]'`"
        ) from exc
    return sympy


def _symbolically_equal(left: str, right: str) -> bool:
    """Run in a worker process; must import sympy itself and stay picklable."""

    import sympy
    from sympy.parsing.sympy_parser import parse_expr

    try:
        difference = sympy.simplify(parse_expr(left) - parse_expr(right))
    except Exception:  # noqa: BLE001 - any parse/simplify failure means "not proven equal"
        return False
    return bool(difference == 0)


def check_math_expression(
    candidate: str | None,
    gold: str | None,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Verdict:
    """Compare two mathematical expressions. None when the pair is unscoreable.

    A timeout yields ``None`` rather than ``False``: failing to prove equality
    within the budget is not evidence that the answer is wrong, and reporting it
    as wrong would silently understate the model.
    """

    if candidate is None or gold is None:
        return None
    left = normalize_final_answer(candidate)
    right = normalize_final_answer(gold)
    if not left or not right:
        return None
    if answers_equivalent(candidate, gold):
        return True

    _require_sympy()
    # "spawn" keeps the worker free of inherited locks and threads; "fork" would
    # copy whatever state the calling evaluation thread happened to hold.
    pool = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
    try:
        return pool.submit(_symbolically_equal, left, right).result(timeout=timeout_s)
    except FutureTimeoutError:
        return None
    except Exception:  # noqa: BLE001 - a dead worker must not abort the whole batch
        return None
    finally:
        # A timed-out worker is still spinning inside simplify: never wait for it.
        pool.shutdown(wait=False, cancel_futures=True)


class MathExpressionGrader:
    """Registry-facing wrapper around :func:`check_math_expression`."""

    grader_id: ClassVar[str] = "math_expression"

    def grade(self, candidate: str | None, gold: str | None) -> Verdict:
        return check_math_expression(candidate, gold)
