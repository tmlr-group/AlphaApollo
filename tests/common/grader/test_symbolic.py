from __future__ import annotations

import pytest

from alphaapollo.common.grader.math import symbolic

pytest.importorskip("sympy")


def test_numerically_equal_forms_agree_without_sympy(monkeypatch: pytest.MonkeyPatch) -> None:
    # The cheap rational path must answer before any process is started.
    def forbidden(*_args, **_kwargs):
        raise AssertionError("cheap equality path should not reach the worker pool")

    monkeypatch.setattr(symbolic, "_symbolically_equal", forbidden)

    assert symbolic.check_math_expression("204", "204.0") is True
    assert symbolic.check_math_expression("\\frac{408}{2}", "204") is True


def test_symbolic_equality_is_recognized() -> None:
    assert symbolic.check_math_expression("(x + 1)**2", "x**2 + 2*x + 1") is True
    assert symbolic.check_math_expression("x + 1", "x + 2") is False


def test_unscoreable_pairs_are_none() -> None:
    assert symbolic.check_math_expression(None, "204") is None
    assert symbolic.check_math_expression("204", None) is None
    assert symbolic.check_math_expression("   ", "204") is None


def test_a_timeout_reports_unscoreable_rather_than_wrong(monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget overrun is not evidence the answer is wrong.

    v2 returned False here because it had to produce a float reward; reporting a
    correct answer as incorrect silently understates the model, so this path
    yields None instead.
    """

    class _StuckFuture:
        def result(self, timeout: float | None = None):
            raise symbolic.FutureTimeoutError

    shutdown_calls: list[dict] = []

    class _StuckPool:
        def submit(self, *_args, **_kwargs):
            return _StuckFuture()

        def shutdown(self, **kwargs) -> None:
            shutdown_calls.append(kwargs)

    monkeypatch.setattr(symbolic, "ProcessPoolExecutor", lambda *a, **k: _StuckPool())

    assert symbolic.check_math_expression("(x + 1)**2", "x**2 + 2*x + 1", timeout_s=0.01) is None
    # The stuck worker is still spinning inside simplify: tear it down, never wait.
    assert shutdown_calls == [{"wait": False, "cancel_futures": True}]


def test_no_worker_pool_outlives_a_call() -> None:
    """A cached pool would keep management threads alive in every host process.

    This repository forks elsewhere, and forking from a multi-threaded parent
    risks deadlock in the child.
    """

    source = (symbolic.__file__ or "").replace(".pyc", ".py")
    text = open(source, encoding="utf-8").read()
    assert "_pool: ProcessPoolExecutor | None" not in text
    assert "finally:" in text


def test_timeout_guard_does_not_use_signal() -> None:
    """Evaluation drives cells from a thread pool.

    ``signal.setitimer`` can only be armed on the main thread, so a signal-based
    guard raises in every worker and the usual bare ``except`` around it reports
    correct answers as wrong. The guard must stay process-based.
    """

    source = (symbolic.__file__ or "").replace(".pyc", ".py")
    assert "import signal" not in open(source, encoding="utf-8").read()
