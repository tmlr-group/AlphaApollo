"""Contract tests for ``alphaapollo.verifiers.base`` (the interface skeleton).

Asserts the protocols are importable, runtime-checkable, carry the documented
method signatures, and re-export cleanly from the package barrel — with ZERO
verl import (XCUT-02). These are pure interface assertions (no behavior); the
concrete verifier behavior is tested in 02-04/05/06.

Runs GPU/Docker/Ray-free. Doubles as a standalone script via the ``__main__``
block (house idiom — ``tests/schema/test_round_trip.py``).
"""

from __future__ import annotations

import inspect
import sys

from alphaapollo.verifiers.base import (
    LeanRunner,
    PytestRunner,
    Scorer,
    Verifier,
)


def test_protocols_importable_from_base() -> None:
    """All four contracts import from ``verifiers.base``."""
    assert Verifier is not None
    assert Scorer is not None
    assert LeanRunner is not None
    assert PytestRunner is not None


def test_protocols_reexported_from_barrel() -> None:
    """The package barrel re-exports the public protocol surface."""
    import alphaapollo.verifiers as pkg

    for name in ("Verifier", "Scorer", "LeanRunner", "PytestRunner"):
        assert name in pkg.__all__, name
        assert getattr(pkg, name) is not None


def test_verifier_has_verify_signature() -> None:
    """``Verifier.verify(self, candidate, spec)`` is the documented contract."""
    sig = inspect.signature(Verifier.verify)
    params = list(sig.parameters)
    assert params == ["self", "candidate", "spec"], params


def test_scorer_has_score_signature() -> None:
    """``Scorer.score(self, prompt, completion)`` is the documented contract."""
    sig = inspect.signature(Scorer.score)
    params = list(sig.parameters)
    assert params == ["self", "prompt", "completion"], params


def test_runner_protocols_are_callable() -> None:
    """``LeanRunner`` / ``PytestRunner`` are callable seams (``__call__``)."""
    assert hasattr(LeanRunner, "__call__")
    assert hasattr(PytestRunner, "__call__")
    lean_sig = inspect.signature(LeanRunner.__call__)
    assert list(lean_sig.parameters) == ["self", "proof"], list(lean_sig.parameters)
    pytest_sig = inspect.signature(PytestRunner.__call__)
    assert list(pytest_sig.parameters) == ["self", "code", "test"], list(pytest_sig.parameters)


def test_fakes_satisfy_protocols(
    fake_scorer,
    fake_lean_runner,
    fake_pytest_runner,
) -> None:
    """The conftest fakes are valid runtime instances of the seams."""
    assert isinstance(fake_scorer, Scorer)
    assert isinstance(fake_lean_runner, LeanRunner)
    assert isinstance(fake_pytest_runner, PytestRunner)
    assert isinstance(fake_scorer.score("p", "c"), float)
    assert fake_lean_runner("theorem foo := by rfl")[0] == 0
    assert "tests" in fake_pytest_runner("code", "test")


def test_no_verl_import_in_verifiers_package() -> None:
    """XCUT-02: importing the verifiers package pulls in no verl module."""
    import alphaapollo.verifiers  # noqa: F401

    verl_mods = [m for m in sys.modules if m == "verl" or m.startswith("verl.")]
    assert not verl_mods, f"verifiers package imported verl modules: {verl_mods}"


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
