"""Scaffold for the v2 layer: evaluation.

Will assert that cell-eval scoring agrees with the local score() on sign and ordering,
    and where it does not, the run records both rather than picking one.

Skipped rather than absent so the gap shows up in a test run instead of looking
like coverage. See plan.md 4.4.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="evaluation is a v2 scaffold with no implementation yet")
def test_evaluation_contract() -> None:
    raise AssertionError("unreachable while skipped")
