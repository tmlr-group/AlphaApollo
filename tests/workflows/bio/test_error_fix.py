"""Scaffold for the v2 layer: error_fix.

Will assert that a tool failure reaches the planner as an actionable reason and the run
    continues, rather than ending the run.

Skipped rather than absent so the gap shows up in a test run instead of looking
like coverage. See plan.md 5.1.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="error_fix is a v2 scaffold with no implementation yet")
def test_error_fix_contract() -> None:
    raise AssertionError("unreachable while skipped")
