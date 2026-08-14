"""Scaffold for the v2 layer: demo.

Will assert that one configured demo runs end to end and leaves a run directory that
    check_results.py accepts.

Skipped rather than absent so the gap shows up in a test run instead of looking
like coverage. See design.md 5.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="demo is a v2 scaffold with no implementation yet")
def test_demo_contract() -> None:
    raise AssertionError("unreachable while skipped")
