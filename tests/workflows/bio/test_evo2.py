"""Scaffold for the v2 layer: evo2.

Will assert that embed and variant_score are separately callable, and a sequence carries its
    genome build and checksum.

Skipped rather than absent so the gap shows up in a test run instead of looking
like coverage. See design.md 5.4.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="evo2 is a v2 scaffold with no implementation yet")
def test_evo2_contract() -> None:
    raise AssertionError("unreachable while skipped")
