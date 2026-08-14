"""Scaffold for the v2 layer: tools.

Will assert that the whitelist dispatch refuses an unlisted tool name, and each of the
    seven tools validates its own arguments before touching anything.

Skipped rather than absent so the gap shows up in a test run instead of looking
like coverage. See design.md 4.1.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="tools is a v2 scaffold with no implementation yet")
def test_tools_contract() -> None:
    raise AssertionError("unreachable while skipped")
