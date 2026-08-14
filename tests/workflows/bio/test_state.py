"""Scaffold for the v2 layer: state.

Will assert that the state.predict tool wraps vc.py rather than re-deriving the CLI flags,
    which were verified against the installed binary and are easy to get wrong.

Skipped rather than absent so the gap shows up in a test run instead of looking
like coverage. See examples/bio/README.md.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="state is a v2 scaffold with no implementation yet")
def test_state_contract() -> None:
    raise AssertionError("unreachable while skipped")
