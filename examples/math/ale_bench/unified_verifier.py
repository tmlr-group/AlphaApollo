"""Canonical ALE-Bench Verifier factory with explicit internal mode routing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alphaapollo.reasoning.verification import Verifier
from examples.math.ale_bench.feedback_verifier import create_feedback_verifier
from examples.math.ale_bench.verifier import create_verifier as create_official_verifier

OFFICIAL_MODE = "official"
ITERATIVE_MODE = "iterative"
_MODES = frozenset((OFFICIAL_MODE, ITERATIVE_MODE))


def create_verifier(config: Mapping[str, Any]) -> Verifier:
    """Route one stable ``math.ale_bench`` entry point to its requested mode.

    Omitting ``mode`` preserves the original one-shot official-Verifier
    behavior.  ``mode: iterative`` selects the stateful public-feedback wrapper,
    which in turn owns separate public and final-only private official
    Verifiers.  The factory removes only its routing discriminator; each target
    factory remains the authority for its own strict configuration schema.
    """

    if not isinstance(config, Mapping):
        raise TypeError("ALE-Bench unified verifier config must be a mapping")
    raw = dict(config)
    mode = raw.pop("mode", OFFICIAL_MODE)
    if not isinstance(mode, str):
        raise TypeError("ALE-Bench verifier mode must be a string")
    if mode not in _MODES:
        raise ValueError(f"ALE-Bench verifier mode must be one of {sorted(_MODES)}, got {mode!r}")
    if mode == ITERATIVE_MODE:
        return create_feedback_verifier(raw)
    return create_official_verifier(raw)


__all__ = ["ITERATIVE_MODE", "OFFICIAL_MODE", "create_verifier"]
