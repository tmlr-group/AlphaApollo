"""Call Evo 2 for a sequence embedding or a variant score.

Two entry points rather than one because they have different costs and
different failure modes; the loop should be able to ask for the cheap one.

Scaffold: no implementation. Tool name: ``evo2.embed / evo2.variant_score``.
"""

from __future__ import annotations

from typing import Any


def run_evo2(**kwargs: Any) -> Any:
    raise NotImplementedError("evo2.embed / evo2.variant_score is a v2 scaffold; see design.md 4.1")
