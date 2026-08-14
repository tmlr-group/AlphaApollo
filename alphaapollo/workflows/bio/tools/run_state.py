"""Call the STATE Virtual Cell for a predicted expression profile.

v1 already does this in ``vc.py`` via the ``state tx infer`` CLI, with the
flags verified against the installed binary. This module is where that moves
when the loop starts going through the tool layer -- it should wrap that code,
not re-derive it.

Scaffold: no implementation. Tool name: ``state.predict``.
"""

from __future__ import annotations

from typing import Any


def run_state(**kwargs: Any) -> Any:
    raise NotImplementedError("state.predict is a v2 scaffold; see design.md 4.1")
