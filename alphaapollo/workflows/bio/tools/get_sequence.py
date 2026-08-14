"""Fetch a reference sequence for a locus, pinned to a genome build and checksum.

Feeds Evo 2. The build and checksum travel with the sequence so a run can be
replayed against the same bases.

Scaffold: no implementation. Tool name: ``sequence.get``.
"""

from __future__ import annotations

from typing import Any


def get_sequence(**kwargs: Any) -> Any:
    raise NotImplementedError("sequence.get is a v2 scaffold; see design.md 4.1")
