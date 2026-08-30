"""Model-response projection for the circle-packing task."""

from __future__ import annotations

import re

_PROGRAM = re.compile(r"<program>(.*?)</program>", re.IGNORECASE | re.DOTALL)


def project_program(response: str) -> tuple[str, bool]:
    """Extract exactly one non-empty Python program from a model response."""

    if not isinstance(response, str):
        return "", False
    matches = _PROGRAM.findall(response)
    if len(matches) != 1:
        return "", False
    program = matches[0].strip()
    return program, bool(program)
