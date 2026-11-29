"""Authorized display fields, never the forensic viewer's raw records."""

from __future__ import annotations

import math


def pick(value, keys):
    # Scalar fields only: nested arbitrary metadata must never cross this boundary.
    return {key: scalar(value.get(key)) for key in keys} if isinstance(value, dict) else {}


def scalar(value):
    if isinstance(value, str):
        return text(value)
    if isinstance(value, (int, float)):
        try:
            if math.isfinite(value):
                return value
        except OverflowError as exc:
            raise ValueError("Evidence number exceeds the display range") from exc
    return None


def text(value, limit=16000):
    return value[:limit] if isinstance(value, str) else None
