"""Validation for values whose serialized JSON representation is authoritative."""

from __future__ import annotations

import math
from typing import Any


def require_json_value(value: Any, *, path: str = "$") -> Any:
    """Reject values that JSON would mutate, drop, or encode non-portably."""

    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must contain only finite numbers")
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            require_json_value(item, path=f"{path}[{index}]")
        return value
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} must contain only string object keys")
            require_json_value(item, path=f"{path}.{key}")
        return value
    raise ValueError(
        f"{path} contains non-JSON value of type {type(value).__name__}; "
        "use null/bool/string/int/finite-float/list/object"
    )


__all__ = ["require_json_value"]
