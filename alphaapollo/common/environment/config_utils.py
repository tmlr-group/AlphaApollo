"""Small validators for environment configuration values."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, TypeVar

ValueT = TypeVar("ValueT")


def value_or_default(configured: ValueT | None, default: ValueT) -> ValueT:
    """Use a default only when the configured value is actually absent."""

    return default if configured is None else configured


def boolean(value: Any, *, name: str) -> bool:
    """Require a real boolean instead of applying Python truthiness."""

    if not isinstance(value, bool):
        raise ValueError(f"{name} must be true or false; got {value!r}")
    return value


def finite_float(
    value: Any,
    *,
    name: str,
    minimum: float | None = None,
    exclusive_minimum: bool = False,
) -> float:
    """Convert a finite float and enforce an optional lower bound."""

    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number; got {value!r}") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number; got {value!r}")
    if minimum is not None:
        violates_bound = converted <= minimum if exclusive_minimum else converted < minimum
        if violates_bound:
            relation = "greater than" if exclusive_minimum else "at least"
            raise ValueError(f"{name} must be {relation} {minimum}; got {converted!r}")
    return converted


def integer(value: Any, *, name: str, minimum: int | None = None) -> int:
    """Convert an integer without silently truncating real-valued inputs."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer; got {value!r}")
    if isinstance(value, Real) and not float(value).is_integer():
        raise ValueError(f"{name} must be an integer; got {value!r}")
    try:
        converted = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer; got {value!r}") from exc
    if minimum is not None and converted < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {converted!r}")
    return converted


def nonempty_string(value: Any, *, name: str) -> str:
    """Convert a non-empty string, rejecting explicit empty values."""

    converted = str(value).strip()
    if not converted:
        raise ValueError(f"{name} must not be empty")
    return converted


def string_choice(value: Any, *, name: str, choices: set[str]) -> str:
    """Return a normalized non-empty string from an allowed set."""

    converted = nonempty_string(value, name=name).lower()
    if converted not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"{name} must be one of {allowed}; got {converted!r}")
    return converted
