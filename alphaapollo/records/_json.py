"""Immutable JSON values shared by configuration and durable execution records."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


class ConfigError(ValueError):
    """A Workflow or run configuration is malformed or unsupported."""


class _FrozenJsonDict(dict[str, Any]):
    """A recursively frozen mapping that remains JSON/deepcopy compatible."""

    __slots__ = ("_initialized",)

    def __init__(self, *args: object, **kwargs: object) -> None:
        if getattr(self, "_initialized", False):
            raise TypeError("frozen JSON mappings do not support reinitialization")
        dict.__init__(self, *args, **kwargs)  # type: ignore[arg-type]
        object.__setattr__(self, "_initialized", True)

    @staticmethod
    def _immutable(*_args: object, **_kwargs: object) -> None:
        raise TypeError("frozen JSON mappings do not support mutation")

    __delattr__ = _immutable
    __delitem__ = _immutable
    __ior__ = _immutable
    __setattr__ = _immutable
    __setitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable

    def __copy__(self) -> _FrozenJsonDict:
        return self

    def __deepcopy__(self, _memo: dict[int, Any]) -> _FrozenJsonDict:
        return self


def _freeze_json_mapping(value: Mapping[str, Any], where: str) -> Mapping[str, Any]:
    return _freeze_value(value, where, active=set())


def _freeze_value(value: Any, where: str, *, active: set[int]) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigError(f"{where} must not contain NaN or infinity")
        return value
    if isinstance(value, Mapping) or (
        isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
    ):
        identity = id(value)
        if identity in active:
            raise ConfigError(f"{where} must not contain recursive containers")
        # Track ancestors only; shared values in sibling branches remain valid.
        active.add(identity)
        try:
            if isinstance(value, Mapping):
                frozen: dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise ConfigError(f"{where} keys must be strings")
                    frozen[key] = _freeze_value(item, f"{where}.{key}", active=active)
                return _FrozenJsonDict(frozen)
            return tuple(_freeze_value(item, f"{where}[]", active=active) for item in value)
        finally:
            active.remove(identity)
    raise ConfigError(f"{where} must contain only JSON-compatible values")


def _thaw_json(value: Any) -> Any:
    """Return mutable plain JSON containers at a Config-to-runtime boundary.

    Config records keep recursively immutable JSON values.  Consumers that hand
    options to mutable third-party SDKs should explicitly thaw them instead of
    relying on ``deepcopy`` implementation details.
    """

    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_thaw_json(item) for item in value]
    return value
