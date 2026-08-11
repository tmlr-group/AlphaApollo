"""Shared durable-schema version and compatibility validation."""

from __future__ import annotations

SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_MAJOR = 1
# Evidence contract used by reasoning/eval metric reducers. This is deliberately
# separate from ``SCHEMA_VERSION``: the latter describes the durable event envelope,
# while this number guarantees the branch/role/tool and per-turn usage fields needed
# to reconstruct metrics without rerunning a model. Historical events have no marker.
TRAJECTORY_SCHEMA_VERSION = 1


def schema_major(version: str) -> int:
    try:
        return int(version.split(".", maxsplit=1)[0])
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid schema version {version!r}") from exc


def require_supported_schema(version: str) -> None:
    major = schema_major(version)
    if major != SUPPORTED_SCHEMA_MAJOR:
        raise ValueError(
            f"unsupported schema major {major}; reader supports {SUPPORTED_SCHEMA_MAJOR}"
        )


__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_MAJOR",
    "TRAJECTORY_SCHEMA_VERSION",
    "require_supported_schema",
    "schema_major",
]
