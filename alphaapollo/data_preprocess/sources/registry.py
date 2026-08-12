"""The single place a benchmark is registered."""

from __future__ import annotations

from alphaapollo.data_preprocess.sources.aime import AIME2024_30, AIME2025_30, AIME2026_30
from alphaapollo.data_preprocess.sources.base import SourceAdapter

__all__ = ["SOURCES", "get_source", "list_sources"]

SOURCES: dict[str, SourceAdapter] = {
    source.source_id: source for source in (AIME2024_30, AIME2025_30, AIME2026_30)
}


def get_source(source_id: str) -> SourceAdapter:
    try:
        return SOURCES[source_id]
    except KeyError:
        raise ValueError(f"unknown source {source_id!r}; registered: {sorted(SOURCES)}") from None


def list_sources() -> tuple[str, ...]:
    return tuple(sorted(SOURCES))
