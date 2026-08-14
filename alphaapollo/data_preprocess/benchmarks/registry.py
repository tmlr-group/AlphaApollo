"""The single place a benchmark is registered."""

from __future__ import annotations

from alphaapollo.data_preprocess.benchmarks.aime.adapter import (
    AIME2024_30,
    AIME2025_30,
    AIME2026_30,
)
from alphaapollo.data_preprocess.benchmarks.base import BenchmarkAdapter

__all__ = ["BENCHMARKS", "get_source", "list_sources"]

BENCHMARKS: dict[str, BenchmarkAdapter] = {
    benchmark.source_id: benchmark for benchmark in (AIME2024_30, AIME2025_30, AIME2026_30)
}


def get_source(source_id: str) -> BenchmarkAdapter:
    try:
        return BENCHMARKS[source_id]
    except KeyError:
        raise ValueError(
            f"unknown source {source_id!r}; registered: {sorted(BENCHMARKS)}"
        ) from None


def list_sources() -> tuple[str, ...]:
    return tuple(sorted(BENCHMARKS))
