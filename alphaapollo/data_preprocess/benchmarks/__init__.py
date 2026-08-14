"""Benchmark adapters and the registry that names them."""

from __future__ import annotations

from alphaapollo.data_preprocess.benchmarks.base import BenchmarkAdapter, TabularBenchmark
from alphaapollo.data_preprocess.benchmarks.registry import BENCHMARKS, get_source, list_sources

__all__ = [
    "BENCHMARKS",
    "BenchmarkAdapter",
    "TabularBenchmark",
    "get_source",
    "list_sources",
]
