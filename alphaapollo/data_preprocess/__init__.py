"""Standalone dataset preprocessing (issue #187).

Converts approved raw sources into deterministic, versioned records and keeps three
things apart that used to travel on one object: what the model may see, what only the
Environment and scorer may see, and how an answer is graded.

Consumers read prepared data through two deliberately separate calls::

    from alphaapollo.data_preprocess import open_dataset

    dataset = open_dataset("aime2026_30")
    tasks = dataset.public()      # safe to build a prompt from
    gold = dataset.private()      # scoring only, keyed by task_uid

The handle caches what it reads. ``read_public`` and ``read_private`` are one-shot
equivalents for callers that only need the records once.

Written datasets are build outputs and are not committed. When none is on disk these
calls derive the same records in memory from the registered source, so a clean clone
needs no build step. Use ``python -m alphaapollo.data_preprocess build`` to materialize
them for training exports, sharing, or auditing.

Nothing here imports a consumer type. The modules are laid out as the stages data
moves through::

    acquire  ->  decode  ->  benchmarks  ->  validate  ->  persist
    (bytes)    (rows)     (meaning)      (checks)     (on disk)

Each stage depends only on the ones before it, so a new location, a new serialization
format, and a new benchmark are three separate, independent edits. Adding a flat
benchmark is one ``TabularBenchmark`` entry in ``benchmarks/registry.py``, not a new
loader.
"""

from __future__ import annotations

from alphaapollo.data_preprocess.benchmarks import (
    BenchmarkAdapter,
    TabularBenchmark,
    get_source,
    list_sources,
)
from alphaapollo.data_preprocess.persist import (
    DEFAULT_VERSION,
    Dataset,
    build_tasks,
    dataset_dir,
    default_root,
    open_dataset,
    read_manifest,
    read_prepared,
    read_private,
    read_public,
    write_dataset,
)
from alphaapollo.data_preprocess.records import (
    GradingSpec,
    Lineage,
    PreparedTask,
    PrivateGroundTruth,
    PrivateTask,
    PublicInput,
    PublicTask,
    TaskIdentity,
)
from alphaapollo.data_preprocess.validate import (
    ValidationIssue,
    has_errors,
    validate_dataset_dir,
    validate_tasks,
)

__all__ = [
    "DEFAULT_VERSION",
    "BenchmarkAdapter",
    "Dataset",
    "GradingSpec",
    "Lineage",
    "PreparedTask",
    "PrivateGroundTruth",
    "PrivateTask",
    "PublicInput",
    "PublicTask",
    "TabularBenchmark",
    "TaskIdentity",
    "ValidationIssue",
    "build_tasks",
    "dataset_dir",
    "default_root",
    "get_source",
    "has_errors",
    "list_sources",
    "open_dataset",
    "read_manifest",
    "read_prepared",
    "read_private",
    "read_public",
    "validate_dataset_dir",
    "validate_tasks",
    "write_dataset",
]
