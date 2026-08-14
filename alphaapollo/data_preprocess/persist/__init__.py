"""Persistence: the split-face dataset on disk, and reading it back safely.

The last stage of ``acquire → decode → benchmark adaptation → validate → persist``.
Public and private rows live in separate files so a consumer can be handed one without
the other, and the manifest records what was written so a later read can prove it.
"""

from __future__ import annotations

from alphaapollo.data_preprocess.persist.store import (
    DEFAULT_VERSION,
    MANIFEST_FILE,
    MANIFEST_SCHEMA,
    PRIVATE_FILE,
    PUBLIC_FILE,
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

__all__ = [
    "DEFAULT_VERSION",
    "MANIFEST_FILE",
    "MANIFEST_SCHEMA",
    "PRIVATE_FILE",
    "PUBLIC_FILE",
    "Dataset",
    "build_tasks",
    "dataset_dir",
    "default_root",
    "open_dataset",
    "read_manifest",
    "read_prepared",
    "read_private",
    "read_public",
    "write_dataset",
]
