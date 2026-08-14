"""AIME snapshots as declarative benchmarks.

All source snapshots live with their benchmark adapter. Existing Reasoning copies are
kept temporarily for compatibility and checked against these canonical copies.

``url`` is mapped to lineage rather than left in the public face: both AoPS problem
pages and the MathArena dataset page publish the answer, so a URL in a prompt is an
answer in a prompt with one extra hop.

2025 is vendored in MathArena's own schema (``problem_idx``/``problem_type``) rather
than reshaped to match 2024 and 2026. Field mapping is the adapter's job, and keeping
the file diffable against the upstream release is worth more than local uniformity.

Licensing is recorded per verifiable fact rather than as one blanket unknown. The
dataset terms and the material a dataset packages are different assets: MathArena
publishes AIME problems under its own dataset licence while the problems belong to the
MAA. The 2024/2026 snapshots predate lineage capture and have not been matched against
a concrete upstream release, so their ``source_revision`` stays ``unrecorded``; that
matching has to happen before either is redistributed.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from alphaapollo.data_preprocess.benchmarks.base import TabularBenchmark
from alphaapollo.data_preprocess.records import PreparedTask

__all__ = [
    "AIME2024_30",
    "AIME2025_30",
    "AIME2026_30",
    "AIME_ALPHAAPOLLO_COLUMNS",
    "AimeAlphaApolloTarget",
    "to_aime_alphaapollo_rows",
]

_SNAPSHOT_PACKAGE = "alphaapollo.data_preprocess.benchmarks.aime.snapshots"
_AIME_ANSWER_SPACE = {"kind": "integer", "min": 0, "max": 999}
# The competition problems are the MAA's regardless of who repackages them.
_MAA = "MAA AMC"

AIME2024_30 = TabularBenchmark(
    source_id="aime2024_30",
    raw_package=_SNAPSHOT_PACKAGE,
    raw_filename="aime2024_30.jsonl",
    source_uri="https://artofproblemsolving.com/wiki/index.php/AIME_Problems_and_Solutions",
    source_revision="unrecorded",
    dataset_license="unverified",
    original_content_owner=_MAA,
    original_content_license="unverified",
    answer_space=_AIME_ANSWER_SPACE,
    source_uri_field="url",
)

AIME2026_30 = TabularBenchmark(
    source_id="aime2026_30",
    raw_package=_SNAPSHOT_PACKAGE,
    raw_filename="aime2026_30.jsonl",
    source_uri="https://huggingface.co/datasets/MathArena/aime_2026",
    source_revision="unrecorded",
    dataset_license="CC-BY-NC-SA-4.0",
    original_content_owner=_MAA,
    original_content_license="unverified",
    answer_space=_AIME_ANSWER_SPACE,
    source_uri_field="url",
)

# Upstream ships no per-record URL and no year column, so provenance is dataset-level
# and ``year`` is supplied as a constant.
AIME2025_30 = TabularBenchmark(
    source_id="aime2025_30",
    raw_package=_SNAPSHOT_PACKAGE,
    raw_filename="aime2025_30.jsonl",
    source_uri="https://huggingface.co/datasets/MathArena/aime_2025",
    source_revision="c94da77eb22bbd6439e62a323bec18493a421302",
    dataset_license="CC-BY-NC-SA-4.0",
    original_content_owner=_MAA,
    original_content_license="unverified",
    answer_space=_AIME_ANSWER_SPACE,
    statement_field="problem",
    answer_field="answer",
    record_id_field="problem_idx",
    constant_extra={"year": "2025"},
)


# Temporary compatibility with the flat schema read by
# ``alphaapollo.reasoning.eval.aime``. This recombines public and private data and must
# only be used as a consumer export, never as model-visible source data.
AIME_ALPHAAPOLLO_COLUMNS = ("id", "problem", "answer", "url", "year")


def to_aime_alphaapollo_rows(tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
    return [
        {
            "id": task.identity.source_record_id,
            "problem": task.public.statement,
            "answer": task.private.answer,
            "url": task.lineage.source_uri,
            "year": str(task.private.extra.get("year", "")),
        }
        for task in tasks
    ]


@dataclass(frozen=True, slots=True)
class AimeAlphaApolloTarget:
    """Compatibility target for the historical Reasoning AIME record shape."""

    target_id: ClassVar[str] = "aime_alphaapollo"
    file_suffix: ClassVar[str] = ".jsonl"
    emits_private: ClassVar[bool] = True

    def rows(self, tasks: Iterable[PreparedTask]) -> list[dict[str, Any]]:
        return to_aime_alphaapollo_rows(tasks)

    def write(self, rows: Sequence[Mapping[str, Any]], destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "".join(f"{json.dumps(dict(row), ensure_ascii=False)}\n" for row in rows),
            encoding="utf-8",
        )
        return destination
