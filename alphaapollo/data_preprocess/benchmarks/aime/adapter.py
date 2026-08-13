"""AIME snapshots as declarative benchmarks.

The 2024 and 2026 raw files still sit under ``alphaapollo.reasoning.eval.data`` because
``learning/text_opt`` reads them by relative path; only the *prepared* artifact moves
here. Relocating those two snapshots is a separate change. Newly vendored snapshots go
under ``alphaapollo.data_preprocess.raw``.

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

from alphaapollo.data_preprocess.benchmarks.base import TabularBenchmark

__all__ = ["AIME2024_30", "AIME2025_30", "AIME2026_30"]

_RAW_PACKAGE = "alphaapollo.reasoning.eval.data"
_VENDORED_RAW_PACKAGE = "alphaapollo.data_preprocess.benchmarks.aime.snapshots"
_AIME_ANSWER_SPACE = {"kind": "integer", "min": 0, "max": 999}
# The competition problems are the MAA's regardless of who repackages them.
_MAA = "MAA AMC"

AIME2024_30 = TabularBenchmark(
    source_id="aime2024_30",
    raw_package=_RAW_PACKAGE,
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
    raw_package=_RAW_PACKAGE,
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
    raw_package=_VENDORED_RAW_PACKAGE,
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
