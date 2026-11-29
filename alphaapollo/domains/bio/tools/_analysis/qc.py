"""Deterministic feature-axis lookup and per-candidate quality control."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from .matrix import ResponseMatrix, _round
from .schemas import (
    AnndataQcResult,
    AnndataQcRow,
    CandidateDisposition,
    FeatureLookupResult,
    FeatureLookupRow,
)


class FeatureCatalog:
    """Resolve requested feature IDs against the gene space actually present."""

    revision = "apollo-bio-feature-lookup-v1"

    def lookup(self, matrix: ResponseMatrix, feature_ids: Sequence[str]) -> Mapping[str, Any]:
        if not isinstance(matrix, ResponseMatrix):
            raise TypeError("matrix must be a ResponseMatrix")
        requested = tuple(feature_ids)
        if len(set(requested)) != len(requested):
            raise ValueError("feature_ids must be unique")
        if any(not isinstance(name, str) or not name.strip() for name in requested):
            raise ValueError("feature_ids must be non-empty strings")

        exact = set(matrix.gene_ids)
        folded: dict[str, list[str]] = {}
        for gene_id in matrix.gene_ids:
            folded.setdefault(gene_id.casefold(), []).append(gene_id)

        rows: list[FeatureLookupRow] = []
        for feature_id in requested:
            matches = () if feature_id in exact else folded.get(feature_id.casefold(), ())
            if feature_id in exact:
                rows.append(
                    FeatureLookupRow(
                        feature_id=feature_id, status="present", resolved_feature_id=feature_id
                    )
                )
            elif len(matches) == 1:
                rows.append(
                    FeatureLookupRow(
                        feature_id=feature_id, status="present", resolved_feature_id=matches[0]
                    )
                )
            elif matches:
                # Several gene IDs differ only by case; picking one would be a guess.
                rows.append(FeatureLookupRow(feature_id=feature_id, status="ambiguous"))
            else:
                rows.append(FeatureLookupRow(feature_id=feature_id, status="absent"))

        return FeatureLookupResult(
            rows=tuple(rows),
            requested_count=len(requested),
            present_count=sum(1 for row in rows if row.status == "present"),
            gene_count=len(matrix.gene_ids),
            catalog_revision=self.revision,
        ).model_dump(mode="json")


class QualityControl:
    """Decide whether predicted cells are numerically usable. Reads no labels."""

    revision = "apollo-bio-anndata-qc-v1"

    def summarize(self, matrix: ResponseMatrix) -> Mapping[str, Any]:
        if not isinstance(matrix, ResponseMatrix):
            raise TypeError("matrix must be a ResponseMatrix")

        rows: list[AnndataQcRow] = []
        dispositions: list[CandidateDisposition] = []
        warnings: list[str] = []
        total_missing = total_nonfinite = total_negative = 0
        for candidate_id in matrix.ordered_candidate_ids:
            cells = matrix.rows_for(candidate_id)
            if not cells:
                rows.append(
                    AnndataQcRow(
                        candidate_id=candidate_id,
                        cell_count=0,
                        mean_library_size=None,
                        median_library_size=None,
                        min_library_size=None,
                        mean_detected_genes=0.0,
                        empty_cell_count=0,
                        missing_fraction=0.0,
                        nonfinite_fraction=0.0,
                        negative_fraction=0.0,
                        failed_checks=("empty_cells",),
                    )
                )
                dispositions.append(
                    CandidateDisposition(candidate_id=candidate_id, status="failed")
                )
                warnings.append(f"{candidate_id}: no predicted cells")
                continue
            finite = [[value for value in cell if math.isfinite(value)] for cell in cells]
            nonfinite = sum(len(cell) - len(kept) for cell, kept in zip(cells, finite, strict=True))
            missing = sum(1 for cell in cells for value in cell if math.isnan(value))
            negative = sum(1 for value in _flatten(finite) if value < 0)
            total_missing += missing
            total_nonfinite += nonfinite
            total_negative += negative

            libraries = [_library_size(cell) for cell in finite]
            detected = [sum(1 for value in cell if value > 0) for cell in finite]
            empty = sum(1 for size in libraries if size <= 0)
            measured = len(cells) * len(matrix.gene_ids)

            failed: list[str] = []
            if nonfinite or any(not math.isfinite(size) for size in libraries):
                failed.append("nonfinite_values")
            if empty:
                failed.append("empty_cells")
            if negative:
                warnings.append(f"{candidate_id}: {negative} negative values")

            rows.append(
                AnndataQcRow(
                    candidate_id=candidate_id,
                    cell_count=len(cells),
                    mean_library_size=_summary(statistics.fmean, libraries),
                    median_library_size=_summary(statistics.median, libraries),
                    min_library_size=_summary(min, libraries),
                    mean_detected_genes=_round(statistics.fmean(detected)),
                    empty_cell_count=empty,
                    missing_fraction=_round(missing / measured),
                    nonfinite_fraction=_round(nonfinite / measured),
                    negative_fraction=_round(negative / measured),
                    failed_checks=tuple(failed),
                )
            )
            dispositions.append(
                CandidateDisposition(
                    candidate_id=candidate_id, status="failed" if failed else "passed"
                )
            )

        return AnndataQcResult(
            rows=tuple(rows),
            candidate_dispositions=tuple(dispositions),
            cell_count=len(matrix.values),
            gene_count=len(matrix.gene_ids),
            cell_context_ids=tuple(sorted(set(matrix.cell_context_ids))),
            missing_value_count=total_missing,
            nonfinite_value_count=total_nonfinite,
            negative_value_count=total_negative,
            warnings=tuple(warnings),
            usable=total_nonfinite == 0,
            profile_revision=self.revision,
        ).model_dump(mode="json")


def _flatten(rows: Iterable[Sequence[float]]) -> Iterator[float]:
    for row in rows:
        yield from row


def _library_size(cell: Sequence[float]) -> float:
    """Summing finite values can still overflow; report that instead of crashing."""

    try:
        return math.fsum(cell)
    except OverflowError:
        return math.inf


def _summary(reduce: Any, libraries: Sequence[float]) -> float | None:
    """An overflowed library size has no honest summary, so report it as absent."""

    value = reduce(libraries)
    return _round(value) if math.isfinite(value) else None
