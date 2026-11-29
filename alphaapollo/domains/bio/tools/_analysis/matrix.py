"""Normalized response matrix representation and numeric rounding primitive."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ResponseMatrix:
    """Normalized cells by genes: candidate and cell-context labels already resolved.

    Structural faults fail closed here, but numerically unusable values do not: deciding
    whether predicted cells are usable is exactly what ``anndata_qc`` is for, so a matrix
    that refused to hold them would leave that tool nothing to report.
    """

    gene_ids: tuple[str, ...]
    candidate_ids: tuple[str, ...]
    cell_context_ids: tuple[str, ...]
    values: tuple[tuple[float, ...], ...]
    candidate_order: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not self.gene_ids:
            raise ValueError("response matrix must have at least one gene")
        if len(set(self.gene_ids)) != len(self.gene_ids):
            raise ValueError("gene IDs must be unique")
        if any(not isinstance(gene, str) or not gene.strip() for gene in self.gene_ids):
            raise ValueError("gene IDs must be non-empty strings")
        cells = len(self.values)
        if cells == 0 and self.candidate_order is None:
            raise ValueError("response matrix must have at least one cell")
        if len(self.candidate_ids) != cells or len(self.cell_context_ids) != cells:
            raise ValueError("per-cell labels must match the number of rows")
        if any(not isinstance(name, str) or not name.strip() for name in self.candidate_ids):
            raise ValueError("candidate IDs must be non-empty strings")
        if self.candidate_order is not None:
            if (
                not self.candidate_order
                or len(set(self.candidate_order)) != len(self.candidate_order)
                or any(
                    not isinstance(name, str) or not name.strip() for name in self.candidate_order
                )
            ):
                raise ValueError("candidate_order must contain unique non-empty strings")
            if set(self.candidate_ids).difference(self.candidate_order):
                raise ValueError("matrix rows contain candidates outside candidate_order")
        width = len(self.gene_ids)
        if any(len(row) != width for row in self.values):
            raise ValueError("every cell row must span the full gene space")

    @property
    def is_finite(self) -> bool:
        return all(math.isfinite(value) for row in self.values for value in row)

    @property
    def ordered_candidate_ids(self) -> tuple[str, ...]:
        """Use manifest order when supplied, otherwise stable first occurrence."""

        if self.candidate_order is not None:
            return self.candidate_order
        return tuple(dict.fromkeys(self.candidate_ids))

    def rows_for(self, candidate_id: str) -> tuple[tuple[float, ...], ...]:
        return tuple(
            row
            for row, owner in zip(self.values, self.candidate_ids, strict=True)
            if owner == candidate_id
        )


def _round(value: float) -> float:
    """Keep artifacts stable across platforms without hiding a real difference."""

    if not math.isfinite(value):
        raise ValueError("computed a non-finite statistic")
    return round(value, 10) + 0.0
