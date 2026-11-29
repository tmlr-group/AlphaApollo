"""Deterministic Scanpy Wilcoxon differential expression over a normalized matrix."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .matrix import ResponseMatrix, _round
from .schemas import (
    CandidateDisposition,
    DifferentialExpressionResult,
    DifferentialExpressionRow,
    ToolUnavailableError,
)

# The one task-bound preprocessing recipe every differential-expression run applies.
_TARGET_SUM = 1e4


@dataclass(frozen=True, slots=True)
class DifferentialExpressionAnalyzer:
    """Scanpy's Wilcoxon rank-sum test against one task-bound basal reference.

    The basal matrix and the preprocessing recipe are composed in, never supplied by the
    model, so a caller cannot swap the control a candidate is compared against.
    """

    basal: ResponseMatrix
    revision: str = "apollo-bio-differential-expression-v1"
    backend: str = "scanpy_wilcoxon"
    min_cells: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.basal, ResponseMatrix):
            raise TypeError("basal must be a ResponseMatrix")
        if self.backend != "scanpy_wilcoxon":
            raise ValueError("scanpy_wilcoxon is the only accepted backend")
        if self.min_cells < 2:
            raise ValueError("the rank-sum test needs at least two cells per group")
        if not self.revision.strip():
            raise ValueError("differential-expression revision must be non-empty")
        if len(self.basal.values) < self.min_cells:
            raise ValueError("basal reference has too few cells")
        if not self.basal.is_finite:
            raise ValueError("basal reference contains non-finite values")

    def analyze(self, matrix: ResponseMatrix, *, top_n: int) -> Mapping[str, Any]:
        if not isinstance(matrix, ResponseMatrix):
            raise TypeError("matrix must be a ResponseMatrix")
        if matrix.gene_ids != self.basal.gene_ids:
            raise ValueError("response and basal gene spaces differ")
        if matrix.values and set(matrix.cell_context_ids) != set(self.basal.cell_context_ids):
            raise ValueError("response and basal cell contexts differ")
        if not matrix.is_finite:
            # QC exists to report this; testing on it would publish a meaningless statistic.
            raise ValueError("response contains non-finite values; run anndata_qc first")
        if top_n < 1:
            raise ValueError("top_n must be positive")

        rows: list[DifferentialExpressionRow] = []
        dispositions: list[CandidateDisposition] = []
        analyzable = tuple(
            candidate_id
            for candidate_id in matrix.ordered_candidate_ids
            if len(matrix.rows_for(candidate_id)) >= self.min_cells
        )
        ranked = self._rank_all(matrix, analyzable) if analyzable else {}
        excluded = 0
        for candidate_id in matrix.ordered_candidate_ids:
            cells = matrix.rows_for(candidate_id)
            if len(cells) < self.min_cells:
                dispositions.append(
                    CandidateDisposition(candidate_id=candidate_id, status="insufficient_cells")
                )
                continue
            scored, dropped = ranked[candidate_id]
            excluded += dropped
            selected = scored[:top_n]
            rows.extend(selected)
            if selected:
                status = "analyzed"
            elif dropped:
                # Losing every gene to a numerical fault is not a biological no-match.
                status = "backend_unusable"
            else:
                status = "no_match"
            dispositions.append(CandidateDisposition(candidate_id=candidate_id, status=status))

        return DifferentialExpressionResult(
            method=self.backend,
            method_revision=self.revision,
            rows=tuple(rows),
            candidate_dispositions=tuple(dispositions),
            basal_cell_count=len(self.basal.values),
            gene_count=len(self.basal.gene_ids),
            excluded_nonfinite_row_count=excluded,
        ).model_dump(mode="json")

    def _rank_all(
        self, matrix: ResponseMatrix, candidate_ids: tuple[str, ...]
    ) -> dict[str, tuple[list[DifferentialExpressionRow], int]]:
        """Rank every eligible candidate against control in one Scanpy invocation."""

        numpy, anndata, scanpy = _scanpy_stack()
        allowed = set(candidate_ids)
        positions = [
            index
            for index, candidate_id in enumerate(matrix.candidate_ids)
            if candidate_id in allowed
        ]
        treated = numpy.asarray([matrix.values[index] for index in positions], dtype=numpy.float32)
        control = numpy.asarray(self.basal.values, dtype=numpy.float32)
        adata = anndata.AnnData(X=numpy.vstack([treated, control]))
        adata.var_names = list(self.basal.gene_ids)
        adata.obs["group"] = [matrix.candidate_ids[index] for index in positions] + [
            "__apollo_control__"
        ] * len(control)
        adata.obs["group"] = adata.obs["group"].astype("category")

        scanpy.pp.normalize_total(adata, target_sum=_TARGET_SUM)
        scanpy.pp.log1p(adata)
        scanpy.tl.rank_genes_groups(
            adata,
            groupby="group",
            groups=list(candidate_ids),
            reference="__apollo_control__",
            method="wilcoxon",
            tie_correct=False,
        )

        ranked = adata.uns["rank_genes_groups"]
        return {candidate_id: self._records(candidate_id, ranked) for candidate_id in candidate_ids}

    @staticmethod
    def _records(
        candidate_id: str, ranked: Mapping[str, Any]
    ) -> tuple[list[DifferentialExpressionRow], int]:
        records: list[DifferentialExpressionRow] = []
        dropped = 0
        for gene_id, statistic, effect, adjusted in zip(
            ranked["names"][candidate_id],
            ranked["scores"][candidate_id],
            ranked["logfoldchanges"][candidate_id],
            ranked["pvals_adj"][candidate_id],
            strict=True,
        ):
            effect_size, statistic_value = float(effect), float(statistic)
            if not (math.isfinite(effect_size) and math.isfinite(statistic_value)):
                # A fabricated number would be worse than an absent row.
                dropped += 1
                continue
            if effect_size == 0.0:
                continue
            records.append(
                DifferentialExpressionRow(
                    candidate_id=candidate_id,
                    gene_id=str(gene_id),
                    effect_size=_round(effect_size),
                    statistic=_round(statistic_value),
                    adjusted_p_value=_bounded_p_value(adjusted),
                    direction="up" if effect_size > 0 else "down",
                )
            )

        # A rank-sum statistic saturates once two small groups separate completely, so
        # effect size breaks those ties before the gene ID makes the order arbitrary.
        records.sort(
            key=lambda row: (
                -abs(row.statistic),
                -abs(row.effect_size),
                1.0 if row.adjusted_p_value is None else row.adjusted_p_value,
                row.gene_id,
            )
        )
        return records, dropped


def _scanpy_stack() -> tuple[Any, Any, Any]:
    try:
        import anndata
        import numpy
        import scanpy
    except ImportError as exc:
        raise ToolUnavailableError("differential expression needs the optional bio extra") from exc
    return numpy, anndata, scanpy


def _bounded_p_value(value: Any) -> float | None:
    number = float(value)
    if not math.isfinite(number):
        return None
    return _round(min(1.0, max(0.0, number)))
