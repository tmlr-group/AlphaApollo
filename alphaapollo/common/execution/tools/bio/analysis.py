"""Deterministic feature lookup, QC, differential expression, and pathway enrichment.

Pure domain algorithms over a normalized :class:`ResponseMatrix`.  Reading a raw STATE
H5AD is deliberately not here: its obs columns and control label are task bindings that
belong behind the shared response-matrix boundary (`BIO-PR-11`), so these algorithms
consume the normalized representation instead of defining a competing file schema.
Artifact resolution, sandbox policy, receipts, and host paths never appear here either.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from alphaapollo.common.execution.tools.registry import normalize_integer_argument

_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

# The one task-bound preprocessing recipe every differential-expression run applies.
_TARGET_SUM = 1e4


class ToolUnavailableError(RuntimeError):
    """An optional scientific dependency is absent, so the tool cannot run at all."""


# --- model-visible requests ---------------------------------------------------------


class FeatureLookupInput(BaseModel):
    """Features are task-visible IDs, never paths or patterns."""

    model_config = _STRICT

    response_manifest_artifact_id: str = Field(
        min_length=1,
        description=(
            "Granted response manifest ID from the task or state_predict; not a matrix ID, "
            "analysis artifact ID or path."
        ),
    )
    feature_ids: list[str] = Field(
        min_length=1,
        max_length=100,
        description=(
            "Distinct exact task-visible gene/feature IDs to check on this matrix's feature axis."
        ),
    )

    @model_validator(mode="after")
    def unique_features(self) -> FeatureLookupInput:
        if len(self.feature_ids) != len(set(self.feature_ids)):
            raise ValueError("feature_ids must be unique")
        return self


class AnndataQcInput(BaseModel):
    """The matrix is resolved from the manifest by the runner."""

    model_config = _STRICT

    response_manifest_artifact_id: str = Field(
        min_length=1,
        description=(
            "Granted response manifest ID from the task or state_predict; its matrix is resolved "
            "by the runner."
        ),
    )


class DifferentialExpressionInput(BaseModel):
    """The basal reference and backend are bound by composition."""

    model_config = _STRICT

    response_manifest_artifact_id: str = Field(
        min_length=1,
        description=(
            "Granted response manifest ID from the task or state_predict; identifies perturbation"
            " cells and their bound control reference."
        ),
    )
    top_n: Annotated[int, BeforeValidator(normalize_integer_argument)] = Field(
        default=100,
        ge=1,
        le=500,
        description=(
            "Maximum retained differential-expression rows per candidate. Downstream enrichment "
            "uses these retained rows; omission uses 100 unless the experiment requires an "
            "explicit value."
        ),
    )


class PathwayEnrichInput(BaseModel):
    """Model-visible input; the gene-set profile is bound by composition."""

    model_config = _STRICT

    differential_expression_artifact_id: str = Field(
        min_length=1,
        description=(
            "artifact.id returned by differential_expression "
            "(kind=differential_expression_evidence); not a response manifest, matrix or sandbox "
            "receipt ID."
        ),
    )
    top_n: Annotated[int, BeforeValidator(normalize_integer_argument)] = Field(
        default=10,
        ge=1,
        le=100,
        description=(
            "Maximum displayed enriched-pathway rows per candidate. Gene sets and enrichment "
            "method are bound by the runner; omission uses 10 unless the experiment requires an "
            "explicit value."
        ),
    )


# --- bounded results ----------------------------------------------------------------


class CandidateDisposition(BaseModel):
    """One explicit outcome per candidate, so absence is never silent."""

    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    status: str = Field(min_length=1)


def _dispositioned_candidates(
    dispositions: Sequence[CandidateDisposition], allowed: set[str]
) -> set[str]:
    candidate_ids = [row.candidate_id for row in dispositions]
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate dispositions must be unique")
    unknown = {row.status for row in dispositions}.difference(allowed)
    if unknown:
        raise ValueError(f"unknown candidate disposition status: {sorted(unknown)!r}")
    return set(candidate_ids)


class FeatureLookupRow(BaseModel):
    model_config = _STRICT

    feature_id: str = Field(min_length=1)
    status: Literal["present", "absent", "ambiguous"]
    resolved_feature_id: str | None = None

    @model_validator(mode="after")
    def only_present_resolves(self) -> FeatureLookupRow:
        if (self.status == "present") != (self.resolved_feature_id is not None):
            raise ValueError("only a present feature carries a resolved_feature_id")
        return self


class FeatureLookupResult(BaseModel):
    model_config = _STRICT

    rows: tuple[FeatureLookupRow, ...] = Field(min_length=1)
    requested_count: int = Field(ge=1)
    present_count: int = Field(ge=0)
    gene_count: int = Field(ge=1)
    catalog_revision: str = Field(min_length=1)

    @model_validator(mode="after")
    def counts_match_rows(self) -> FeatureLookupResult:
        if self.requested_count != len(self.rows):
            raise ValueError("requested_count must match the number of rows")
        if self.present_count != sum(row.status == "present" for row in self.rows):
            raise ValueError("present_count must match the present rows")
        if len({row.feature_id for row in self.rows}) != len(self.rows):
            raise ValueError("feature rows must be unique")
        return self


class AnndataQcRow(BaseModel):
    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    cell_count: int = Field(ge=0)
    mean_library_size: float | None = None
    median_library_size: float | None = None
    min_library_size: float | None = None
    mean_detected_genes: float = Field(ge=0.0)
    empty_cell_count: int = Field(ge=0)
    missing_fraction: float = Field(ge=0.0, le=1.0)
    nonfinite_fraction: float = Field(ge=0.0, le=1.0)
    negative_fraction: float = Field(ge=0.0, le=1.0)
    failed_checks: tuple[Literal["nonfinite_values", "empty_cells"], ...]


class AnndataQcResult(BaseModel):
    model_config = _STRICT

    rows: tuple[AnndataQcRow, ...] = Field(min_length=1)
    candidate_dispositions: tuple[CandidateDisposition, ...] = Field(min_length=1)
    cell_count: int = Field(ge=0)
    gene_count: int = Field(ge=1)
    cell_context_ids: tuple[str, ...]
    missing_value_count: int = Field(ge=0)
    nonfinite_value_count: int = Field(ge=0)
    negative_value_count: int = Field(ge=0)
    warnings: tuple[str, ...]
    usable: bool
    profile_revision: str = Field(min_length=1)

    @model_validator(mode="after")
    def rows_and_dispositions_agree(self) -> AnndataQcResult:
        _dispositioned_candidates(self.candidate_dispositions, {"passed", "failed"})
        row_ids = tuple(row.candidate_id for row in self.rows)
        if row_ids != tuple(row.candidate_id for row in self.candidate_dispositions):
            raise ValueError("QC rows and dispositions must cover the same ordered candidates")
        if len(set(row_ids)) != len(row_ids):
            raise ValueError("QC rows must be unique per candidate")
        if sum(row.cell_count for row in self.rows) != self.cell_count:
            raise ValueError("QC row cell counts must sum to cell_count")
        return self


class DifferentialExpressionRow(BaseModel):
    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    gene_id: str = Field(min_length=1)
    effect_size: float
    statistic: float
    adjusted_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    direction: Literal["up", "down"]

    @model_validator(mode="after")
    def direction_follows_effect(self) -> DifferentialExpressionRow:
        if (self.effect_size > 0.0) != (self.direction == "up"):
            raise ValueError("direction must follow the sign of effect_size")
        return self


class DifferentialExpressionResult(BaseModel):
    model_config = _STRICT

    method: str = Field(min_length=1)
    method_revision: str = Field(min_length=1)
    rows: tuple[DifferentialExpressionRow, ...]
    candidate_dispositions: tuple[CandidateDisposition, ...] = Field(min_length=1)
    basal_cell_count: int = Field(ge=2)
    gene_count: int = Field(ge=1)
    excluded_nonfinite_row_count: int = Field(ge=0)

    @model_validator(mode="after")
    def rows_have_dispositions(self) -> DifferentialExpressionResult:
        known = _dispositioned_candidates(
            self.candidate_dispositions,
            {"analyzed", "no_match", "insufficient_cells", "backend_unusable"},
        )
        if not {row.candidate_id for row in self.rows}.issubset(known):
            raise ValueError("every differential-expression row needs a candidate disposition")
        if len({(row.candidate_id, row.gene_id) for row in self.rows}) != len(self.rows):
            raise ValueError("differential-expression rows must be unique per candidate and gene")
        return self


class PathwayEnrichRow(BaseModel):
    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    pathway_id: str = Field(min_length=1)
    direction: Literal["up", "down"]
    score: float
    adjusted_p_value: float | None = Field(default=None, ge=0.0, le=1.0)
    overlap_count: int = Field(ge=1)
    selected_gene_count: int = Field(ge=1)
    pathway_gene_count: int = Field(ge=1)
    leading_edge_gene_ids: tuple[str, ...] = Field(min_length=1)


class PathwayEnrichResult(BaseModel):
    model_config = _STRICT

    rows: tuple[PathwayEnrichRow, ...]
    candidate_dispositions: tuple[CandidateDisposition, ...] = Field(min_length=1)
    gene_set_revision: str = Field(min_length=1)
    universe_gene_count: int = Field(ge=2)
    genes_per_direction: int = Field(ge=1)

    @model_validator(mode="after")
    def rows_have_dispositions(self) -> PathwayEnrichResult:
        known = _dispositioned_candidates(
            self.candidate_dispositions,
            {"matched", "no_match", "insufficient_cells", "backend_unusable"},
        )
        if not {row.candidate_id for row in self.rows}.issubset(known):
            raise ValueError("every pathway row needs a candidate disposition")
        keys = {(row.candidate_id, row.pathway_id, row.direction) for row in self.rows}
        if len(keys) != len(self.rows):
            raise ValueError("pathway rows must be unique per candidate, pathway, and direction")
        return self


# --- the decoded matrix -------------------------------------------------------------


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


# --- feature lookup -----------------------------------------------------------------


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


# --- quality control ----------------------------------------------------------------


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


# --- differential expression --------------------------------------------------------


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


def _round(value: float) -> float:
    """Keep artifacts stable across platforms without hiding a real difference."""

    if not math.isfinite(value):
        raise ValueError("computed a non-finite statistic")
    return round(value, 10) + 0.0


# --- pathway enrichment -------------------------------------------------------------


@dataclass(frozen=True, slots=True, init=False)
class PathwayEnrichmentProfile:
    """One task-bound gene-set collection and enrichment policy."""

    revision: str
    gene_sets: Mapping[str, frozenset[str]]
    universe_gene_ids: frozenset[str]
    genes_per_direction: int
    min_overlap: int

    def __init__(
        self,
        *,
        revision: str,
        gene_sets: Mapping[str, Iterable[str]],
        universe_gene_ids: Iterable[str],
        genes_per_direction: int = 50,
        min_overlap: int = 1,
    ) -> None:
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("pathway profile revision must be non-empty")
        if isinstance(genes_per_direction, bool) or not isinstance(genes_per_direction, int):
            raise TypeError("genes_per_direction must be an int")
        if isinstance(min_overlap, bool) or not isinstance(min_overlap, int):
            raise TypeError("min_overlap must be an int")
        if genes_per_direction < 1 or min_overlap < 1:
            raise ValueError("pathway profile limits must be positive")

        universe = frozenset(universe_gene_ids)
        if len(universe) < 2 or any(
            not isinstance(gene, str) or not gene.strip() for gene in universe
        ):
            raise ValueError("pathway profile universe must contain at least two gene IDs")

        normalized: dict[str, frozenset[str]] = {}
        for pathway_id, raw_genes in gene_sets.items():
            if not isinstance(pathway_id, str) or not pathway_id.strip():
                raise ValueError("pathway IDs must be non-empty strings")
            genes = frozenset(raw_genes)
            if not genes or any(not isinstance(gene, str) or not gene.strip() for gene in genes):
                raise ValueError(f"pathway {pathway_id!r} must contain non-empty gene IDs")
            unknown = genes.difference(universe)
            if unknown:
                raise ValueError(f"pathway {pathway_id!r} contains genes outside the task universe")
            normalized[pathway_id] = genes
        if not normalized:
            raise ValueError("pathway profile must contain at least one gene set")

        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "gene_sets", MappingProxyType(normalized))
        object.__setattr__(self, "universe_gene_ids", universe)
        object.__setattr__(self, "genes_per_direction", genes_per_direction)
        object.__setattr__(self, "min_overlap", min_overlap)

    def to_payload(self) -> dict[str, Any]:
        """Return the strict JSON profile staged into the analysis sandbox."""

        return {
            "revision": self.revision,
            "gene_sets": {
                pathway_id: sorted(genes) for pathway_id, genes in self.gene_sets.items()
            },
            "universe_gene_ids": sorted(self.universe_gene_ids),
            "genes_per_direction": self.genes_per_direction,
            "min_overlap": self.min_overlap,
        }


class PathwayEnricher:
    """Run task-bound over-representation analysis without hidden model inputs."""

    def __init__(self, profile: PathwayEnrichmentProfile) -> None:
        if not isinstance(profile, PathwayEnrichmentProfile):
            raise TypeError("profile must be a PathwayEnrichmentProfile")
        self._profile = profile

    @property
    def revision(self) -> str:
        return self._profile.revision

    def enrich(self, payload: Any, *, top_n: int) -> Mapping[str, Any]:
        candidate_dispositions, rows = _differential_expression_input(payload)
        universe = self._profile.universe_gene_ids
        if {row[1] for row in rows}.difference(universe):
            raise ValueError("differential-expression genes are outside the task universe")

        by_candidate: dict[str, list[tuple[str, float]]] = {
            candidate_id: [] for candidate_id in candidate_dispositions
        }
        for candidate_id, gene_id, effect_size in rows:
            by_candidate[candidate_id].append((gene_id, effect_size))

        output_rows: list[PathwayEnrichRow] = []
        dispositions: list[CandidateDisposition] = []
        for candidate_id, upstream_status in candidate_dispositions.items():
            if upstream_status in {"insufficient_cells", "backend_unusable"}:
                dispositions.append(
                    CandidateDisposition(candidate_id=candidate_id, status=upstream_status)
                )
                continue
            candidate_rows = self._candidate_rows(
                candidate_id,
                by_candidate[candidate_id],
                universe,
            )
            candidate_rows.sort(
                key=lambda row: (
                    1.0 if row.adjusted_p_value is None else row.adjusted_p_value,
                    -abs(row.score),
                    row.pathway_id,
                    row.direction,
                )
            )
            selected = candidate_rows[:top_n]
            output_rows.extend(selected)
            dispositions.append(
                CandidateDisposition(
                    candidate_id=candidate_id,
                    status="matched" if selected else "no_match",
                )
            )

        return PathwayEnrichResult(
            rows=tuple(output_rows),
            candidate_dispositions=tuple(dispositions),
            gene_set_revision=self._profile.revision,
            universe_gene_count=len(universe),
            genes_per_direction=self._profile.genes_per_direction,
        ).model_dump(mode="json")

    def _candidate_rows(
        self,
        candidate_id: str,
        effects: Sequence[tuple[str, float]],
        universe: frozenset[str],
    ) -> list[PathwayEnrichRow]:
        ranked = {
            "up": sorted(
                ((gene, value) for gene, value in effects if value > 0),
                key=lambda item: (-item[1], item[0]),
            )[: self._profile.genes_per_direction],
            "down": sorted(
                ((gene, value) for gene, value in effects if value < 0),
                key=lambda item: (item[1], item[0]),
            )[: self._profile.genes_per_direction],
        }
        records: list[PathwayEnrichRow] = []
        for direction, selected_rows in ranked.items():
            if not selected_rows:
                continue
            selected = tuple(gene for gene, _ in selected_rows)
            raw: list[dict[str, Any]] = []
            for pathway_id, declared_genes in self._profile.gene_sets.items():
                pathway_genes = declared_genes.intersection(universe)
                leading_edge = tuple(gene for gene in selected if gene in pathway_genes)
                if len(leading_edge) < self._profile.min_overlap:
                    continue
                p_value = _hypergeometric_tail(
                    population=len(universe),
                    successes=len(pathway_genes),
                    draws=len(selected),
                    observed=len(leading_edge),
                )
                raw.append(
                    {
                        "candidate_id": candidate_id,
                        "pathway_id": pathway_id,
                        "direction": direction,
                        "p_value": p_value,
                        "overlap_count": len(leading_edge),
                        "selected_gene_count": len(selected),
                        "pathway_gene_count": len(pathway_genes),
                        "leading_edge_gene_ids": leading_edge,
                    }
                )
            _add_bh_adjustment(raw)
            sign = 1.0 if direction == "up" else -1.0
            for record in raw:
                adjusted = record.pop("adjusted_p_value")
                del record["p_value"]
                records.append(
                    PathwayEnrichRow(
                        **record,
                        adjusted_p_value=_round(adjusted),
                        score=_round(
                            sign * -math.log10(max(adjusted, float.fromhex("0x1.0p-1022")))
                        ),
                    )
                )
        return records


def _differential_expression_input(
    payload: Any,
) -> tuple[dict[str, str], tuple[tuple[str, str, float], ...]]:
    """Read the ordered candidate coverage and effect rows a DE artifact must carry."""

    if (
        not isinstance(payload, Mapping)
        or payload.get("kind") != "differential_expression_evidence"
    ):
        raise ValueError("artifact must be differential_expression_evidence")
    data = payload.get("data")
    if not isinstance(data, Mapping):
        raise ValueError("differential-expression artifact data must be an object")

    raw_dispositions = data.get("candidate_dispositions")
    if (
        not isinstance(raw_dispositions, Sequence)
        or isinstance(raw_dispositions, (str, bytes))
        or not raw_dispositions
    ):
        raise ValueError("differential-expression artifact must carry candidate dispositions")
    candidate_dispositions: dict[str, str] = {}
    for raw in raw_dispositions:
        if not isinstance(raw, Mapping):
            raise ValueError("candidate dispositions must be objects")
        candidate_id = raw.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("disposition candidate_id must be a non-empty string")
        status = raw.get("status")
        if status not in {"analyzed", "no_match", "insufficient_cells", "backend_unusable"}:
            raise ValueError("candidate disposition status is invalid")
        if candidate_id in candidate_dispositions:
            raise ValueError("candidate dispositions must be unique")
        candidate_dispositions[candidate_id] = status

    raw_rows = data.get("rows")
    if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
        raise ValueError("differential-expression rows must be an array")

    parsed: list[tuple[str, str, float]] = []
    seen: set[tuple[str, str]] = set()
    for raw in raw_rows:
        if not isinstance(raw, Mapping):
            raise ValueError("differential-expression rows must be objects")
        candidate_id = raw.get("candidate_id")
        gene_id = raw.get("gene_id")
        effect_size = raw.get("effect_size")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string")
        if not isinstance(gene_id, str) or not gene_id.strip():
            raise ValueError("gene_id must be a non-empty string")
        if (
            isinstance(effect_size, bool)
            or not isinstance(effect_size, (int, float))
            or not math.isfinite(effect_size)
        ):
            raise ValueError("effect_size must be finite")
        key = (candidate_id, gene_id)
        if key in seen:
            raise ValueError("differential-expression rows must be unique per candidate/gene")
        seen.add(key)
        parsed.append((candidate_id, gene_id, float(effect_size)))

    if not {candidate_id for candidate_id, _, _ in parsed}.issubset(candidate_dispositions):
        raise ValueError("a differential-expression row has no candidate disposition")
    return candidate_dispositions, tuple(parsed)


def _log_combination(total: int, selected: int) -> float:
    if selected < 0 or selected > total:
        return -math.inf
    return math.lgamma(total + 1) - math.lgamma(selected + 1) - math.lgamma(total - selected + 1)


def _hypergeometric_tail(*, population: int, successes: int, draws: int, observed: int) -> float:
    upper = min(successes, draws)
    logs = [
        _log_combination(successes, overlap)
        + _log_combination(population - successes, draws - overlap)
        - _log_combination(population, draws)
        for overlap in range(observed, upper + 1)
    ]
    finite = [value for value in logs if math.isfinite(value)]
    if not finite:
        raise ValueError("invalid hypergeometric parameters")
    peak = max(finite)
    return min(1.0, math.exp(peak) * sum(math.exp(value - peak) for value in finite))


def _add_bh_adjustment(records: list[dict[str, Any]]) -> None:
    ordered = sorted(enumerate(records), key=lambda item: (item[1]["p_value"], item[0]))
    adjusted = 1.0
    total = len(ordered)
    for reverse_rank, (index, record) in enumerate(reversed(ordered), start=1):
        rank = total - reverse_rank + 1
        adjusted = min(adjusted, record["p_value"] * total / rank)
        records[index]["adjusted_p_value"] = min(1.0, adjusted)


__all__ = [
    "AnndataQcInput",
    "AnndataQcResult",
    "CandidateDisposition",
    "DifferentialExpressionAnalyzer",
    "DifferentialExpressionInput",
    "DifferentialExpressionResult",
    "FeatureCatalog",
    "FeatureLookupInput",
    "FeatureLookupResult",
    "PathwayEnricher",
    "PathwayEnrichInput",
    "PathwayEnrichmentProfile",
    "PathwayEnrichResult",
    "QualityControl",
    "ResponseMatrix",
    "ToolUnavailableError",
]
