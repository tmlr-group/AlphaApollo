"""Strict Pydantic request/result schemas and errors for Apollo-Bio analysis tools."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

try:
    from alphaapollo.tool_execution.tools.registry import normalize_integer_argument
except ModuleNotFoundError:  # Standalone Bio container copies only /opt/alphaapollo-bio/.

    def normalize_integer_argument(value: Any) -> Any:
        return int(value) if isinstance(value, float) and value.is_integer() else value


_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ToolUnavailableError(RuntimeError):
    """An optional scientific dependency is absent, so the tool cannot run at all."""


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
