"""YAML bindings for the existing STATE analysis tools; no tool implementations."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.common.execution.bio.target_scoring import (
    TargetScoringConfig as TargetScoringConfig,
)
from alphaapollo.common.execution.tools.bio import PathwayEnrichmentProfile

ANALYSIS_TOOLS = frozenset(
    {
        "response_matrix_inspect",
        "feature_lookup",
        "anndata_qc",
        "differential_expression",
        "pathway_enrich",
    }
)
ADAPTIVE_TOOLS = ANALYSIS_TOOLS | {
    "state_predict",
    "artifact_get",
    "response_analyze",
    "effect_to_hit_rank",
}


class AnalysisToolConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    image: str = Field(pattern=r"^.+@sha256:[a-f0-9]{64}$")
    candidate_column: str = Field(min_length=1)
    cell_context_column: str = Field(min_length=1)
    control_label: str = Field(min_length=1)
    pathway_profile: dict[str, Any]
    max_result_bytes: int = Field(default=1024 * 1024, gt=0)

    @model_validator(mode="after")
    def validate_profile(self):
        PathwayEnrichmentProfile(**self.pathway_profile)
        return self


def validate_adaptive_tools(tool_ids, analysis: AnalysisToolConfig | None) -> None:
    selected = set(tool_ids)
    if "state_predict" not in selected or not selected.issubset(ADAPTIVE_TOOLS):
        raise ValueError(
            "adaptive tools must include state_predict and only supported analysis tools"
        )
    if bool(selected & ANALYSIS_TOOLS) != (analysis is not None):
        raise ValueError("analysis bindings are required exactly when analysis tools are selected")
