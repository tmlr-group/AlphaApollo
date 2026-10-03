"""YAML bindings for the existing STATE analysis tools; no tool implementations."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from alphaapollo.common.execution.tools.bio import PathwayEnrichmentProfile
from alphaapollo.common.execution.tools.bio.database_retrieval import DatabaseRetrievalConfig
from alphaapollo.common.execution.tools.bio.research_protocol import (
    RESEARCH_TOOL_IDS,
    ResearchProtocolConfig,
)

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
    "bio_database_retrieve",
    "state_predict",
    "artifact_get",
    "response_analyze",
    "effect_to_hit_rank",
}


def effective_adaptive_tools(
    tool_ids: tuple[str, ...], research_protocol: ResearchProtocolConfig | None
) -> tuple[str, ...]:
    if research_protocol is None:
        if set(tool_ids).intersection(RESEARCH_TOOL_IDS):
            raise ValueError("research record tools require research_protocol")
        return tool_ids
    if "state_predict" not in tool_ids:
        raise ValueError("hypothesis_loop_v1 requires state_predict")
    if len(set(tool_ids)) != len(tool_ids):
        raise ValueError("research tools must be unique")
    unknown = set(tool_ids) - ADAPTIVE_TOOLS - set(RESEARCH_TOOL_IDS)
    if unknown:
        raise ValueError(f"unsupported adaptive tools: {sorted(unknown)!r}")
    return (*tool_ids, *(tool for tool in RESEARCH_TOOL_IDS if tool not in tool_ids))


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


def validate_adaptive_tools(
    tool_ids, analysis: AnalysisToolConfig | None, retrieval: DatabaseRetrievalConfig | None = None
) -> None:
    selected = set(tool_ids)
    if ("bio_database_retrieve" in selected) != (retrieval is not None):
        raise ValueError(
            "retrieval binding is required exactly when bio_database_retrieve is selected"
        )
    if "state_predict" not in selected or not selected.issubset(
        ADAPTIVE_TOOLS | set(RESEARCH_TOOL_IDS)
    ):
        raise ValueError(
            "adaptive tools must include state_predict and only supported analysis tools"
        )
    if bool(selected & ANALYSIS_TOOLS) != (analysis is not None):
        raise ValueError("analysis bindings are required exactly when analysis tools are selected")


class TargetScoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)

    method: Literal["train_ridge"] = "train_ridge"
    alphas: list[float] = Field(
        default_factory=lambda: [10.0 ** (-2 + 7 * i / 15) for i in range(16)], min_length=1
    )

    @model_validator(mode="after")
    def validate_alphas(self):
        if any(alpha <= 0 for alpha in self.alphas):
            raise ValueError("target-scoring alphas must be positive")
        return self
