"""Composition helpers routing Bio analysis through the canonical sandbox."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.sandbox.base import BIO_TOOL_SANDBOX_PROFILE
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.bio.analysis import (
    AnndataQcResult,
    DifferentialExpressionResult,
    FeatureLookupResult,
    PathwayEnrichmentProfile,
    PathwayEnrichResult,
)
from alphaapollo.common.execution.tools.bio.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)

ANALYSIS_TOOL_IDS = frozenset(
    {"feature_lookup", "anndata_qc", "differential_expression", "pathway_enrich"}
)
_MATRIX_TYPE = "application/x-anndata+h5ad"
_JSON_TYPE = "application/vnd.alphaapollo.bio+json"
_PROFILE_TYPE = "application/vnd.alphaapollo.bio.pathway-profile+json"
_ENTRYPOINT = "/opt/alphaapollo-bio/container_entrypoint.py"
_MAX_MATRIX_BYTES = 16 * 1024 * 1024 * 1024
_MAX_JSON_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class BioAnalysisSandboxSuite:
    """Four fixed operations sharing one image, policy, and task binding."""

    sandboxes: Mapping[str, BioToolSandbox]
    pathway_profile_artifact: ArtifactRef
    candidate_column: str
    cell_context_column: str
    control_label: str

    def __post_init__(self) -> None:
        if set(self.sandboxes) != ANALYSIS_TOOL_IDS:
            raise ValueError("analysis sandbox suite must bind every analysis operation")
        if any(self.sandboxes[tool_id].tool_id != tool_id for tool_id in ANALYSIS_TOOL_IDS):
            raise ValueError("analysis sandbox suite contains a mismatched tool binding")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.candidate_column, self.cell_context_column, self.control_label)
        ):
            raise ValueError("analysis task bindings must be non-empty strings")
        object.__setattr__(self, "sandboxes", MappingProxyType(dict(self.sandboxes)))

    def execute(
        self,
        *,
        tool_id: str,
        request: ToolRequest,
        context: ExecutionContext,
        primary_artifact: ArtifactRef,
        candidate_ids: tuple[str, ...],
        model_arguments: Mapping[str, Any],
    ) -> ToolResponse:
        if tool_id not in ANALYSIS_TOOL_IDS:
            raise ValueError("unknown analysis tool")
        arguments = dict(model_arguments)
        inputs: dict[str, ArtifactRef]
        if tool_id == "pathway_enrich":
            inputs = {
                "differential_expression": primary_artifact,
                "pathway_profile": self.pathway_profile_artifact,
            }
        else:
            arguments.update(
                candidate_column=self.candidate_column,
                cell_context_column=self.cell_context_column,
                control_label=self.control_label,
                candidate_ids=list(candidate_ids),
            )
            inputs = {"matrix": primary_artifact}
        internal_request = ToolRequest(
            call_id=request.call_id,
            tool_id=tool_id,
            source=request.source,
            arguments=arguments,
        )
        return self.sandboxes[tool_id].execute(
            request=internal_request,
            context=context,
            input_artifacts=inputs,
        )


def create_analysis_sandbox_suite(
    *,
    image: str,
    artifact_store: ArtifactStore,
    pathway_profile: PathwayEnrichmentProfile,
    candidate_column: str,
    cell_context_column: str,
    control_label: str,
    manager: SandboxManager | None = None,
    captured: bool = False,
    max_result_bytes: int = 1024 * 1024,
) -> BioAnalysisSandboxSuite:
    """Build all fixed analysis bindings from one digest-pinned image."""

    if not isinstance(pathway_profile, PathwayEnrichmentProfile):
        raise TypeError("pathway_profile must be a PathwayEnrichmentProfile")
    profile_artifact = artifact_store.ref(
        artifact_store.put(
            json.dumps(
                pathway_profile.to_payload(),
                sort_keys=True,
                separators=(",", ":"),
            ).encode(),
            type_=_PROFILE_TYPE,
            created_by="apollo-bio:analysis-composition",
        )
    )
    result_models = {
        "feature_lookup": FeatureLookupResult,
        "anndata_qc": AnndataQcResult,
        "differential_expression": DifferentialExpressionResult,
        "pathway_enrich": PathwayEnrichResult,
    }
    sandboxes: dict[str, BioToolSandbox] = {}
    for tool_id, result_model in result_models.items():
        if tool_id == "pathway_enrich":
            inputs = {
                "differential_expression": StagedInput(
                    "differential_expression",
                    "inputs/differential-expression.json",
                    _JSON_TYPE,
                    _MAX_JSON_BYTES,
                ),
                "pathway_profile": StagedInput(
                    "pathway_profile",
                    "inputs/pathway-profile.json",
                    _PROFILE_TYPE,
                    _MAX_JSON_BYTES,
                ),
            }
        else:
            inputs = {
                "matrix": StagedInput(
                    "matrix",
                    "inputs/response.h5ad",
                    _MATRIX_TYPE,
                    _MAX_MATRIX_BYTES,
                )
            }
        binding = BioSandboxToolBinding(
            tool_id=tool_id,
            image=image,
            entrypoint=("/opt/arc-state/bin/python", _ENTRYPOINT, "{request}", "{result}"),
            inputs=inputs,
            outputs={},
            profile=BIO_TOOL_SANDBOX_PROFILE,
            result_model=result_model,
            captured=captured,
            max_result_bytes=max_result_bytes,
        )
        sandboxes[tool_id] = BioToolSandbox(
            binding,
            artifact_store=artifact_store,
            manager=manager,
        )
    return BioAnalysisSandboxSuite(
        sandboxes=sandboxes,
        pathway_profile_artifact=profile_artifact,
        candidate_column=candidate_column,
        cell_context_column=cell_context_column,
        control_label=control_label,
    )
