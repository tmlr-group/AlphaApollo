"""Composition of RDKit evidence tools with the canonical Bio sandbox."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.sandbox.base import BIO_TOOL_SANDBOX_PROFILE
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.tools.bio.chemistry import (
    ChemistryCatalog,
    CompoundProfileInput,
    CompoundProfileResult,
    CompoundSimilarityInput,
    CompoundSimilarityResult,
)
from alphaapollo.common.execution.tools.bio.sandbox import (
    BioSandboxToolBinding,
    BioToolSandbox,
    StagedInput,
)

CHEMISTRY_TOOL_IDS = frozenset({"compound_profile", "compound_similarity"})
_CATALOG_TYPE = "application/vnd.alphaapollo.bio.chemical-catalog+json"
_ENTRYPOINT = "/opt/alphaapollo-bio/container_entrypoint.py"


@dataclass(frozen=True, slots=True)
class BioChemistrySandboxSuite:
    sandboxes: Mapping[str, BioToolSandbox]
    catalog_artifact: ArtifactRef

    def __post_init__(self) -> None:
        if set(self.sandboxes) != CHEMISTRY_TOOL_IDS:
            raise ValueError("chemistry sandbox suite must bind every chemistry operation")
        if any(self.sandboxes[tool_id].tool_id != tool_id for tool_id in CHEMISTRY_TOOL_IDS):
            raise ValueError("chemistry sandbox suite contains a mismatched tool binding")
        object.__setattr__(self, "sandboxes", MappingProxyType(dict(self.sandboxes)))

    def execute(
        self,
        *,
        tool_id: str,
        request: ToolRequest,
        context: ExecutionContext,
    ) -> ToolResponse:
        if tool_id not in CHEMISTRY_TOOL_IDS:
            raise ValueError("unknown chemistry tool")
        if request.tool_id != tool_id:
            raise ValueError("request tool ID does not match selected chemistry tool")
        input_model = (
            CompoundProfileInput if tool_id == "compound_profile" else CompoundSimilarityInput
        )
        arguments = input_model.model_validate(request.arguments).model_dump(mode="json")
        internal_request = ToolRequest(
            call_id=request.call_id,
            tool_id=request.tool_id,
            source=request.source,
            arguments=arguments,
        )
        return self.sandboxes[tool_id].execute(
            request=internal_request,
            context=context,
            input_artifacts={"chemical_catalog": self.catalog_artifact},
        )


def create_chemistry_sandbox_suite(
    *,
    image: str,
    artifact_store: ArtifactStore,
    catalog: ChemistryCatalog,
    manager: SandboxManager | None = None,
    captured: bool = False,
) -> BioChemistrySandboxSuite:
    """Bind one label-free chemical catalog to two fixed RDKit operations."""

    if not isinstance(catalog, ChemistryCatalog):
        raise TypeError("catalog must be a ChemistryCatalog")
    catalog_artifact = artifact_store.ref(
        artifact_store.put(
            json.dumps(catalog.to_payload(), sort_keys=True, separators=(",", ":")).encode(),
            type_=_CATALOG_TYPE,
            created_by="apollo-bio:chemistry-composition",
        )
    )
    result_models = {
        "compound_profile": CompoundProfileResult,
        "compound_similarity": CompoundSimilarityResult,
    }
    sandboxes = {}
    for tool_id, result_model in result_models.items():
        binding = BioSandboxToolBinding(
            tool_id=tool_id,
            image=image,
            entrypoint=("/usr/local/bin/python", _ENTRYPOINT, "{request}", "{result}"),
            inputs={
                "chemical_catalog": StagedInput(
                    "chemical_catalog",
                    "inputs/chemical-catalog.json",
                    _CATALOG_TYPE,
                    16 * 1024 * 1024,
                )
            },
            outputs={},
            profile=BIO_TOOL_SANDBOX_PROFILE,
            result_model=result_model,
            captured=captured,
        )
        sandboxes[tool_id] = BioToolSandbox(binding, artifact_store=artifact_store, manager=manager)
    return BioChemistrySandboxSuite(sandboxes=sandboxes, catalog_artifact=catalog_artifact)


__all__ = [
    "CHEMISTRY_TOOL_IDS",
    "BioChemistrySandboxSuite",
    "create_chemistry_sandbox_suite",
]
