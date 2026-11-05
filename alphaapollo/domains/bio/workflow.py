"""Ordinary chemistry tools composed with the existing Workflow lifecycle."""

from __future__ import annotations

import hashlib
import json

from alphacore.execution.tools.base import ToolResponse, ToolSpec
from alphacore.execution.tools.registry import ToolCatalog

from alphaapollo.domains._workflow import require_single_task
from alphaapollo.tool_execution.environments.default import DefaultEnvironment, ExecutorToolBridge
from alphaapollo.workflows import WorkflowEnvironmentBinding, WorkflowInput, run_workflow

from .chemistry import ChemistryCatalog, CompoundProfileInput, CompoundSimilarityInput

_IDS = {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 100}
CHEMISTRY_TOOLS = (
    ToolSpec(
        "compound_profile",
        "Compute RDKit descriptors for explicitly supplied compounds.",
        {
            "type": "object",
            "properties": {"candidate_ids": _IDS},
            "required": ["candidate_ids"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        "compound_similarity",
        "Compare supplied compounds by Morgan fingerprint Tanimoto.",
        {
            "type": "object",
            "properties": {
                "query_candidate_id": {"type": "string"},
                "reference_candidate_ids": _IDS,
            },
            "required": ["query_candidate_id", "reference_candidate_ids"],
            "additionalProperties": False,
        },
    ),
)


def chemistry_identity(catalog: ChemistryCatalog, *, max_tool_calls: int = 2) -> dict:
    """Config identity binds the exact public records and application call budget."""
    if not isinstance(catalog, ChemistryCatalog):
        raise TypeError("catalog must be ChemistryCatalog")
    if type(max_tool_calls) is not int or max_tool_calls < 1:
        raise ValueError("max_tool_calls must be a positive integer")
    payload = json.dumps(catalog.to_payload(), sort_keys=True, separators=(",", ":"))
    return {
        "kind": "public_chemistry",
        "catalog_sha256": hashlib.sha256(payload.encode()).hexdigest(),
        "max_tool_calls": max_tool_calls,
    }


class _ChemistryExecutor:
    def __init__(self, chemistry):
        # Caller mutation after admission cannot change the bound input records.
        self.chemistry = ChemistryCatalog.from_payload(chemistry.to_payload())
        self.catalog = ToolCatalog(CHEMISTRY_TOOLS)

    def execute(self, request, context):
        del context
        if request.tool_id == "compound_profile":
            parsed = CompoundProfileInput.model_validate(dict(request.arguments))
            profile = self.chemistry.profile(parsed.candidate_ids)
            # Ordinary tool observations contain descriptors, not a rendered
            # structure document. The full catalog API retains the SVG.
            result = {
                **profile,
                "rows": [
                    {key: value for key, value in row.items() if key != "structure_svg"}
                    for row in profile["rows"]
                ],
            }
        elif request.tool_id == "compound_similarity":
            parsed = CompoundSimilarityInput.model_validate(dict(request.arguments))
            result = self.chemistry.similarity(
                parsed.query_candidate_id, parsed.reference_candidate_ids
            )
        else:
            raise ValueError("unknown chemistry tool")
        return ToolResponse(
            request.call_id,
            request.tool_id,
            stdout=json.dumps(result, allow_nan=False),
            stdout_format="json",
        )


def run_chemistry(
    config,
    *,
    task_id: str,
    instruction: str,
    catalog: ChemistryCatalog,
    max_tool_calls: int = 2,
    control=None,
    event_observer=None,
):
    """Run one public chemistry task; no task labels, benchmark or grader are loaded."""
    require_single_task(config)
    identity = chemistry_identity(catalog, max_tool_calls=max_tool_calls)
    environment = DefaultEnvironment(
        tool_bridge=ExecutorToolBridge(
            _ChemistryExecutor(catalog),
            max_tool_calls=max_tool_calls,
            allowed_tool_ids=(spec.tool_id for spec in CHEMISTRY_TOOLS),
        )
    )
    binding = WorkflowEnvironmentBinding.for_environment(
        environment, tool_specs=CHEMISTRY_TOOLS, identity=identity
    )
    return run_workflow(
        config,
        inputs=[WorkflowInput(task_id, instruction)],
        environment_binding=binding,
        execution_control=control,
        event_observer=event_observer,
    )
