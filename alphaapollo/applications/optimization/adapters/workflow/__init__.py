"""Canonical AlphaApollo Workflow artifact adaptation."""

from alphaapollo.applications.optimization.adapters.workflow.mutation import (
    WorkflowMutationPolicy,
    validate_workflow_candidate,
)
from alphaapollo.applications.optimization.adapters.workflow.runtime import (
    WorkflowArtifactAdapter,
    WorkflowEvidenceCollector,
    WorkflowEvidenceBuilder,
)
from alphaapollo.applications.optimization.adapters.workflow.serialization import (
    classify_workflow_change,
    deserialize_workflow_artifact,
    parse_workflow_candidate,
    workflow_to_json,
    workflow_to_mapping,
)

__all__ = [
    "WorkflowArtifactAdapter",
    "WorkflowEvidenceBuilder",
    "WorkflowEvidenceCollector",
    "WorkflowMutationPolicy",
    "classify_workflow_change",
    "deserialize_workflow_artifact",
    "parse_workflow_candidate",
    "validate_workflow_candidate",
    "workflow_to_json",
    "workflow_to_mapping",
]
