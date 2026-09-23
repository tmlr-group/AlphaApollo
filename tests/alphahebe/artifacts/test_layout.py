"""Ownership tests for kind-specific artifact contracts."""

from alphahebe.artifacts import (
    PromptArtifactAdapter,
    PromptCandidateProposal,
    PromptPatch,
    RolePromptTarget,
    WorkflowArtifactAdapter,
    WorkflowCandidateProposal,
)
from alphahebe.artifacts.prompt.materialize import (
    PromptArtifactAdapter as PromptMaterializationPort,
)
from alphahebe.artifacts.prompt.model import RolePromptTarget as PromptTargetModel
from alphahebe.artifacts.prompt.proposal import (
    PromptCandidateProposal as PromptProposal,
)
from alphahebe.artifacts.prompt.proposal import PromptPatch as PromptPatchRecord
from alphahebe.artifacts.workflow.materialize import (
    WorkflowArtifactAdapter as WorkflowMaterializationPort,
)
from alphahebe.artifacts.workflow.proposal import (
    WorkflowCandidateProposal as WorkflowProposal,
)


def test_artifact_facade_reexports_kind_owned_contracts() -> None:
    assert PromptArtifactAdapter is PromptMaterializationPort
    assert PromptCandidateProposal is PromptProposal
    assert PromptPatch is PromptPatchRecord
    assert RolePromptTarget is PromptTargetModel
    assert WorkflowArtifactAdapter is WorkflowMaterializationPort
    assert WorkflowCandidateProposal is WorkflowProposal
