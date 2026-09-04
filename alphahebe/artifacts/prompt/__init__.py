"""Prompt artifact identity, proposals, and materialization boundary."""

from alphahebe.artifacts.prompt.materialize import PromptArtifactAdapter
from alphahebe.artifacts.prompt.model import RolePromptTarget
from alphahebe.artifacts.prompt.proposal import PromptCandidateProposal, PromptPatch, text_digest

__all__ = [
    "PromptArtifactAdapter",
    "PromptCandidateProposal",
    "PromptPatch",
    "RolePromptTarget",
    "text_digest",
]
