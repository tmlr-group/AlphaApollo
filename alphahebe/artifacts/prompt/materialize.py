"""Provider boundary for reading and materializing prompt artifacts."""

from __future__ import annotations

from typing import Protocol

from alphahebe.artifacts.prompt.model import RolePromptTarget
from alphahebe.artifacts.prompt.proposal import PromptPatch
from alphahebe.artifacts.version import ArtifactVersion


class PromptArtifactAdapter(Protocol):
    """Read and materialize provider-owned prompt artifacts."""

    def read_prompt(
        self,
        version: ArtifactVersion,
        target: RolePromptTarget,
    ) -> str: ...

    def materialize(
        self,
        parent: ArtifactVersion,
        patch: PromptPatch,
        candidate_id: str,
    ) -> ArtifactVersion: ...


__all__ = ["PromptArtifactAdapter"]
