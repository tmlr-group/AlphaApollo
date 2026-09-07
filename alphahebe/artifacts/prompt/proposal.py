"""Provider-neutral proposals for changing one prompt slot."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any

from alphahebe.artifacts.prompt.model import RolePromptTarget


def text_digest(text: str) -> str:
    """Return the content identity used to guard a text patch."""

    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PromptPatch:
    """A text-only mutation; it cannot express Workflow or tool changes."""

    target: RolePromptTarget
    before_digest: str
    after_text: str
    method_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.target, RolePromptTarget):
            raise TypeError("target must be a RolePromptTarget")
        if not isinstance(self.before_digest, str) or not self.before_digest.strip():
            raise ValueError("before_digest must be non-empty")
        if not isinstance(self.after_text, str) or not self.after_text.strip():
            raise ValueError("after_text must be non-empty")
        if not isinstance(self.method_id, str) or not self.method_id.strip():
            raise ValueError("method_id must be non-empty")


@dataclass(frozen=True, slots=True)
class PromptCandidateProposal:
    """One prompt patch and the search-only record that produced it."""

    patch: PromptPatch
    search_record: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.patch, PromptPatch):
            raise TypeError("patch must be a PromptPatch")
        if not isinstance(self.search_record, dict):
            raise TypeError("search_record must be a dict")


__all__ = ["PromptCandidateProposal", "PromptPatch", "text_digest"]
