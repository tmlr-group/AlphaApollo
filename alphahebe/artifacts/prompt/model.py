"""Identity of a prompt slot inside a provider-owned artifact."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RolePromptTarget:
    """One inline role system-prompt slot in a provider Workflow."""

    role_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.role_id, str) or not self.role_id.strip():
            raise ValueError("role_id must be non-empty")


__all__ = ["RolePromptTarget"]
