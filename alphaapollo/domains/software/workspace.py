"""Ordinary immutable-source workspace input and completed repair snapshots."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class WorkspaceResult:
    """One completed task's content-addressed workspace; no quality assertion."""

    task_id: str
    snapshot_ref: str


def workspace_identity(source_ref: str) -> dict[str, str]:
    """Identity to declare in the selected runtime's workspace_binding_identity."""
    if not isinstance(source_ref, str) or re.fullmatch(r"[0-9a-f]{64}", source_ref) is None:
        raise ValueError("source_ref must be a canonical SHA256 workspace snapshot")
    return {"kind": "software_workspace", "source_ref": source_ref}
