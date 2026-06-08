"""Identifier convention (§3 intro): ``XxxId`` aliases + ``Ref`` base + ``XxxRef``.

Per the HLD §3 intro and D-03:
  - ``XxxId`` is a stable opaque identifier string. Implemented as
    ``NewType("XxxId", str)`` (D-03 Claude's-discretion choice) so type checkers
    distinguish ``ProblemId`` from ``SessionId`` while it JSON-serializes as a
    bare ``str`` with zero runtime overhead.
  - ``XxxRef`` is a resolvable reference object subclassing a shared ``Ref`` base
    that carries ``id`` plus optional ``location``/``version``/``hash`` metadata.

Constraints:
  - Strict config on every model (D-02): ``ConfigDict(extra="forbid",
    validate_assignment=True)``, inherited by every ``Ref`` subclass.
  - May import from ``enums.py`` if needed; imports NOTHING else from ``schema/``.
  - NO verl import (XCUT-02).
"""

from __future__ import annotations

from typing import NewType, Optional

from pydantic import BaseModel, ConfigDict

# --- XxxId aliases (NewType over str — D-03) --------------------------------
ProblemId = NewType("ProblemId", str)
SessionId = NewType("SessionId", str)
BranchId = NewType("BranchId", str)
NodeId = NewType("NodeId", str)
ArtifactId = NewType("ArtifactId", str)
VerifierId = NewType("VerifierId", str)
TrajectoryId = NewType("TrajectoryId", str)
EventId = NewType("EventId", str)
SkillId = NewType("SkillId", str)
ComponentId = NewType("ComponentId", str)
ToolId = NewType("ToolId", str)
CheckpointId = NewType("CheckpointId", str)


# --- Shared Ref base (D-03) -------------------------------------------------
class Ref(BaseModel):
    """Base for all ``XxxRef`` identifier objects (§3 intro convention).

    Carries the minimal shared envelope: a stable ``id`` plus optional
    ``location``/``version``/``hash`` resolution metadata. Subclasses inherit the
    strict config and may add entity-specific fields.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)  # D-02

    id: str
    location: Optional[str] = None
    version: Optional[str] = None
    hash: Optional[str] = None


class ProblemRef(Ref):
    """Reference to a ProblemSpec by id."""


class ArtifactRef(Ref):
    """Reference to a stored Artifact. ``hash`` = content digest (e.g. SHA-256)."""


class TrajectoryRef(Ref):
    """Reference to a stored trajectory / TrajectoryStore record (§3.2/§3.5)."""


class ProvenanceRef(Ref):
    """Reference capturing the provenance of a TrajectoryEvent (§3.6)."""
