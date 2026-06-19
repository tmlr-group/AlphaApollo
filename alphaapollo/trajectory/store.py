"""TrajectoryStore — the append-only typed-event log behind Phase-3 (TRAJ-01/02).

``TrajectoryStore`` is the foundational persistence seam every other Phase-3 plan
writes through: the orchestrator emits typed :class:`TrajectoryEvent`s into it
(one per JSONL line, in causal/append order — TRAJ-01), the loop replays from it
(``read_events`` — XCUT-04), and the ``SolutionPackageBuilder`` summarizes it.

Design (03-PATTERNS "TrajectoryStore" + 03-CONTEXT D-05/D-06/D-07/D-15):

* **Append-only JSONL, one event per line (D-06).** ``append`` serializes a
  ``TrajectoryEvent`` via ``model_dump_json()`` and writes exactly one ``"\\n"``-
  terminated line, flushing so a crash mid-run keeps every prior line.
* **Bulky blobs go to the injected ArtifactStore (D-06).** Full model completions
  / witnesses are NOT inlined into the JSONL; ``put_blob`` offloads them to the
  content-addressed :class:`~alphaapollo.execution.artifact_store.ArtifactStore`
  and returns only an :class:`~alphaapollo.schema.refs.ArtifactRef` for the event
  payload. ``get_blob`` dereferences it on replay (fail-loud re-hash on read).
The deterministic replay read (``read_events`` — D-05/XCUT-04) and the single
trajectory payload choke point (``stamp_payload`` — D-07 + D-15) are layered on
top of this append/blob seam (Task 2 of this plan).

This module imports only stdlib + the frozen schema bus + the local
ArtifactStore; it has ZERO verl coupling (XCUT-02) and pulls no GPU/Docker
runtime, and it adds NO field to any frozen §3 contract (``extra="forbid"``).
"""

from __future__ import annotations

import logging
import pathlib

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.schema.models import TrajectoryEvent
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef, TrajectoryRef

logger = logging.getLogger(__name__)


class TrajectoryStoreError(Exception):
    """Raised on a malformed append/replay (fail-loud, not silent)."""


class TrajectoryStore:
    """Append-only JSONL event log + injected content-addressed blob offload.

    Construct with the JSONL path and an injected ``ArtifactStore`` (keyword-only,
    mirroring the ``VerifierGraph.__init__`` injected-seam idiom)::

        store = TrajectoryStore(jsonl_path=..., artifacts=ArtifactStore(root))
        store.append(event)                 # one JSONL line, causal order
        ref = store.put_blob(b"...", ...)    # bulky completion -> blob store
        events = store.read_events()         # deterministic replay source
    """

    def __init__(
        self,
        *,
        jsonl_path: pathlib.Path,
        artifacts: ArtifactStore,
    ) -> None:
        """Create (or re-attach to) an append-only trajectory log at ``jsonl_path``.

        The parent directory is created eagerly (``parents=True, exist_ok=True``,
        like ``ArtifactStore.__init__``) so a fresh store is immediately writable;
        re-attaching to an existing log is a no-op append (prior lines stay).
        """
        self._jsonl_path = pathlib.Path(jsonl_path)
        self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._artifacts = artifacts

    # -- append-only write (TRAJ-01, D-06) ----------------------------------
    def append(self, event: TrajectoryEvent) -> None:
        """Append ``event`` as exactly one JSONL line, in causal/append order.

        The event is serialized via ``model_dump_json()`` and written with a
        trailing newline in append mode, then flushed so a crash mid-run keeps
        every prior line (D-06 crash-survivable). A non-``TrajectoryEvent`` fails
        loud (``TrajectoryStoreError``).
        """
        if not isinstance(event, TrajectoryEvent):
            raise TrajectoryStoreError(
                f"append expects a TrajectoryEvent, got {type(event).__name__}"
            )
        line = event.model_dump_json()
        with self._jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
        logger.debug("TrajectoryStore: appended event %s", event.event_id)

    # -- blob offload (D-06) ------------------------------------------------
    def put_blob(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
    ) -> ArtifactRef:
        """Offload bulky ``content`` to the injected ArtifactStore; return its ref.

        This is the D-06 path: full model completions / witnesses go to the
        content-addressed blob store and the event payload carries only the
        returned :class:`ArtifactRef` (never the inlined bytes).
        """
        artifact = self._artifacts.put(
            content, type_=type_, created_by=created_by, provenance=provenance
        )
        return self._artifacts.ref(artifact)

    def get_blob(self, ref: ArtifactRef) -> bytes:
        """Dereference ``ref`` back to the exact stored bytes (replay deref path).

        Delegates to ``ArtifactStore.get`` which re-hashes the content on read and
        raises ``ValueError`` on a tampered / missing blob (fail-loud, T-03-01-01).
        """
        return self._artifacts.get(ref)

    # -- log reference helper (consumed by 03-05) ---------------------------
    def trajectory_ref(self) -> TrajectoryRef:
        """A :class:`TrajectoryRef` resolving back to this on-disk log.

        ``SolutionPackage.trajectory_summary`` references the log through this ref
        (consumed by 03-05). ``id`` is the JSONL file stem; ``location`` is the
        absolute-ish path string.
        """
        return TrajectoryRef(
            id=self._jsonl_path.stem,
            location=str(self._jsonl_path),
        )

