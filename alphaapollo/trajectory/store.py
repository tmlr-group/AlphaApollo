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
* **Deterministic replay source (D-05/XCUT-04).** ``read_events`` reads the JSONL
  back in file order (== causal/append order) and re-validates each line; replay
  re-feeds the recorded completions through the verifier path WITHOUT re-calling
  the LLM. Re-reading the same on-disk log twice yields identical event lists.
* **Single trajectory payload choke point (D-07 + D-15).** ``stamp_payload`` is
  the ONE place every emitted payload is stamped: it honestly inherits
  ``contamination_flags`` + a conservative ``training_eligibility`` (D-07) AND
  strips ground truth (``gold``/``expected``) from every payload, including every
  nested ``repairable_failures[*].details`` (D-15). The orchestrator (03-04)
  routes every emitted payload through it, so GT-stripping here guarantees no
  recorded payload — and therefore no replay or future ``export()`` — leaks GT.
  This is BELT-AND-SUSPENDERS: D-17a removed GT at the source verifier, but the
  trajectory-side strip is retained as defense-in-depth.

This module imports only stdlib + the frozen schema bus + the local
ArtifactStore; it has ZERO verl coupling (XCUT-02) and pulls no GPU/Docker
runtime, and it adds NO field to any frozen §3 contract (``extra="forbid"``).
"""

from __future__ import annotations

import copy
import logging
import pathlib
from typing import Any

from alphaapollo.execution.artifact_store import ArtifactStore
from alphaapollo.schema.models import TrajectoryEvent
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef, TrajectoryRef

logger = logging.getLogger(__name__)

# D-15: ground-truth keys that are an eval-only oracle and MUST NOT enter any
# recorded payload. ``extracted`` (the model's OWN answer) is deliberately NOT
# here — only the gold/expected oracle is stripped.
_GT_KEYS = frozenset({"gold", "expected"})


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

    # -- causal-order read / replay (XCUT-04, D-05) -------------------------
    def read_events(self) -> list[TrajectoryEvent]:
        """Return the recorded events in causal/append order (the replay source).

        Reads ``jsonl_path`` line by line in file order (== causal/append order)
        and re-validates each non-empty line via
        ``TrajectoryEvent.model_validate_json``. This is the replay entry point
        (XCUT-04): the loop re-feeds the recorded completions referenced by these
        events through the verifier path WITHOUT re-calling the LLM (D-05).
        Re-reading the same on-disk log twice yields identical event lists.

        A malformed line fails loud (``TrajectoryStoreError`` wrapping the
        validation error, with the 1-based line number — T-03-01-02). A missing
        log is treated as an empty stream (a fresh store with no appends yet).
        """
        if not self._jsonl_path.exists():
            return []
        events: list[TrajectoryEvent] = []
        with self._jsonl_path.open("r", encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, start=1):
                if not raw.strip():
                    continue
                try:
                    events.append(TrajectoryEvent.model_validate_json(raw))
                except Exception as exc:  # noqa: BLE001 - re-raise as fail-loud store error
                    raise TrajectoryStoreError(
                        f"malformed trajectory JSONL at line {lineno}: {exc}"
                    ) from exc
        return events

    # -- the single payload choke point (D-07 + D-15) -----------------------
    @staticmethod
    def stamp_payload(
        payload: dict[str, Any],
        *,
        source_flags: list[str],
        training_eligible: bool,
    ) -> dict[str, Any]:
        """Stamp + scrub a payload at the single trajectory choke point.

        Returns a NEW dict (deep-copied — never mutates ``payload``) carrying:

        (a) D-07 honest propagation. ``contamination_flags`` are the inherited
            ``source_flags`` sorted+deduped. ``training_eligibility`` is the
            *conservative* bool: ``True`` ONLY when ``source_flags`` is empty AND
            the caller passed ``training_eligible=True`` (i.e. "on a verified-solve
            branch"). Any contamination flag forces eligibility ``False`` — a
            contaminated branch is NEVER eligible for training (T-03-01-03).

        (b) D-15 GT-stripping. ``gold`` / ``expected`` (the eval-only oracle) are
            recursively removed wherever they appear — including inside every
            ``repairable_failures[*].details`` and any nested ``details`` /
            ``verifier_result`` sub-dict. ``extracted`` (the model's OWN answer)
            and the structured executable/formal failure detail (failing pytest
            case, Lean error) are preserved. Ground truth MUST NOT enter any
            recorded payload, so replay / export can never leak it.

        This is pure / deterministic (no I/O): the same input always yields the
        same GT-free output, so it is replay-safe. The orchestrator (03-04) routes
        EVERY emitted payload through it, so stripping here covers all events.
        """
        stamped = copy.deepcopy(payload)
        flags = sorted(set(source_flags))
        stamped["contamination_flags"] = flags
        stamped["training_eligibility"] = bool(training_eligible) and not flags
        TrajectoryStore._strip_gt(stamped)
        return stamped

    @staticmethod
    def _strip_gt(obj: Any) -> None:
        """Recursively remove every ``_GT_KEYS`` key from ``obj`` in place (D-15).

        Walks dicts and lists; on each dict it deletes ``gold`` / ``expected``
        before recursing into the remaining values. ``extracted`` and all other
        structured detail survive. Operates in place on the already-deep-copied
        payload, so the caller's input is never mutated.
        """
        if isinstance(obj, dict):
            for key in list(obj.keys()):
                if key in _GT_KEYS:
                    del obj[key]
            for value in obj.values():
                TrajectoryStore._strip_gt(value)
        elif isinstance(obj, list):
            for item in obj:
                TrajectoryStore._strip_gt(item)

