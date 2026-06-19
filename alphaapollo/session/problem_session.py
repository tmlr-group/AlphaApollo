"""ProblemSession lifecycle: open / snapshot / restore (SESSION-01, D-12).

``ProblemSessionManager`` is the session service the propose-evaluate-revise loop
drives. It:

  - ``open(spec, session_id=...)`` builds a ``ProblemSession`` (§3.2) with a
    generated 4-file ``Workspace`` (03-02 ``generate_workspace``) and a UTC
    ``created_at``. The session is a strict Pydantic model (``extra="forbid"`` +
    ``validate_assignment=True``, NOT ``frozen``) → fully serializable by
    construction (``model_dump_json`` ↔ ``model_validate_json``). It is NOT frozen
    (IN-02): callers that need to update it (e.g. the loop's solution_package /
    trajectory_ref wiring) must use ``model_copy(update=...)`` rather than relying on
    immutability (see CR-03 — the loop returns a new session on its LoopResult).
  - ``snapshot(session, root=...)`` materializes the session deterministically into
    ``root`` (the session JSON + each workspace file) and returns a ``Checkpoint``
    whose refs are the Phase-2 ``WorkspaceSnapshotter`` canonical timestamp-free
    sha256 ref. Identical content → identical ref (XCUT-04) so the round-trip is
    bit-identical and replay-stable.
  - ``restore(checkpoint, root=...)`` restores the snapshot tar into ``root`` via
    the same snapshotter (wipe-then-re-extract, path-escape-safe) and rebuilds the
    ``ProblemSession`` from ``root/session.json``. The restored session equals the
    original's ``model_dump()`` (SESSION-01 bit-identical).

The snapshot ref is NOT re-rolled here — it delegates to ``WorkspaceSnapshotter``
so the canonicalization (mtime/uid/gid zeroed, sorted members) is shared with the
Phase-2 workspace snapshots and the determinism guarantee is single-sourced.

This module imports NO verl symbols (XCUT-02) and adds ZERO fields to any frozen
``alphaapollo/schema/`` contract (XCUT-03).
"""

from __future__ import annotations

import datetime
import logging
import pathlib
from typing import Any

from alphaapollo.execution.workspace_snapshotter import (
    SnapshotError,
    WorkspaceSnapshotter,
)
from alphaapollo.schema.models import Checkpoint, ProblemSession, ProblemSpec
from alphaapollo.session.workspace import generate_workspace

logger = logging.getLogger(__name__)

_SESSION_JSON = "session.json"
_WORKSPACE_DIR = "workspace"


class ProblemSessionError(Exception):
    """Raised on a missing snapshot ref / corrupt session.json (fail loud)."""


def _now_utc() -> datetime.datetime:
    """Return a timezone-aware UTC timestamp (``Checkpoint.timestamp`` is aware)."""
    return datetime.datetime.now(datetime.timezone.utc)


class ProblemSessionManager:
    """Open + snapshot/restore a ``ProblemSession`` over the frozen contract.

    Heavy/non-deterministic collaborators are injected keyword-only (the house
    seam idiom) so the manager — and its tests — run GPU/Docker/Ray-free: the
    ``WorkspaceSnapshotter`` tar/copy path needs only the local filesystem.
    """

    def __init__(
        self,
        *,
        snapshotter: WorkspaceSnapshotter,
        tool_registry: Any,
    ) -> None:
        self._snapshotter = snapshotter
        self._tool_registry = tool_registry

    # ------------------------------------------------------------------
    # open
    # ------------------------------------------------------------------
    def open(self, spec: ProblemSpec, *, session_id: str) -> ProblemSession:
        """Open a ``ProblemSession`` from ``spec`` with a generated ``Workspace``.

        The returned session is a strict (``extra="forbid"`` +
        ``validate_assignment=True``) but NOT frozen Pydantic model, and therefore
        fully serializable by construction (SESSION-01). Mutating callers should use
        ``model_copy(update=...)`` (IN-02 / CR-03).
        """
        workspace = generate_workspace(spec, tool_registry=self._tool_registry)
        session = ProblemSession(
            id=session_id,
            created_at=_now_utc(),
            spec=spec,
            workspace=workspace,
        )
        logger.debug("opened session %s for problem %.40r", session_id, spec.problem_statement)
        return session

    # ------------------------------------------------------------------
    # snapshot
    # ------------------------------------------------------------------
    def snapshot(self, session: ProblemSession, *, root: pathlib.Path) -> Checkpoint:
        """Materialize ``session`` into ``root`` and snapshot it to a deterministic ref.

        Writes ``root/session.json`` (the full session) and each
        ``session.workspace.files[name]`` under ``root/workspace/<name>`` with
        stable bytes, then delegates to ``WorkspaceSnapshotter.snapshot(root)`` for
        the canonical timestamp-free sha256 ref. Returns a ``Checkpoint`` carrying
        that ref in both ``session_snapshot_ref`` and ``workspace_snapshot``.
        """
        root = pathlib.Path(root)
        self._materialize(session, root)
        try:
            ref = self._snapshotter.snapshot(root)
        except SnapshotError as exc:  # pragma: no cover - root just written, defensive
            raise ProblemSessionError("failed to snapshot session %s: %s" % (session.id, exc)) from exc
        logger.debug("snapshotted session %s -> %s", session.id, ref)
        return Checkpoint(
            session_snapshot_ref=ref,
            workspace_snapshot=ref,
            timestamp=_now_utc(),
        )

    # ------------------------------------------------------------------
    # restore
    # ------------------------------------------------------------------
    def restore(self, checkpoint: Checkpoint, *, root: pathlib.Path) -> ProblemSession:
        """Restore the snapshot referenced by ``checkpoint`` and rebuild the session.

        Restores the tar into ``root`` via the snapshotter (wipe-then-re-extract,
        path-escape-safe) then deserializes ``root/session.json``. The result
        equals the original session's ``model_dump()`` (SESSION-01 bit-identical).
        Fails loud (``ProblemSessionError``) on a missing ref or corrupt session.
        """
        ref = checkpoint.session_snapshot_ref
        if not ref:
            raise ProblemSessionError("checkpoint has no session_snapshot_ref to restore")
        root = pathlib.Path(root)
        try:
            self._snapshotter.restore(root, ref)
        except SnapshotError as exc:
            raise ProblemSessionError("unknown / unrestorable snapshot ref %r: %s" % (ref, exc)) from exc

        session_path = root / _SESSION_JSON
        if not session_path.is_file():
            raise ProblemSessionError("restored snapshot %r is missing %s" % (ref, _SESSION_JSON))
        try:
            blob = session_path.read_text(encoding="utf-8")
            return ProblemSession.model_validate_json(blob)
        except (OSError, ValueError) as exc:
            raise ProblemSessionError("corrupt session.json in snapshot %r: %s" % (ref, exc)) from exc

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------
    @staticmethod
    def _materialize(session: ProblemSession, root: pathlib.Path) -> None:
        """Write the session + workspace files into ``root`` with stable bytes.

        Determinism: the session JSON is Pydantic's canonical dump and the
        workspace files are written in sorted key order, so the resulting tree —
        and therefore the snapshotter's sha256 ref — is reproducible (XCUT-04).
        """
        root.mkdir(parents=True, exist_ok=True)
        (root / _SESSION_JSON).write_text(session.model_dump_json(), encoding="utf-8")

        ws_dir = root / _WORKSPACE_DIR
        ws_dir.mkdir(parents=True, exist_ok=True)
        for name in sorted(session.workspace.files):
            content = session.workspace.files[name]
            text = content if isinstance(content, str) else str(content)
            (ws_dir / name).write_text(text, encoding="utf-8")
