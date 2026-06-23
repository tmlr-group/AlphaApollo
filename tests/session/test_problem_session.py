"""Tests for alphaapollo.session.problem_session (SESSION-01).

``ProblemSessionManager`` opens a ``ProblemSession`` from a ``ProblemSpec`` with a
generated ``Workspace``, and round-trips it bit-identically through deterministic
snapshot/restore (reusing the Phase-2 ``WorkspaceSnapshotter`` canonical tar →
sha256 ref, XCUT-04):

  - open(spec, session_id=...) → a serializable ProblemSession with a Workspace
  - the session round-trips losslessly through model_dump_json / model_validate_json
  - snapshot(session) writes the session + workspace into a root and returns a
    deterministic sha256 ref (Checkpoint)
  - restore(checkpoint) reconstructs a model_dump-equal ProblemSession
  - snapshotting the same session twice yields the same ref (deterministic)
  - a missing / corrupt snapshot fails loud with ProblemSessionError

GPU/Docker/Ray-free: the snapshotter's tar/copy path needs only the filesystem.
"""

from __future__ import annotations

import pytest

from alphaapollo.schema.models import Checkpoint, ProblemSession
from alphaapollo.session.problem_session import (
    ProblemSessionError,
    ProblemSessionManager,
)

from tests.session.conftest import FakeToolRegistry, make_spec

_STANDARD_FILES = {"PROBLEM.md", "TOOLS.md", "AGENTS.md", "SOUL.md"}


def _manager(snapshotter) -> ProblemSessionManager:
    return ProblemSessionManager(
        snapshotter=snapshotter,
        tool_registry=FakeToolRegistry(["python_exec", "lean_check"]),
    )


def test_open_returns_session_with_generated_workspace(real_snapshotter) -> None:
    mgr = _manager(real_snapshotter)
    session = mgr.open(make_spec(), session_id="s1")
    assert isinstance(session, ProblemSession)
    assert session.id == "s1"
    assert session.created_at is not None
    assert set(session.workspace.files.keys()) == _STANDARD_FILES


def test_session_serializes_losslessly(real_snapshotter) -> None:
    mgr = _manager(real_snapshotter)
    session = mgr.open(make_spec(), session_id="s2")
    blob = session.model_dump_json()
    restored = ProblemSession.model_validate_json(blob)
    assert restored.model_dump() == session.model_dump()


def test_snapshot_then_restore_is_bit_identical(real_snapshotter, tmp_path) -> None:
    mgr = _manager(real_snapshotter)
    session = mgr.open(make_spec(), session_id="s3")
    checkpoint = mgr.snapshot(session, root=tmp_path / "snap")
    assert isinstance(checkpoint, Checkpoint)
    assert checkpoint.session_snapshot_ref
    restored = mgr.restore(checkpoint, root=tmp_path / "restore")
    assert restored.model_dump() == session.model_dump()
    # Workspace files survive bit-identically.
    assert restored.workspace.files == session.workspace.files


def test_snapshot_ref_is_deterministic(real_snapshotter, tmp_path) -> None:
    mgr = _manager(real_snapshotter)
    session = mgr.open(make_spec(), session_id="s4")
    ref_a = mgr.snapshot(session, root=tmp_path / "a").session_snapshot_ref
    ref_b = mgr.snapshot(session, root=tmp_path / "b").session_snapshot_ref
    assert ref_a == ref_b


def test_snapshot_workspace_snapshot_mirrors_session_ref(real_snapshotter, tmp_path) -> None:
    mgr = _manager(real_snapshotter)
    session = mgr.open(make_spec(), session_id="s5")
    cp = mgr.snapshot(session, root=tmp_path / "c")
    assert cp.workspace_snapshot == cp.session_snapshot_ref


def test_restore_missing_ref_fails_loud(real_snapshotter, tmp_path) -> None:
    mgr = _manager(real_snapshotter)
    bad = Checkpoint(
        session_snapshot_ref="deadbeef" * 8,
        workspace_snapshot="deadbeef" * 8,
        timestamp=__import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ),
    )
    with pytest.raises(ProblemSessionError):
        mgr.restore(bad, root=tmp_path / "x")


def test_restore_none_ref_fails_loud(real_snapshotter, tmp_path) -> None:
    mgr = _manager(real_snapshotter)
    session = mgr.open(make_spec(), session_id="s6")
    cp = mgr.snapshot(session, root=tmp_path / "ok")
    corrupt = cp.model_copy(update={"session_snapshot_ref": None})
    with pytest.raises(ProblemSessionError):
        mgr.restore(corrupt, root=tmp_path / "y")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
