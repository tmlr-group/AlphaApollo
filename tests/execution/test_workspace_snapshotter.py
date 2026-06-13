"""Unit tests for the WorkspaceSnapshotter (02-02, EXEC-04).

The tar/copy path runs in the GPU/Docker-free quick suite: snapshot a directory,
mutate + delete files, restore, and assert the filesystem byte-matches the
snapshot. The git path is exercised against a throwaway local repo (git is
present in this env) and marked ``docker`` only where it needs the sandbox; here
it runs against a plain temp git repo so it stays in the quick suite.

No Docker/Ray imports at module top level (acceptance criterion).
"""

from __future__ import annotations

import pathlib
import subprocess

import pytest

from alphaapollo.execution import SnapshotError, WorkspaceSnapshotter
from alphaapollo.schema.models import Checkpoint


def _read_tree(root: pathlib.Path) -> dict[str, bytes]:
    """Return {relative-posix-path: bytes} for every regular file under root."""
    out: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            out[path.relative_to(root).as_posix()] = path.read_bytes()
    return out


# ---------------------------------------------------------------------------
# tar/copy path round-trip (the quick-suite acceptance test)
# ---------------------------------------------------------------------------
def test_snapshot_restore_round_trip(tmp_path: pathlib.Path) -> None:
    """snapshot -> add a file + delete an existing file -> restore -> byte-match."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "keep.txt").write_text("keep-me")
    (ws / "delete_me.txt").write_text("original-content")
    sub = ws / "nested"
    sub.mkdir()
    (sub / "deep.txt").write_text("deep-original")

    snapshotter = WorkspaceSnapshotter()
    before = _read_tree(ws)
    ref = snapshotter.snapshot(ws)
    assert isinstance(ref, str) and ref

    # Mutate the workspace: add a new file, delete one, modify another.
    (ws / "newfile.txt").write_text("should-disappear-on-restore")
    (ws / "delete_me.txt").unlink()
    (sub / "deep.txt").write_text("MUTATED")

    assert _read_tree(ws) != before  # sanity: we actually changed it

    snapshotter.restore(ws, ref)
    after = _read_tree(ws)
    assert after == before


def test_snapshot_ref_is_deterministic(tmp_path: pathlib.Path) -> None:
    """An identical tree yields an identical ref (no timestamps — XCUT-04)."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    for root in (a, b):
        root.mkdir()
        (root / "x.txt").write_text("same-bytes")
        (root / "y.txt").write_text("more")

    snapshotter = WorkspaceSnapshotter()
    assert snapshotter.snapshot(a) == snapshotter.snapshot(b)


def test_ref_is_usable_as_checkpoint_workspace_snapshot(tmp_path: pathlib.Path) -> None:
    """The returned ref populates the frozen Checkpoint.workspace_snapshot field."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "f.txt").write_text("data")
    ref = WorkspaceSnapshotter().snapshot(ws)

    cp = Checkpoint(workspace_snapshot=ref, timestamp="2026-06-13T00:00:00Z")
    assert cp.workspace_snapshot == ref


def test_restore_unknown_ref_fails_loud(tmp_path: pathlib.Path) -> None:
    """Restoring an unknown ref raises SnapshotError (fail-loud)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(SnapshotError):
        WorkspaceSnapshotter().restore(ws, "deadbeef")


def test_snapshot_nonexistent_workspace_fails_loud(tmp_path: pathlib.Path) -> None:
    """Snapshotting a non-directory raises SnapshotError."""
    with pytest.raises(SnapshotError):
        WorkspaceSnapshotter().snapshot(tmp_path / "does-not-exist")


def test_persisted_store_round_trip(tmp_path: pathlib.Path) -> None:
    """A snapshotter with a store_root restores via a fresh instance (on-disk)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("persisted")
    store = tmp_path / "snap_store"

    ref = WorkspaceSnapshotter(store_root=store).snapshot(ws)
    before = _read_tree(ws)
    (ws / "a.txt").write_text("changed")

    # A brand-new snapshotter (empty memory) must restore from the on-disk store.
    WorkspaceSnapshotter(store_root=store).restore(ws, ref)
    assert _read_tree(ws) == before


# ---------------------------------------------------------------------------
# git path round-trip (runs against a throwaway local repo — git is present)
# ---------------------------------------------------------------------------
def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def test_git_snapshot_restore_round_trip(tmp_path: pathlib.Path) -> None:
    """git path: snapshot HEAD, mutate tracked + add untracked, restore -> clean."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "tracked.txt").write_text("committed")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "init")

    snapshotter = WorkspaceSnapshotter()
    ref = snapshotter.snapshot_git(repo)
    assert isinstance(ref, str) and len(ref) >= 7

    # Mutate a tracked file and add an untracked one.
    (repo / "tracked.txt").write_text("DIRTY")
    (repo / "untracked.txt").write_text("remove-me")

    snapshotter.restore_git(repo, ref)

    assert (repo / "tracked.txt").read_text() == "committed"
    assert not (repo / "untracked.txt").exists()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-x", "-q"]))
