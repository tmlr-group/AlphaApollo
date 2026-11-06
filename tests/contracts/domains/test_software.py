"""Executable source crosses the public software callable and existing Workflow."""

from dataclasses import replace

import pytest
from alphacore.execution.workspace import SnapshotError, WorkspaceSnapshotter

from alphaapollo.domains.software import workspace_identity
from alphaapollo.reasoning.agents import external
from alphaapollo.workflows.config import ResourceConfig
from alphaapollo.workflows.setup.domains.software import repair_workspace
from tests.integration.workflows.test_workspace_binding import Session, config


def prepare_source(tmp_path, *, mode=0o644):
    source = tmp_path / "source"
    source.mkdir()
    (source / "arithmetic.py").write_text("def add(a,b): return a-b\n")
    (source / "arithmetic.py").chmod(mode)
    store = WorkspaceSnapshotter(tmp_path / "snapshots")
    return source, store, store.snapshot(source)


def recipe(tmp_path, reference):
    cfg = config(tmp_path)
    options = dict(cfg.runtimes["solver"].options)
    options["workspace_binding_identity"] = workspace_identity(reference)
    return replace(cfg, runtimes={"solver": ResourceConfig("external", options)})


@pytest.mark.parametrize("source_mode", [0o600, 0o644, 0o664])
def test_public_repair_preserves_source_and_retains_changed_executable_snapshot(
    tmp_path, monkeypatch, source_mode
):
    source, store, reference = prepare_source(tmp_path, mode=source_mode)
    sessions = []

    def create():
        session = Session()
        sessions.append(session)
        return session

    monkeypatch.setattr(external, "session_factory", lambda *a, **kw: create)
    snapshots = []
    snapshot = store.snapshot

    def retain(workspace):
        snapshots.append(workspace)
        return snapshot(workspace)

    monkeypatch.setattr(store, "snapshot", retain)
    result = repair_workspace(
        recipe(tmp_path, reference),
        runtime="solver",
        task_id="repair",
        instruction="Repair addition.",
        snapshotter=store,
        source_ref=reference,
    )
    assert result.source_ref == reference
    assert len(result.workflows) == len(result.workspaces) == 1
    assert len(snapshots) == 1  # Retain the result; restore owns source admission.
    assert result.workspaces[0].snapshot_ref != reference
    assert (source / "arithmetic.py").read_text() == "def add(a,b): return a-b\n"
    restored = tmp_path / "result"
    store.restore(restored, result.workspaces[0].snapshot_ref)
    namespace = {}
    exec((restored / "arithmetic.py").read_text(), namespace)
    assert namespace["add"](-3, 4) == 1
    assert all(session.closed == 1 for session in sessions)
    assert not sessions[-1].workspace.exists()


def test_source_reference_is_verified_against_actual_restored_bytes_before_agent(
    tmp_path, monkeypatch
):
    _source, store, reference = prepare_source(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "arithmetic.py").write_text("TAMPERED")
    other_ref = store.snapshot(other)
    persisted = tmp_path / "snapshots"
    (persisted / f"{reference}.tar").write_bytes((persisted / f"{other_ref}.tar").read_bytes())
    monkeypatch.setattr(
        Session, "run", lambda *a, **kw: pytest.fail("agent ran on substituted input")
    )
    monkeypatch.setattr(external, "session_factory", lambda *a, **kw: Session)
    with pytest.raises(SnapshotError, match="contents differ"):
        repair_workspace(
            recipe(tmp_path, reference),
            runtime="solver",
            task_id="repair",
            instruction="Repair addition.",
            snapshotter=store,
            source_ref=reference,
        )
    assert not list((tmp_path / "workspaces").iterdir())


@pytest.mark.parametrize("reference", ["../other", "a" * 63, "A" * 64, "", None])
def test_noncanonical_source_reference_refuses(reference):
    with pytest.raises(ValueError, match="SHA256"):
        workspace_identity(reference)


def test_software_public_import_does_not_load_optional_business_or_scientific_packages():
    import subprocess
    import sys

    probe = """
import importlib.abc, sys
forbidden = {'alphadiana', 'alphahebe', 'rdkit', 'mujoco', 'torch'}
class RefuseOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in forbidden:
            raise AssertionError('unexpected optional import: ' + fullname)
sys.meta_path.insert(0, RefuseOptional())
from alphaapollo.workflows.setup.domains.software import repair_workspace
assert callable(repair_workspace)
assert not forbidden.intersection(sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", probe], text=True, capture_output=True, timeout=20
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
