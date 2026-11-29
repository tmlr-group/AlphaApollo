"""A migration preserves evidence bytes, refuses live roots and can recover."""

import fcntl
import json

import pytest

from alphaapollo.task_service import migrate as migration
from alphaapollo.task_service.service import TaskService


@pytest.fixture
def stored(tmp_path):
    source = tmp_path / "old"
    for name in (
        ".conversations/chat.json",
        ".project-notes/note.json",
        "task/request.json",
        "task/run/trajectories.jsonl",
        "task/operations/action.json",
        "task/checkpoint.json",
    ):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"synthetic": name}) + "\n")
    return source, tmp_path / "durable/tasks"


def test_byte_identical_private_copy_and_idempotent_rerun(stored):
    source, destination = stored
    before = migration.inventory(source)
    receipt = migration.migrate(source, destination)
    assert (
        receipt["files"]
        == before
        == migration.inventory(destination)
        == migration.inventory(source)
    )
    assert not (destination / migration.PENDING).exists()
    for path in destination.rglob("*"):
        assert path.stat().st_mode & 0o077 == 0
    (destination / "new-chat.json").write_text("new work")
    assert migration.migrate(source, destination)["already_migrated"]
    assert (destination / "new-chat.json").read_text() == "new work"


@pytest.mark.parametrize("name", sorted(migration.LOCKS))
def test_live_service_or_surviving_worker_refuses_copy(stored, name):
    source, destination = stored
    with (source / name).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="Stop Workbench"):
            migration.migrate(source, destination)
    assert not destination.exists()


def test_symlink_and_nested_and_existing_destination_refused(stored):
    source, destination = stored
    with pytest.raises(ValueError, match="non-nested"):
        migration.migrate(source, source / "nested")
    link = source / "linked"
    link.symlink_to(source / "task/request.json")
    with pytest.raises(ValueError, match="symlink"):
        migration.migrate(source, destination)
    link.unlink()
    destination.mkdir(parents=True)
    with pytest.raises(ValueError, match="already exists"):
        migration.migrate(source, destination)


def test_traversal_failure_is_not_silently_verified(stored, monkeypatch):
    source, destination = stored

    def unreadable(root, **kwargs):
        kwargs["onerror"](PermissionError("injected unreadable subtree"))
        return iter(())

    monkeypatch.setattr(migration.os, "walk", unreadable)
    with pytest.raises(PermissionError):
        migration.migrate(source, destination)
    assert not destination.exists()


def test_partial_copy_does_not_publish_or_change_source(stored, monkeypatch):
    source, destination = stored
    before = migration.inventory(source)

    def fail(*args, **kwargs):
        raise OSError("injected copy failure")

    monkeypatch.setattr(migration.shutil, "copyfileobj", fail)
    with pytest.raises(OSError):
        migration.migrate(source, destination)
    assert not destination.exists() and not (source / migration.MARKER).exists()
    assert before == migration.inventory(source)


def test_interrupted_finalization_refuses_service_and_can_recover(stored, registry, monkeypatch):
    source, destination = stored
    write = migration.atomic_json

    def fail(path, value):
        if path.name == migration.MARKER:
            raise OSError("injected crash after publication")
        return write(path, value)

    monkeypatch.setattr(migration, "atomic_json", fail)
    with pytest.raises(OSError):
        migration.migrate(source, destination)
    with pytest.raises(ValueError, match="not finalized"):
        TaskService(registry, destination)
    monkeypatch.setattr(migration, "atomic_json", write)
    assert migration.migrate(source, destination)["finalized"]
    with pytest.raises(ValueError, match="relocated"):
        TaskService(registry, source)
    assert migration.inventory(source) == migration.inventory(destination)


def test_migration_marker_checked_under_owned_state_lock(stored, registry, monkeypatch):
    source, destination = stored
    flock = fcntl.flock

    def relocate_while_starting(fd, operation):
        result = flock(fd, operation)
        (source / migration.MARKER).write_text(json.dumps({"destination": str(destination)}))
        return result

    monkeypatch.setattr(fcntl, "flock", relocate_while_starting)
    with pytest.raises(ValueError, match="relocated"):
        TaskService(registry, source)
