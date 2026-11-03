"""Verified, offline copy of Workbench state; source evidence is retained."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
import shutil
import stat
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from .storage import atomic_json, read_json

LOCKS = {".service.lock", ".execution.lock"}
MARKER = ".relocated.json"
RECEIPT = ".migration.json"
PENDING = ".migration-pending.json"


def application_directory():
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AlphaApollo"
    return Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state")) / "AlphaApollo"


def storage_description(state):
    path = state.resolve()
    temporary = any(
        path == root or root in path.parents
        for root in (
            Path(tempfile.gettempdir()).resolve(),
            Path("/tmp").resolve(),
            Path("/var/tmp").resolve(),
        )
    )
    return {
        "path": str(path),
        "persistence": "temporary" if temporary else "persistent",
        "scope": "Local files only; no automatic Git publication or cloud upload.",
    }


def inventory(root):
    def unreadable(error):
        raise error

    result = {}
    for directory, directories, files in os.walk(root, followlinks=False, onerror=unreadable):
        for name in directories + files:
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError("Migration refuses symlinks; source was left unchanged.")
        for name in files:
            path = Path(directory) / name
            relative = str(path.relative_to(root))
            if relative in LOCKS | {MARKER, RECEIPT, PENDING}:
                continue
            if not stat.S_ISREG(path.stat().st_mode):
                raise ValueError("Migration accepts regular files only.")
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
            result[relative] = {"bytes": path.stat().st_size, "sha256": checksum.hexdigest()}
    return result


def finish_destination(destination):
    (destination / PENDING).unlink()
    directory = os.open(destination, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def migrate(source, destination):
    if source.is_symlink() or destination.is_symlink():
        raise ValueError("Migration refuses symlink roots.")
    source = source.resolve(strict=True)
    destination = destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate, non-nested directories.")
    with ExitStack() as stack:
        for name in sorted(LOCKS):
            lease = stack.enter_context((source / name).open("a"))
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise ValueError(
                    "Stop Workbench and wait for its worker to exit before migration."
                ) from None
        # A published copy stays read-only until both roots agree. A crash
        # between rename and the source marker is finalized by this same command.
        if (destination / PENDING).is_file():
            for name in sorted(LOCKS):
                lease = stack.enter_context((destination / name).open("a"))
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    raise ValueError(
                        "Destination is in use; stop it before finalizing migration."
                    ) from None
            receipt = read_json(destination, RECEIPT)
            if (
                receipt != read_json(destination, PENDING)
                or receipt.get("source") != str(source)
                or receipt.get("destination") != str(destination)
                or receipt.get("files") != inventory(source)
                or receipt.get("files") != inventory(destination)
            ):
                raise ValueError(
                    "Incomplete migration differs from its receipt; "
                    "preserve both copies for inspection."
                )
            atomic_json(source / MARKER, receipt)
            finish_destination(destination)
            return {**receipt, "finalized": True}
        if (source / MARKER).exists():
            marker = read_json(source, MARKER)
            if marker.get("destination") == str(destination) and (destination / RECEIPT).is_file():
                receipt = read_json(destination, RECEIPT)
                if receipt == marker:
                    return {**receipt, "already_migrated": True}
            raise ValueError("This source was already relocated; inspect its migration receipt.")
        if destination.exists():
            raise ValueError("Destination already exists; refusing to overwrite saved chats.")
        before = inventory(source)
        destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        size = sum(item["bytes"] for item in before.values())
        if shutil.disk_usage(destination.parent).free < size + 16 * 1024 * 1024:
            raise ValueError("Insufficient free disk space for a verified copy.")
        staging = Path(tempfile.mkdtemp(prefix=".alpha-migration-", dir=destination.parent))
        try:
            # Retain empty application directories as well as evidence files.
            for directory, _, _ in os.walk(source):
                (staging / Path(directory).relative_to(source)).mkdir(
                    parents=True, exist_ok=True, mode=0o700
                )
            for name in before:
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                with (source / name).open("rb") as reader, target.open("xb") as writer:
                    os.chmod(target, 0o600)
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
                    writer.flush()
                    os.fsync(writer.fileno())
            if inventory(staging) != before or inventory(source) != before:
                raise ValueError("State changed during copying; destination was not installed.")
            receipt = {
                "version": 1,
                "source": str(source),
                "destination": str(destination),
                "files": before,
                "file_count": len(before),
                "bytes": size,
            }
            atomic_json(staging / RECEIPT, receipt)
            atomic_json(staging / PENDING, receipt)
            for directory, _, _ in os.walk(staging, topdown=False):
                directory_fd = os.open(directory, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            os.rename(staging, destination)
            parent_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
            # The old root becomes a retained backup, not a second writable chat history.
            atomic_json(source / MARKER, receipt)
            finish_destination(destination)
            return receipt
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", type=Path, default=application_directory() / "tasks")
    args = parser.parse_args()
    try:
        result = migrate(args.source, args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Migration refused: {exc}\n")
    print(
        f"Verified {result['file_count']} files ({result['bytes']} bytes). "
        f"Chat state: {result['destination']}. Source retained as backup."
    )


if __name__ == "__main__":
    main()
