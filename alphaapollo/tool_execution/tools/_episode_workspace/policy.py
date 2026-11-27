"""Security policy, kernel/path validation, and descriptor-safe agent-area accounting."""

from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import stat
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from alphaapollo.tool_execution.tools._bounded_write_worker import (
    MAX_WRITE_BYTES,
    MAX_WRITTEN_BYTES,
    MAX_WRITTEN_FILES,
    writable_path,
)
from alphaapollo.tool_execution.tools.pi_shell_tools import MAX_COMMAND_BYTES
from alphaapollo.tool_execution.tools.readonly_podman import REAPING_IDLE

# Shell limits and the cgroup controller each needs, and what stands in for a
# limit whose controller the engine cannot use (see mounts.shell_container_arguments).
_CGROUP_CONTROLLERS = {"pids_limit": "pids", "memory": "memory", "cpus": "cpu"}
# Without its cgroup controller: the runner samples the container's tasks and the
# resident memory of its processes every 0.1 s and stops the command past the limit
# ("runner_watch"; RLIMIT_NPROC, whose count is shared by the user's containers, is
# only a backstop at 4x, and RLIMIT_AS bounds each process); CPU affinity can be
# widened by the command ("none").
_LIMIT_FALLBACKS = {"pids_limit": "runner_watch", "memory": "runner_watch", "cpus": "none"}

# While a command runs the host samples notes/ and scripts/ (host-backed bind mounts)
# and stops the command when they exceed either bound, far above the write quota;
# the quota itself is applied after the call (resync_agent_area).
_DEFAULT_AGENT_AREA_MAX_BYTES = 64 * 1024 * 1024
_DEFAULT_AGENT_AREA_MAX_ENTRIES = 2000
# ... or when the file system holding them falls below this much free space during
# the call (a file a command deleted but keeps open is not in the walk).
_DEFAULT_AGENT_AREA_MIN_FREE_BYTES = 1024**3
_DEFAULT_WATCH_INTERVAL_S = 0.5
# After asking the command to stop, how long before the container itself is stopped.
_DEFAULT_HARD_STOP_S = 3.0

AGENT_AREA_MAX_BYTES = _DEFAULT_AGENT_AREA_MAX_BYTES
AGENT_AREA_MAX_ENTRIES = _DEFAULT_AGENT_AREA_MAX_ENTRIES
AGENT_AREA_MIN_FREE_BYTES = _DEFAULT_AGENT_AREA_MIN_FREE_BYTES
_WATCH_INTERVAL_S = _DEFAULT_WATCH_INTERVAL_S
_HARD_STOP_S = _DEFAULT_HARD_STOP_S

# PID 1 with the shell: an init that reaps orphans, undumpable so that a command (same
# user) can neither ptrace it nor write its memory to keep code running between calls.
_IDLE_UNDUMPABLE = (
    "import ctypes\nif ctypes.CDLL(None).prctl(4,0,0,0,0):raise SystemExit(1)\n" + REAPING_IDLE
)
_O_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_CITED_CALL = re.compile(r"obs/call_(\d{4,6})")
# Pi's read pages at 50 KB; its other tools stay below that with their notices.
_PI_OUTPUT_BYTES = 64 * 1024


def _effective_binding(name: str, local_value: Any, initial_value: Any) -> Any:
    """Honor monkeypatches applied either here or on the sibling facade module."""

    if local_value is not initial_value:
        return local_value
    facade_name = (
        __package__.removesuffix("._episode_workspace") + ".episode_workspace"
        if __package__
        else ""
    )
    facade = sys.modules.get(facade_name)
    if facade is not None:
        facade_value = getattr(facade, name, initial_value)
        if facade_value is not initial_value:
            return facade_value
    return local_value


def agent_area_watch_bounds() -> tuple[int, int, int, float, float]:
    """Return active `(max_bytes, max_entries, min_free_bytes, interval_s, hard_stop_s)`."""

    return (
        _effective_binding(
            "AGENT_AREA_MAX_BYTES", AGENT_AREA_MAX_BYTES, _DEFAULT_AGENT_AREA_MAX_BYTES
        ),
        _effective_binding(
            "AGENT_AREA_MAX_ENTRIES", AGENT_AREA_MAX_ENTRIES, _DEFAULT_AGENT_AREA_MAX_ENTRIES
        ),
        _effective_binding(
            "AGENT_AREA_MIN_FREE_BYTES",
            AGENT_AREA_MIN_FREE_BYTES,
            _DEFAULT_AGENT_AREA_MIN_FREE_BYTES,
        ),
        _effective_binding("_WATCH_INTERVAL_S", _WATCH_INTERVAL_S, _DEFAULT_WATCH_INTERVAL_S),
        _effective_binding("_HARD_STOP_S", _HARD_STOP_S, _DEFAULT_HARD_STOP_S),
    )


def _open_directory(parent_fd: int, name: str) -> int | None:
    """Open ``name`` under ``parent_fd`` as a directory, never through a symlink.

    A directory whose mode differs from 0700 (``chmod 000`` or ``chmod 0500``) is
    restored to 0700 first, through an O_PATH descriptor of that very inode.
    ``None`` when it is not a directory.
    """

    handle = os.open(name, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=parent_fd)
    try:
        info = os.fstat(handle)
        if not stat.S_ISDIR(info.st_mode):
            return None
        if stat.S_IMODE(info.st_mode) != 0o700:
            os.chmod(f"/proc/self/fd/{handle}", 0o700)
        return os.open(f"/proc/self/fd/{handle}", _O_DIRECTORY & ~os.O_NOFOLLOW)
    finally:
        os.close(handle)


def _open_agent_root(directory: Path) -> int:
    """Open a top-level agent mount directory, restoring 0700 if a command changed it."""

    handle = os.open(directory, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        info = os.fstat(handle)
        if not stat.S_ISDIR(info.st_mode):
            raise NotADirectoryError(str(directory))
        if stat.S_IMODE(info.st_mode) != 0o700:
            os.chmod(f"/proc/self/fd/{handle}", 0o700)
        return os.open(f"/proc/self/fd/{handle}", _O_DIRECTORY & ~os.O_NOFOLLOW)
    finally:
        os.close(handle)


def remove_entry(parent_fd: int, name: str) -> None:
    """Remove ``name`` under ``parent_fd`` with everything below it.

    Top-down: each directory is made listable before it is read, so ``chmod 000``
    on nested directories cannot stop the removal; symlinks are removed, never
    followed. Iterative, so depth is bounded only by open descriptors.
    """

    pending = [(parent_fd, name)]
    directories: list[tuple[int, str]] = []
    opened: list[int] = []
    try:
        while pending:
            directory_fd, entry = pending.pop()
            inner = _open_directory(directory_fd, entry)
            if inner is None:
                os.unlink(entry, dir_fd=directory_fd)
                continue
            opened.append(inner)
            directories.append((directory_fd, entry))
            pending.extend((inner, child) for child in os.listdir(inner))
        for directory_fd, entry in reversed(directories):
            os.rmdir(entry, dir_fd=directory_fd)
    finally:
        for descriptor in opened:
            os.close(descriptor)


def agent_area_usage(directories: Iterable[Path], *, max_entries: int) -> tuple[int, int]:
    """Bytes on disk and entries below ``directories``; stops counting past ``max_entries``.

    Descriptor-based and never follows a symlink; unlistable directories are
    made listable (see :func:`_open_directory`). Entries removed while the walk
    runs are skipped.
    """

    total = entries = 0
    stack: list[int] = []
    try:
        for directory in directories:
            stack.append(_open_agent_root(Path(directory)))
        while stack and entries <= max_entries:
            descriptor = stack.pop()
            try:
                with os.scandir(descriptor) as listing:
                    for entry in listing:
                        entries += 1
                        if entries > max_entries:
                            break
                        try:
                            info = entry.stat(follow_symlinks=False)
                            total += max(info.st_size, info.st_blocks * 512)
                            if stat.S_ISDIR(info.st_mode):
                                inner = _open_directory(descriptor, entry.name)
                                if inner is not None:
                                    stack.append(inner)
                        except (FileNotFoundError, NotADirectoryError):
                            continue
            finally:
                os.close(descriptor)
    finally:
        for descriptor in stack:
            os.close(descriptor)
    return total, entries


def read_agent_file(
    base_fd: int, name: str, *, files: int, total: int
) -> tuple[str | None, str | None]:
    """``(reason, None)`` for an entry the rules remove, else ``(None, text)``.

    Opened once, without following a symlink or blocking on a FIFO; the type,
    size, mode and content all come from that one descriptor, so an entry
    swapped while this runs is never read or changed through its name.
    """

    try:
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=base_fd
        )
    except OSError:
        return "not a plain file", None  # a symlink, socket, unreadable entry
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return "not a plain file", None
        if info.st_size > MAX_WRITE_BYTES:
            return "larger than 16 KiB", None
        if files >= MAX_WRITTEN_FILES or total + info.st_size > MAX_WRITTEN_BYTES:
            return "over the episode quota", None
        os.fchmod(descriptor, 0o600)
        data = os.read(descriptor, MAX_WRITE_BYTES + 1)
        if len(data) > MAX_WRITE_BYTES or len(data) != info.st_size:
            return "not a plain file", None  # still being written
        return None, data.decode("utf-8")
    finally:
        os.close(descriptor)


def resync_agent_area(
    temporary: Path,
    files: dict[str, str],
    written: dict[str, str],
    *,
    read_file_fn=read_agent_file,
) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """Make the record of the agent's files match notes/ and scripts/ again.

    The fixed worker refuses to run when the two differ. Entries that break
    the write rules (a name other than notes/<name> or scripts/<name>, not
    a plain UTF-8 text file, over 16 KiB, over the episode quota) are
    removed; returns ``(removed, updated_written)``.
    """

    kept: dict[str, str] = {}
    removed: list[tuple[str, str]] = []
    total = 0
    entries: list[tuple[str, str, str]] = []
    bases: dict[str, int] = {}
    try:
        for directory in ("notes", "scripts"):
            bases[directory] = _open_agent_root(temporary / "agent" / directory)
            entries += [
                (f"{directory}/{name}", directory, name) for name in os.listdir(bases[directory])
            ]
        # Files the harness already knows keep their place in the quota.
        for path, directory, name in sorted(entries, key=lambda e: (e[0] not in written, e[0])):
            reason, text = None, None
            try:
                writable_path(path)
                reason, text = read_file_fn(bases[directory], name, files=len(kept), total=total)
            except UnicodeDecodeError:
                reason = "not UTF-8 text"
            except ValueError:
                reason = "not named notes/<name> or scripts/<name>"
            if reason is None:
                assert text is not None
                kept[path] = text
                total += len(text.encode("utf-8"))
                continue
            try:
                remove_entry(bases[directory], name)
            except FileNotFoundError:
                pass
            removed.append((path, reason))
    finally:
        for descriptor in bases.values():
            os.close(descriptor)
    for path in [name for name in files if name.startswith(("notes/", "scripts/"))]:
        del files[path]
    files.update(kept)
    updated_written = {
        path: hashlib.sha256(text.encode("utf-8")).hexdigest() for path, text in kept.items()
    }
    return removed, updated_written


def cited_calls_from_files(files: dict[str, str]) -> set[int]:
    """The obs/call_N directories the agent's notes cite."""

    return {
        int(match.group(1))
        for path, text in files.items()
        if path.startswith("notes/")
        for match in _CITED_CALL.finditer(text)
    }


def validate_kernel_facts(facts: dict[str, Any]) -> None:
    """Ensure the episode workspace container satisfies every kernel isolation invariant."""

    if (
        facts["uid"] != 65532
        or facts["gid"] != 65532
        or facts["capabilities"] != 0
        or facts["no_new_privileges"] is not True
        or facts["root_readonly"] is not True
        or facts["workspace_readonly_noexec_nodev_nosuid"] is not True
        or facts["agent_area_writable_noexec_nodev_nosuid"] is not True
        or facts["public_readonly_noexec_nodev_nosuid"] is not True
        or facts["shared_uid_nproc_changed"] is not False
        or facts["network_interfaces"] != ["lo"]
    ):
        raise RuntimeError("episode workspace kernel isolation check failed")


def validate_pi_preflight(request, error_fn):
    """Validate Pi-specific bounds and return ``(error, trimmed_request)``."""

    # Pi's own limits differ (ls 500 and find 1000 entries, grep context):
    # bound only their type and size, then run the common checks without them.
    for key in ("offset", "limit", "context"):
        value = request.arguments.get(key)
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 100000
        ):
            return error_fn(request, "invalid_arguments", "Use a bounded number."), None
    if request.tool_id == "bash":
        command = request.arguments.get("command")
        if (
            not isinstance(command, str)
            or len(command.encode("utf-8", "replace")) > MAX_COMMAND_BYTES
        ):
            return error_fn(request, "invalid_arguments", "Use a command of at most 32 KiB."), None
    trimmed = {
        k: v for k, v in request.arguments.items() if k not in ("offset", "limit", "context")
    }
    return None, dataclasses.replace(request, arguments=trimmed)


def validate_pi_write_path(request, path: str, error_fn):
    """Validate Pi's ``write`` path and byte limit; the worker keeps the quotas."""

    try:
        writable_path(path)
    except ValueError:
        return error_fn(request, "path_forbidden", "Write requires notes/name or scripts/name.")
    if len(request.arguments.get("content", "").encode("utf-8", "replace")) > MAX_WRITE_BYTES:
        return error_fn(request, "content_limit", "Write content exceeds 16 KiB.")
    return None


def relative_write_request(request):
    """Let ``write`` take /workspace/notes/name like the other workspace tools."""

    path = request.arguments.get("path") if request.tool_id == "write" else None
    if isinstance(path, str) and path.startswith("/workspace/"):
        arguments = {**request.arguments, "path": path[len("/workspace/") :]}
        return dataclasses.replace(request, arguments=arguments)
    return request
