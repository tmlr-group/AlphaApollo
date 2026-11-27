"""Episode workspace with a harness-owned, read-only root and agent submounts.

Layout inside the container (see docs/domains/robotics/episode-workspace.md):

    /workspace            harness area, read-only to the agent
    /workspace/notes      agent text, writable through ``write``
    /workspace/scripts    agent text, writable through ``write``; never executed
    /workspace/robokit    public snapshot, read-only (also skills/, memory/)

The harness writes its files from the host with :meth:`put` and
:meth:`append`; the agent only reads them. Images under ``obs/`` are served by
the host, which owns them, and returned through :meth:`take_image`.
"""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import stat
import threading
import time
from collections.abc import Iterable
from pathlib import Path

from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools._bounded_write_worker import (
    MAX_WRITE_BYTES,
    MAX_WRITTEN_BYTES,
    MAX_WRITTEN_FILES,
    writable_path,
)
from alphaapollo.tool_execution.tools._harness_area import MAX_OBS_FILE_BYTES, HarnessArea, is_image
from alphaapollo.tool_execution.tools._readonly_worker import normalized_path
from alphaapollo.tool_execution.tools._shell_runner import _MAX_ERROR_CHARS
from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.tool_execution.tools.bounded_workspace import (
    WRITE_SPEC,
    PodmanBoundedWorkspaceExecutor,
)
from alphaapollo.tool_execution.tools.pi_file_tools import OPERATIONS, PiFileTools
from alphaapollo.tool_execution.tools.pi_shell_tools import (
    CALL_OVERHEAD_S,
    FILE_SIZE_LIMIT_BYTES,
    MAX_COMMAND_BYTES,
    OUTPUT_LIMIT_BYTES,
    SHELL_TOOL_IDS,
    SUPERVISOR,
    TMP_SIZE,
    PiShellTools,
    memory_bytes,
)
from alphaapollo.tool_execution.tools.readonly_podman import (
    _IDLE,
    REAPING_IDLE,
    WorkspaceRefusal,
)

_PATH = {"type": "string", "description": "Workspace path; /workspace is the root."}
EPISODE_SPECS = (
    ToolSpec(
        tool_id="read",
        description=(
            "Read a workspace file. Text returns at most 8 KiB per call, paged by line "
            "with the next offset; an image under obs/ is attached to the result."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": _PATH,
                "offset": {"type": "integer", "minimum": 1, "maximum": 65536},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="ls",
        description="List the direct children of a workspace directory (default '/workspace').",
        parameters={
            "type": "object",
            "properties": {"path": _PATH},
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="grep",
        description="Search text files for a literal phrase. Returns path:line:text.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": _PATH},
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="find",
        description="Find workspace files whose path matches a glob of at most 128 characters.",
        parameters={
            "type": "object",
            "properties": {"pattern": {"type": "string"}, "path": _PATH},
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
    WRITE_SPEC,
)
# ``edit`` and ``bash`` exist only with the opt-in shell (pi_shell_tools.py).
WORKSPACE_TOOL_IDS = ("read", "ls", "grep", "find", "write", *SHELL_TOOL_IDS)
# Shell limits and the cgroup controller each needs, and what stands in for a
# limit whose controller the engine cannot use (see _extra_container_arguments).
_CGROUP_CONTROLLERS = {"pids_limit": "pids", "memory": "memory", "cpus": "cpu"}
# Without its cgroup controller: the runner samples the container's tasks and the
# resident memory of its processes every 0.1 s and stops the command past the limit
# ("runner_watch"; RLIMIT_NPROC, whose count is shared by the user's containers, is
# only a backstop at 4x, and RLIMIT_AS bounds each process); CPU affinity can be
# widened by the command ("none").
_LIMIT_FALLBACKS = {"pids_limit": "runner_watch", "memory": "runner_watch", "cpus": "none"}
# While a command runs the host samples notes/ and scripts/ (host-backed bind mounts)
# and stops the command when they exceed either bound, far above the write quota;
# the quota itself is applied after the call (_resync).
AGENT_AREA_MAX_BYTES = 64 * 1024 * 1024
AGENT_AREA_MAX_ENTRIES = 2000
# ... or when the file system holding them falls below this much free space during
# the call (a file a command deleted but keeps open is not in the walk).
AGENT_AREA_MIN_FREE_BYTES = 1024**3
_WATCH_INTERVAL_S = 0.5
# After asking the command to stop, how long before the container itself is stopped.
_HARD_STOP_S = 3.0
# PID 1 with the shell: an init that reaps orphans, undumpable so that a command (same
# user) can neither ptrace it nor write its memory to keep code running between calls.
_IDLE_UNDUMPABLE = (
    "import ctypes\nif ctypes.CDLL(None).prctl(4,0,0,0,0):raise SystemExit(1)\n" + REAPING_IDLE
)
_O_DIRECTORY = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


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


# The same text for every task; it describes the layout, never the task.
WORKSPACE_README = """# Episode workspace

/workspace is this episode's record, kept by the harness and read-only to you:

- CONTEXT.md: the task text you were given and, when you received them at the start,
  the prompt layers (robot card, task requirements, skills).
- receipts.jsonl: one line per tool call, with its arguments and the result you received.
  It stops growing at 4 MiB.
- obs/index.jsonl: one line per new observation. obs/call_N/ holds that step's camera
  images (as you saw them) and state.json. The oldest obs/call_N/ directories are
  removed when space runs out; the index lists only those that remain.
- summary.md: your own context summary, written after a context compaction.
- entities.jsonl: one line per measured `locate` result: the query, method, cameras,
  point_m with its frame and uncertainty, and the obs/call_N it was measured on, which
  may since have been removed like any other old obs/call_N/.

You may write text to notes/<name> and scripts/<name> with `write`; scripts are never run.
Page long files with `read` offset. Reading obs/call_N/<camera>.png attaches the image.
Everything here is discarded when the episode ends.
"""
# Opt-in memory aid; like the README, the same text for every task.
FACTS_GUIDE = """
Older images leave your context; notes/ stays readable for the whole episode. When you
see something you may need later that could become hidden, leave the view or change,
write it to notes/facts.md right away, one line per fact, citing the obs/call_N it was
seen in. Keep your progress there too, and update a line when it stops being true:

- [obs/call_N] <what you saw> | <what could make it stop being true>
- [progress] <what is done and what remains>
"""


# Opt-in memory aid: the focus added to Pi's own compaction prompt, the same
# for every task. Tested on a recorded RoboDojo compaction (docs, memory aids).
COMPACTION_GUIDE = (
    "This conversation is one continuous robot episode: a single task message followed by "
    "tool calls that act on the scene. Earlier and later parts may be summarized separately "
    "and joined, so describe only what these messages show; never say the agent is waiting "
    "for a first observation or is blocked unless a message says so. Record: what the task "
    "requires; the latest observed state of the scene and the robot, with the call it was "
    "observed in, separating what was measured or verified from what was assumed; what was "
    "tried, what failed and why; the remaining step budget if a message reports it. Mark "
    "identifiers that can change between calls (region ids, observation ids, image "
    "references) as possibly stale. Details stay in the episode workspace: "
    "/workspace/receipts.jsonl has every tool call and its result, /workspace/obs/call_N/ "
    "the camera frames, /workspace/notes/ the agent's own notes."
)
_COMPACTION_FACTS = " Facts the agent recorded are in /workspace/notes/facts.md."


def compaction_guide(*, facts_guide: bool = False) -> str:
    """The compaction focus; it names notes/facts.md when the facts guide is on."""

    return COMPACTION_GUIDE + _COMPACTION_FACTS if facts_guide else COMPACTION_GUIDE


# With the opt-in shell this replaces the README's sentence about writing; like the
# rest of the README it is the same for every task.
_WRITE_RULE = (
    "You may write text to notes/<name> and scripts/<name> with `write`; scripts are never run."
)
SHELL_GUIDE = """You may write text to notes/<name> and scripts/<name> with `write` and change it
with `edit` (at most 16 KiB per file, 32 files and 256 KiB per episode).

`bash` runs a command in this container, starting in /workspace:
- There is no network. Only notes/, scripts/ and /tmp can be written; /tmp is scratch
  space of {tmp} that may be emptied when a command is stopped.
- Files cannot be executed directly. Run `python scripts/x.py` or `sh scripts/x.sh`,
  not `./scripts/x.py`.
- {stopped} Everything it started ends with it:
  nothing keeps running in the background between calls.
- After each command, anything in notes/ or scripts/ that is not a plain UTF-8 text file
  within the limits above is removed, and the result says so. Keep large or binary
  output in /tmp.
- When a result is truncated it names a "Full output" file; that file is not kept.
  Run the command again with a filter such as `| tail -n 50` or `| grep`."""
_STOPPED = "A command is stopped after {timeout:g} seconds."
# With the robot module a command may run longer while a program it runs keeps acting.
_STOPPED_ROBOT = (
    "A command is stopped after {timeout:g} seconds without a robot action by a program it\n"
    "  runs, and after {robot:g} seconds in any case."
)

# Opt-in robot module (driver.options.workspace.robot_cli); the same text for every task.
ROBOT_MODULE_GUIDE = """
A program you run with `bash` can act on the robot through the `robot` module:

    from robot import observe, locate, move, grasp, release, wait

Each function takes the arguments of the tool with the same name and returns the same
result as a dict. `python -m robot --help` lists them; `python -m robot <tool> --json
'<arguments>'` calls one from the shell. Every call a program makes is one robot action
and uses the episode's steps exactly like calling the tool yourself. A program cannot
call `finish`. Results that come with camera images list the saved files under "images"
(obs/call_N/...); the program gets paths, not pixels. When the `bash` call returns, its
result is the program's output followed by the current camera images. A program is
stopped when the episode ends or after the robot actions allowed in one `bash` call.
"""
# With robot_cli.stop_after_failure only (the relay's rule; its help text says the same).
ROBOT_STOP_GUIDE = """A program is also stopped after its first grasp without contact or its first
move that ends unreachable or stalled more than 1.5 cm from its target; before that
it may still make up to two release or move calls to open and lift clear.
"""


def workspace_readme(
    *,
    facts_guide: bool = False,
    shell: PiShellTools | None = None,
    robot_cli: bool = False,
    robot_stop: bool = False,
) -> str:
    """The README the agent reads, with the opt-in guides.

    Without the shell and the robot module it is byte-identical to the README
    of earlier methods; ``robot_stop`` adds the stop-after-failure rule.
    """

    readme = WORKSPACE_README
    if shell is not None:
        options = shell.options
        stopped = (
            _STOPPED_ROBOT.format(timeout=options.timeout_s, robot=options.max_timeout_s)
            if robot_cli and options.max_timeout_s > options.timeout_s
            else _STOPPED.format(timeout=options.timeout_s)
        )
        guide = SHELL_GUIDE.format(tmp=TMP_SIZE.upper() + "B", stopped=stopped)
        if readme.count(_WRITE_RULE) != 1:
            raise RuntimeError("the workspace README lost its writing rule")
        readme = readme.replace(_WRITE_RULE, guide)
    readme = readme + FACTS_GUIDE if facts_guide else readme
    if robot_cli and robot_stop:
        return readme + ROBOT_MODULE_GUIDE + ROBOT_STOP_GUIDE
    return readme + ROBOT_MODULE_GUIDE if robot_cli else readme


def interface_sha256(
    tool_ids: Iterable[str],
    pi_tools: PiFileTools | None = None,
    *,
    facts_guide: bool = False,
    compaction: bool = False,
    shell: PiShellTools | None = None,
    robot_cli: dict | None = None,
) -> str:
    """Digest of what the agent is told: the README, the granted tool specs and,
    with the compaction guide, the focus its context summaries are written with.

    With Pi's file tools it also covers the Pi version and our adapter, which
    together decide what the tools return; with the shell, its adapter and the
    limits a command runs under.
    """

    granted = set(tool_ids)
    specs = EPISODE_SPECS if pi_tools is None else pi_tools.specs
    if shell is not None:
        specs = (*specs, *shell.specs)
    tools = [spec.to_openai_tool() for spec in specs if spec.tool_id in granted]
    contract: dict = {
        "readme": workspace_readme(
            facts_guide=facts_guide,
            shell=shell,
            robot_cli=robot_cli is not None,
            robot_stop=bool(robot_cli and robot_cli.get("stop_after_failure")),
        ),
        "tools": tools,
    }
    if robot_cli is not None:
        # The robot module's identity: its file, protocol and per-call limits.
        contract["robot_cli"] = dict(robot_cli)
    if pi_tools is not None:
        contract["pi_file_tools"] = pi_tools.identity()
    if shell is not None:
        contract["shell"] = shell.identity()
    if compaction:
        contract["compaction_guide"] = compaction_guide(facts_guide=facts_guide)
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_WORKER = Path(__file__).with_name("_episode_worker.py")
_BOUNDED_CORE = Path(__file__).with_name("_bounded_write_worker.py")
_CITED_CALL = re.compile(r"obs/call_(\d{4,6})")
# Pi's read pages at 50 KB; its other tools stay below that with their notices.
_PI_OUTPUT_BYTES = 64 * 1024


class PodmanEpisodeWorkspaceExecutor(PodmanBoundedWorkspaceExecutor):
    """One episode's workspace: harness files, agent notes, public snapshots."""

    _kind = "rootless_podman_episode_workspace"
    _writable_mounts = frozenset({"/workspace/notes", "/workspace/scripts"})
    _public_prefixes = ("robokit/", "skills/", "memory/")
    _output_bytes = 8192 + 128
    _capture_bytes = 65536

    def __init__(
        self,
        root,
        files,
        *,
        max_calls=256,
        keep_key_frames=False,
        pi_tools=None,
        shell=None,
        **options,
    ):
        if type(keep_key_frames) is not bool:
            raise TypeError("keep_key_frames must be boolean")
        super().__init__(root, files, max_calls=max_calls, **options)
        if pi_tools is not None and not isinstance(pi_tools, PiFileTools):
            raise TypeError("pi_tools must be PiFileTools")
        if shell is not None and (not isinstance(shell, PiShellTools) or pi_tools is None):
            raise TypeError("shell must be PiShellTools and requires pi_tools")
        self._pi = pi_tools
        self._shell = shell
        specs = EPISODE_SPECS if pi_tools is None else pi_tools.specs
        self.catalog = ToolCatalog(specs if shell is None else (*specs, *shell.specs))
        # None until the container exists; then the limits the engine enforces as cgroup
        # limits (a subset of _CGROUP_CONTROLLERS); runner rlimits cover the rest.
        self._cgroup_limits: frozenset[str] | None = None
        self._shell_observed: dict = {}
        self._shell_receipts: dict[str, dict] = {}
        self._keep_key_frames = keep_key_frames
        self._harness: HarnessArea | None = None
        self._images: dict[str, tuple[str, bytes]] = {}
        self._current_call: str | None = None
        self._export_digest: str | None = None
        self._image_lock = threading.Lock()

    @property
    def _survives_timeout(self):
        """With the shell a call that runs out of time fails alone; without it, as
        on earlier methods, it ends the workspace."""

        return self._shell is not None

    def _init_program(self):
        return _IDLE if self._shell is None else _IDLE_UNDUMPABLE

    # -- harness interface (host side) -----------------------------------
    def put(self, path: str, data: bytes) -> dict:
        with self._lock:
            return self._area().put(path, data)

    def append(self, path: str, record: object) -> dict:
        with self._lock:
            return self._area().append(path, record)

    def manifest(self) -> dict:
        with self._lock:
            return self._area().manifest() if self._harness is not None else {}

    def export(self, destination) -> str:
        """Archive harness files and agent notes before the workspace closes."""

        with self._lock:
            digest = self._area().export(Path(destination) / "harness")
            for path, content in sorted(self._files.items()):
                if path.startswith(("notes/", "scripts/")):
                    target = Path(destination) / "agent" / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
            self._export_digest = digest
            return digest

    def take_image(self, call_id: str) -> tuple[str, bytes] | None:
        """Return the image a ``read`` call attached, at most once."""

        with self._image_lock:
            return self._images.pop(call_id, None)

    def _cited_calls(self) -> set[int]:
        """The obs/call_N directories the agent's notes cite.

        The harness area asks during a harness write, which holds the lock
        that also serializes the agent's ``write``.
        """

        return {
            int(match.group(1))
            for path, text in self._files.items()
            if path.startswith("notes/")
            for match in _CITED_CALL.finditer(text)
        }

    def _area(self) -> HarnessArea:
        if self._harness is None:
            raise RuntimeError("episode workspace is not prepared")
        if self._closed or self._failed:
            # Closing removed the temporary directory; later writes must not
            # recreate files that nothing would remove.
            raise RuntimeError("episode workspace is closed")
        return self._harness

    # -- evidence ----------------------------------------------------------
    @property
    def execution_evidence(self):
        with self._lock:
            evidence = super().execution_evidence
            manifest = self._harness.manifest() if self._harness is not None else {}
            evidence.update(
                {
                    "harness_files": len(manifest),
                    "harness_bytes": sum(int(r["bytes"]) for r in manifest.values()),
                    "evicted_observation_calls": (
                        self._harness.evicted_calls if self._harness is not None else []
                    ),
                    "export_sha256": self._export_digest,
                    "resource_scope": "fixed file worker; no aggregate cgroup quota claim",
                }
            )
            if self._shell is not None:
                evidence.update(self._shell_evidence())
            return evidence

    def _shell_evidence(self):
        """What bounds a command, as enforced on this engine rather than as configured."""

        options = self._shell.options
        if self._cgroup_limits is None:
            enforcement, scope = None, "shell enabled; the container was not created"
        else:
            # Per limit: a cgroup limit on the container, or the runner's fallback.
            enforcement = {
                name: "cgroup" if name in self._cgroup_limits else fallback
                for name, fallback in _LIMIT_FALLBACKS.items()
            }
            scope = (
                "per limit: cgroup = enforced on the container (memory without swap); "
                "runner_watch = the runner samples the container's tasks or the resident "
                "memory of its processes every 0.1 s and stops the command past the limit "
                "(a burst shorter than that is not seen; RLIMIT_NPROC at 4x and RLIMIT_AS "
                "per process remain as backstops); "
                "none = not contained (CPU affinity is set but the command can widen it)"
            )
        return {
            "fixed_file_operations_only": False,
            "shell_enabled": True,
            "resource_scope": scope,
            "resource_limits": {
                "requested": {
                    "pids_limit": options.pids_limit,
                    "memory": options.memory,
                    "cpus": options.cpus,
                },
                "enforcement": enforcement,
                # As the runner of the last command saw them from inside.
                "observed": dict(self._shell_observed),
                "file_size_bytes": FILE_SIZE_LIMIT_BYTES,
                "tmp_size": TMP_SIZE,
                # Host-side watch of notes/ and scripts/ while a command runs.
                "agent_area_watch": {
                    "max_bytes": AGENT_AREA_MAX_BYTES,
                    "max_entries": AGENT_AREA_MAX_ENTRIES,
                    "min_free_bytes": AGENT_AREA_MIN_FREE_BYTES,
                    "interval_s": _WATCH_INTERVAL_S,
                },
            },
        }

    def take_shell_receipt(self, call_id: str) -> dict | None:
        """What a ``bash`` call did (exit code, time, output sizes), at most once."""

        with self._image_lock:
            return self._shell_receipts.pop(call_id, None)

    def note_robot_activity(self) -> None:
        """Tell the running ``bash`` call that its command drove the robot.

        Such a call may run up to ``shell.robot_timeout_s`` (set from
        ``robot_cli.bash_timeout_s``) instead of ``shell.timeout_s``, while the
        last robot action is less than ``shell.timeout_s`` ago. Called by the
        robot relay before and after it steps each action of the program, on
        the thread of the ``bash`` step.
        """

        if self._shell is not None and self._temporary is not None:
            (self._temporary / "robot-activity").touch()

    # -- container layout --------------------------------------------------
    def _configure_mounts(self, data, reader, metadata):
        self._harness = HarnessArea(
            self._temporary / "harness",
            cited_calls=self._cited_calls if self._keep_key_frames else None,
        )
        agent = self._temporary / "agent"
        agent.mkdir(mode=0o700)
        for name in ("notes", "scripts"):
            (agent / name).mkdir(mode=0o700)
        core = self._temporary / "readonly-core.py"
        core.write_bytes(Path(__file__).with_name("_readonly_worker.py").read_bytes())
        core.chmod(0o444)
        bounded = self._temporary / "bounded-core.py"
        bounded.write_bytes(_BOUNDED_CORE.read_bytes())
        bounded.chmod(0o444)
        reader.chmod(0o600)
        reader.write_bytes(_WORKER.read_bytes())
        reader.chmod(0o444)
        self._mounts = {
            "/workspace": self._harness.root,
            "/workspace/notes": agent / "notes",
            "/workspace/scripts": agent / "scripts",
            "/opt/workspace-reader.py": reader,
            "/opt/readonly-core.py": core,
            "/opt/bounded-core.py": bounded,
            "/opt/workspace-manifest.json": metadata,
        }
        if self._pi is not None:
            operations = self._temporary / "pi-operations.py"
            operations.write_bytes(OPERATIONS.read_bytes())
            operations.chmod(0o444)
            self._mounts["/opt/pi-operations.py"] = operations
        for name in ("robokit", "skills", "memory"):
            if (data / name).is_dir():
                self._mounts["/workspace/" + name] = data / name
        self._mounts.update(self._extra_mounts())

    def _extra_mounts(self):
        """Further read-only mounts as ``{container path: host path}``.

        The one place to add a file or directory to the container; options
        for ``podman create`` go in :meth:`_extra_container_arguments` and
        variables for commands in :meth:`_shell_environment`.
        """

        mounts = {}
        if self._shell is not None:
            runner = self._temporary / "shell-runner.py"
            runner.write_bytes(SUPERVISOR.read_bytes())
            runner.chmod(0o444)
            mounts["/opt/shell-runner.py"] = runner
        if self._robot is not None:
            # The robot module and its Unix socket, both read-only (see attach_robot).
            mounts.update(self._robot.mounts)
        return mounts

    def _extra_container_arguments(self):
        arguments = super()._extra_container_arguments()
        if self._shell is None:
            return arguments
        options = self._shell.options
        # Each limit is passed only when its controller is delegated to this engine:
        # rootless cgroup v1 ignores all of them, and a cgroup v2 host may delegate
        # only some (Podman refuses to start a container with --cpus and no cpu).
        host = self._engine_info.get("host", {})
        controllers = (
            set(host.get("cgroupControllers") or ()) if host.get("cgroupVersion") == "v2" else set()
        )
        self._cgroup_limits = frozenset(
            name for name, controller in _CGROUP_CONTROLLERS.items() if controller in controllers
        )
        if "pids_limit" in self._cgroup_limits:
            arguments.append(f"--pids-limit={options.pids_limit}")
        if "memory" in self._cgroup_limits:
            # Without --memory-swap the container may use as much swap again.
            arguments += [f"--memory={options.memory}", f"--memory-swap={options.memory}"]
        if "cpus" in self._cgroup_limits:
            arguments.append(f"--cpus={options.cpus:g}")
        # Scratch space for commands; the root file system stays read-only.
        return [*arguments, f"--tmpfs=/tmp:rw,noexec,nosuid,nodev,size={TMP_SIZE}"]

    def _shell_environment(self):
        """Variables added to the fixed environment of every command.

        With the robot module, ``PYTHONPATH`` lets a program ``import robot``.
        When skills are mounted under ``/workspace/skills/<name>/scripts``, those
        read-only script directories are appended to ``PYTHONPATH`` so programs can
        import skill helpers directly without ``sys.path`` boilerplate.
        """

        env = {} if self._robot is None else dict(self._robot.container_environment)
        skill_dirs = sorted(
            {
                f"/workspace/{parts[0]}/{parts[1]}/{parts[2]}"
                for path in self._files
                for parts in (path.split("/"),)
                if len(parts) == 4 and parts[0] == "skills" and parts[2] == "scripts"
            }
        )
        if skill_dirs:
            existing = env.get("PYTHONPATH", "")
            parts = ([existing] if existing else []) + skill_dirs
            env["PYTHONPATH"] = ":".join(parts)
        return env

    def call_timeout_s(self, tool_id):
        """The time one call of ``tool_id`` may take when the tool sets its own limit.

        A ``bash`` command may run up to the shell's longest limit (with the robot
        module, ``robot_cli.bash_timeout_s``), longer than the Environment's
        per-action tool timeout; the Environment gives such a call this much time.
        Until one call has completed, a workspace tool may take ``setup_timeout_s``.
        ``None`` for every other call, which keeps the workspace ``timeout_s``,
        and for tools the workspace does not serve (robot tools keep the
        Environment's per-action timeout).
        """

        if tool_id not in {spec.tool_id for spec in self.catalog.list_specs()}:
            return None
        if self._shell is not None and tool_id == "bash":
            return self._shell.options.max_timeout_s + CALL_OVERHEAD_S
        if not any(row.get("completed") for row in self._calls):
            # Until one call has completed, a call may take as long as the setup:
            # the first Node and engine round trips are the slowest on a loaded host.
            return max(self._timeout, self.setup_timeout_s)
        return None

    def _call_timeout_s(self, request):
        own = self.call_timeout_s(request.tool_id)
        return super()._call_timeout_s(request) if own is None else own

    def _validate_kernel_facts(self, facts):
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

    # -- agent files ----------------------------------------------------------
    def _recover(self):
        super()._recover()
        # The stopped call may have been in the middle of a write.
        self._resync()

    def _resync(self):
        """Make the record of the agent's files match notes/ and scripts/ again.

        The fixed worker refuses to run when the two differ. Entries that break
        the write rules (a name other than notes/<name> or scripts/<name>, not
        a plain UTF-8 text file, over 16 KiB, over the episode quota) are
        removed; the result lists them as ``(path, reason)``.
        """

        kept, removed, total = {}, [], 0
        entries = []
        bases = {}
        try:
            for directory in ("notes", "scripts"):
                bases[directory] = _open_agent_root(self._temporary / "agent" / directory)
                entries += [
                    (f"{directory}/{name}", directory, name)
                    for name in os.listdir(bases[directory])
                ]
            # Files the harness already knows keep their place in the quota.
            for path, directory, name in sorted(
                entries, key=lambda e: (e[0] not in self._written, e[0])
            ):
                reason, text = None, None
                try:
                    writable_path(path)
                    reason, text = self._read_agent_file(
                        bases[directory], name, files=len(kept), total=total
                    )
                except UnicodeDecodeError:
                    reason = "not UTF-8 text"
                except ValueError:
                    reason = "not named notes/<name> or scripts/<name>"
                if reason is None:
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
        for path in [name for name in self._files if name.startswith(("notes/", "scripts/"))]:
            del self._files[path]
        self._files.update(kept)
        self._written = {
            path: hashlib.sha256(text.encode("utf-8")).hexdigest() for path, text in kept.items()
        }
        return removed

    @staticmethod
    def _read_agent_file(base_fd, name, *, files, total):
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

    # -- requests ------------------------------------------------------------
    def _preflight(self, request, context):
        if self._pi is None:
            return super()._preflight(request, context)
        # Pi's own limits differ (ls 500 and find 1000 entries, grep context):
        # bound only their type and size, then run the common checks without them.
        for key in ("offset", "limit", "context"):
            value = request.arguments.get(key)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 <= value <= 100000
            ):
                return self._error(request, "invalid_arguments", "Use a bounded number.")
        if request.tool_id == "bash":
            command = request.arguments.get("command")
            if (
                not isinstance(command, str)
                or len(command.encode("utf-8", "replace")) > MAX_COMMAND_BYTES
            ):
                return self._error(request, "invalid_arguments", "Use a command of at most 32 KiB.")
        trimmed = {
            k: v for k, v in request.arguments.items() if k not in ("offset", "limit", "context")
        }
        return super()._preflight(dataclasses.replace(request, arguments=trimmed), context)

    def _path_error(self, request, path):
        if request.tool_id != "write":
            return None  # Existence is checked inside the worker and refused there.
        if self._pi is None:
            return super()._path_error(request, path)
        # Pi's write replaces a file without a digest; the worker keeps the quotas.
        try:
            writable_path(path)
        except ValueError:
            return self._error(
                request, "path_forbidden", "Write requires notes/name or scripts/name."
            )
        if len(request.arguments.get("content", "").encode("utf-8", "replace")) > MAX_WRITE_BYTES:
            return self._error(request, "content_limit", "Write content exceeds 16 KiB.")
        return None

    @staticmethod
    def _relative_write(request):
        """Let ``write`` take /workspace/notes/name like the other workspace tools."""

        path = request.arguments.get("path") if request.tool_id == "write" else None
        if isinstance(path, str) and path.startswith("/workspace/"):
            arguments = {**request.arguments, "path": path[len("/workspace/") :]}
            return dataclasses.replace(request, arguments=arguments)
        return request

    def preflight(self, request, context):
        if self._pi is None:
            request = self._relative_write(request)
        return super().preflight(request, context)

    def execute(self, request, context):
        if self._pi is None:
            request = self._relative_write(request)
        # Name the call only while holding the lock; a concurrent call that is
        # refused as busy must not redirect an attached image.
        if not self._lock.acquire(blocking=False):
            return super().execute(request, context)
        try:
            self._current_call = request.call_id
            return super().execute(request, context)
        finally:
            self._current_call = None
            self._lock.release()

    def _read_worker(self, tool, arguments, deadline):
        if self._pi is not None:
            return self._pi_call(tool, arguments, deadline)
        if tool == "read" and self._harness is not None:
            path = normalized_path(arguments.get("path", "."))
            if is_image(path):
                return self._attach_image(path)
        output = super()._read_worker(tool, arguments, deadline)
        if self._last_worker_result.get("refused"):
            raise WorkspaceRefusal(output)
        return output

    def _attach_image(self, path):
        if path not in self._harness.manifest():
            raise WorkspaceRefusal(f"No such image: {path}")
        data = self._harness.read(path)
        media = "image/png" if path.endswith(".png") else "image/jpeg"
        with self._image_lock:
            self._images[self._current_call] = (media, data)
        return f"Attached image {path} ({len(data)} bytes)."

    def _pi_call(self, tool, arguments, deadline):
        """Run Pi's own tool; its file operations run in this container."""

        request = {
            "tool": tool,
            "arguments": dict(arguments),
            "call_id": self._current_call or "prepare",
            "engine": self._engine,
            "engine_env": self._env,
            "container": self._container,
            "python": self._python,
            "written": self._written,
        }
        tools = self._pi
        if self._shell is not None and tool in SHELL_TOOL_IDS:
            tools = self._shell
            request["shell"] = self._shell_request(deadline)

        def call():
            return tools.call(request, timeout_s=max(0.001, deadline - time.monotonic()))

        watch: dict = {}
        if tool == "bash":
            # Set by the area watch or the robot relay: the command is stopped like
            # at a timeout (pi_shell_tools.mjs), and the container restarted after.
            stop = threading.Event()

            def call():  # noqa: F811 - a bash call can be stopped while it runs
                with self._watching_agent_area(stop, watch):
                    return tools.call(
                        request, timeout_s=max(0.001, deadline - time.monotonic()), stop=stop
                    )

        if self._robot is not None and tool == "bash":
            # The command runs on a helper thread while the robot actions of its
            # program are stepped here, on the thread of this bash step. Actions are
            # admitted until the longest time this command may run; the relay stops
            # the program when the episode ends or the call's actions are used up.
            result = self._robot.during_bash(
                self._current_call,
                call,
                timeout_s=request["shell"]["robot_timeout_s"],
                stop=stop.set,
            )
        else:
            result = call()
        # A command is not a file operation, and Pi refuses a malformed edit before
        # it reads the file; every other call reports the kernel facts it ran under.
        if not result["kernel_facts"] and not (
            tools is self._shell and (tool == "bash" or result["isError"])
        ):
            raise RuntimeError("Pi file tool made no workspace operation")
        for facts in result["kernel_facts"]:
            self._validate_kernel_facts(facts)
            self._facts = facts
        for written in result["writes"]:
            path = normalized_path(arguments.get("path", ""))
            # Pi's edit computes the new text; the adapter returns it with the receipt.
            content = written.pop("content", None) if tool == "edit" else arguments.get("content")
            if (
                tool not in ("write", "edit")
                or not isinstance(content, str)
                or written
                != {
                    "path": path,
                    "bytes": len(content.encode("utf-8")),
                    "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
                }
            ):
                raise RuntimeError("workspace write receipt identity mismatch")
            self._written[path] = written["sha256"]
            self._files[path] = content
        texts = [b["text"] for b in result["content"] if b.get("type") == "text"]
        images = [b for b in result["content"] if b.get("type") == "image"]
        text = "\n".join(t for t in texts if isinstance(t, str))
        if tool == "bash":
            text = self._finish_bash(result["shell"], text, watch)
        if len(images) > 1 or len(text.encode("utf-8")) > _PI_OUTPUT_BYTES:
            raise RuntimeError("Pi file tool returned an oversized result")
        if result["isError"]:
            raise WorkspaceRefusal(text)
        if images:
            media, data = images[0].get("mimeType"), base64.b64decode(images[0].get("data", ""))
            if media not in {"image/png", "image/jpeg"} or len(data) > MAX_OBS_FILE_BYTES:
                raise RuntimeError("Pi file tool returned an unexpected image")
            with self._image_lock:
                self._images[self._current_call] = (media, data)
        return text

    def _shell_request(self, deadline):
        """The limits one command runs under, within what is left of this call."""

        options = self._shell.options
        # The call's deadline leaves CALL_OVERHEAD_S around the command; the limits
        # shrink only when the Environment gave this call less time than that.
        budget = max(1, math.floor(deadline - time.monotonic() - CALL_OVERHEAD_S / 2))
        activity = self._temporary / "robot-activity"
        activity.unlink(missing_ok=True)
        limits = {"file_size": FILE_SIZE_LIMIT_BYTES}
        enforced = self._cgroup_limits or frozenset()
        if "pids_limit" not in enforced:
            limits["processes"] = options.pids_limit
        if "memory" not in enforced:
            limits["address_space"] = memory_bytes(options.memory)
            limits["memory"] = memory_bytes(options.memory)
        if "cpus" not in enforced:
            limits.update(
                cpu_affinity=max(1, math.ceil(options.cpus)),
                cpu_offset=int(self._nonce[:8], 16),
            )
        return {
            "timeout_s": min(options.timeout_s, budget),
            "robot_timeout_s": min(options.max_timeout_s, budget),
            "activity_file": str(activity),
            "output_limit": OUTPUT_LIMIT_BYTES,
            "limits": limits,
            "threads": max(1, math.ceil(options.cpus)),
            "env": self._shell_environment(),
        }

    @contextlib.contextmanager
    def _watching_agent_area(self, stop, verdict):
        """Watch notes/ and scripts/ while a command runs; stop it past the bounds.

        They are host directories (bind mounts) whose quota is applied only after
        the call, so a command could otherwise fill the host file system until
        its time limit. Past a bound ``stop`` is set (the command is stopped like
        at a timeout) and, if the call has not ended ``_HARD_STOP_S`` later, the
        container is stopped. ``verdict`` then holds what was seen.
        """

        agent = self._temporary / "agent"
        directories = (agent / "notes", agent / "scripts")
        finished = threading.Event()

        def free_bytes():
            info = os.statvfs(agent)
            return info.f_bavail * info.f_frsize

        def watch():
            try:
                free_at_start = free_bytes()
                while not finished.wait(_WATCH_INTERVAL_S):
                    size, entries = agent_area_usage(
                        directories, max_entries=AGENT_AREA_MAX_ENTRIES
                    )
                    free = free_bytes()
                    if (
                        size > AGENT_AREA_MAX_BYTES
                        or entries > AGENT_AREA_MAX_ENTRIES
                        or (free < AGENT_AREA_MIN_FREE_BYTES and free < free_at_start)
                    ):
                        verdict.update(bytes=size, entries=entries, free_bytes=free)
                        break
                else:
                    return
            except Exception as error:  # noqa: BLE001 - an unreadable area stops the command
                verdict.update(error=type(error).__name__)
            stop.set()
            if not finished.wait(_HARD_STOP_S):
                verdict["container_stopped"] = True
                try:
                    self._run(
                        ["stop", "--time", "0", self._container],
                        time.monotonic() + 30,
                        cleanup=True,
                    )
                except Exception:  # noqa: BLE001 - the lost runner then restarts it again
                    pass

        watcher = threading.Thread(target=watch, name="agent-area-watch", daemon=True)
        watcher.start()
        try:
            yield
        finally:
            finished.set()
            watcher.join()

    def _container_is_idle(self):
        """True when, seen from the engine, only the container's init is running.

        Checked from the host after each command, independently of what the
        runner inside reported. A process that is still exiting gets a moment.
        """

        for attempt in range(5):
            if attempt:
                time.sleep(0.2)
            try:
                code, output = self._run(
                    ["top", self._container, "pid"], time.monotonic() + 30, cleanup=True
                )
            except Exception:  # noqa: BLE001 - unknown means not idle
                return False
            if code:
                return False
            if output.split() == ["PID", "1"]:
                return True
        return False

    def _finish_bash(self, facts, text, watch=None):
        """Record what the command did and bring the agent's files back under the rules."""

        runner = facts.get("runner") or {}
        watch = watch or {}
        # The runner's status is trusted only for a command that ended by itself
        # and was not stopped; otherwise, or when the engine shows any process
        # besides init, the container is restarted: that ends everything in it.
        doubt = bool(
            facts.get("lost")
            or facts.get("timed_out")
            or facts.get("output_capped")
            or facts.get("stopped_by_host")
            or watch
            or not isinstance(runner.get("exit_code"), int)
            or runner.get("stopped") is not False
            or runner.get("processes_left")
        )
        restarted = doubt or not self._container_is_idle()
        if restarted:
            # Nothing confirmed that the command and its children ended.
            super()._recover()
        exceeded = runner.get("exceeded") or {}
        failure = runner.get("runner_error")
        if isinstance(failure, str) and failure:
            failure = failure[:_MAX_ERROR_CHARS]
            text += (
                f"\n\n[The workspace could not run the command ({failure}). This is a fault "
                "of the workspace, not of the command; the container was restarted.]"
            )
        else:
            failure = None
        if exceeded:
            what = (
                f"more than {self._shell.options.pids_limit} processes and threads"
                if "processes" in exceeded
                else f"more than {memory_bytes(self._shell.options.memory) // 2**20} MiB of memory"
            )
            text += f"\n\n[The command was stopped: together its processes used {what}.]"
        if watch:
            text += (
                "\n\n[The command was stopped: while it ran, notes/ and scripts/ grew past "
                f"{AGENT_AREA_MAX_BYTES // (1024 * 1024)} MiB or {AGENT_AREA_MAX_ENTRIES} "
                "entries, or the host disk ran low. Use /tmp for large or many files.]"
            )
        self._shell_observed = {
            key: runner[key] for key in ("limits", "cgroup", "shell") if key in runner
        }
        removed = self._resync()
        if removed:
            listed = "; ".join(f"{path} ({reason})" for path, reason in removed[:10])
            more = f" and {len(removed) - 10} more" if len(removed) > 10 else ""
            text += (
                f"\n\n[Removed from the workspace: {listed}{more}. notes/<name> and "
                "scripts/<name> hold plain UTF-8 text files of at most 16 KiB, 32 files and "
                "256 KiB per episode; use /tmp for anything else.]"
            )
        receipt = {
            key: facts.get(key)
            for key in (
                "command_bytes",
                "exit_code",
                "duration_s",
                "timeout_s",
                "timed_out",
                "timeout_extended",
                "output_bytes",
                "output_capped",
            )
        }
        receipt.update(
            returned_bytes=len(text.encode("utf-8")),
            container_restarted=restarted,
            removed_files=[path for path, _ in removed],
            stopped_by_host=bool(facts.get("stopped_by_host")),
        )
        if exceeded:
            receipt["limit_exceeded"] = dict(exceeded)
        if failure:
            receipt["runner_error"] = failure
        if watch:
            receipt["agent_area_exceeded"] = dict(watch)
        self._calls[-1]["shell"] = receipt
        with self._image_lock:
            self._shell_receipts[self._current_call] = receipt
        return text

    # -- robot module (opt-in) -------------------------------------------------
    # A relay object that owns a Unix socket and the read-only ``robot`` module.
    # Both are mounted into the container (_extra_mounts); programs find the
    # module through PYTHONPATH in the fixed environment of every ``bash``
    # command (_shell_environment). The relay serves a program only while the
    # ``bash`` call that started it runs (_pi_call).
    _robot = None

    def attach_robot(self, relay):
        """Mount ``relay`` into this workspace's container; call before ``prepare``."""

        with self._lock:
            if self._container is not None or self._closed or self._robot is not None:
                raise RuntimeError("the robot module must be attached once, before the container")
            if not callable(getattr(relay, "during_bash", None)) or not relay.mounts:
                raise TypeError("attach_robot requires a robot relay")
            self._robot = relay

    @property
    def robot_relay(self):
        return self._robot

    def _close(self):
        try:
            super()._close()
        finally:
            if self._robot is not None:
                # The socket and module directory go with the container.
                self._robot.close()
