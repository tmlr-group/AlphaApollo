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
import dataclasses
import hashlib
import json
import os
import re
import shutil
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
from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.tool_execution.tools.bounded_workspace import (
    WRITE_SPEC,
    PodmanBoundedWorkspaceExecutor,
)
from alphaapollo.tool_execution.tools.pi_file_tools import OPERATIONS, PiFileTools
from alphaapollo.tool_execution.tools.readonly_podman import WorkspaceRefusal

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
WORKSPACE_TOOL_IDS = ("read", "ls", "grep", "find", "write")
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


def workspace_readme(*, facts_guide: bool = False) -> str:
    """The README the agent reads, with the opt-in facts guide appended."""

    return WORKSPACE_README + FACTS_GUIDE if facts_guide else WORKSPACE_README


def interface_sha256(
    tool_ids: Iterable[str],
    pi_tools: PiFileTools | None = None,
    *,
    facts_guide: bool = False,
    compaction: bool = False,
) -> str:
    """Digest of what the agent is told: the README, the granted tool specs and,
    with the compaction guide, the focus its context summaries are written with.

    With Pi's file tools it also covers the Pi version and our adapter, which
    together decide what the tools return.
    """

    granted = set(tool_ids)
    specs = EPISODE_SPECS if pi_tools is None else pi_tools.specs
    tools = [spec.to_openai_tool() for spec in specs if spec.tool_id in granted]
    contract: dict = {"readme": workspace_readme(facts_guide=facts_guide), "tools": tools}
    if pi_tools is not None:
        contract["pi_file_tools"] = pi_tools.identity()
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
    _survives_timeout = True
    _writable_mounts = frozenset({"/workspace/notes", "/workspace/scripts"})
    _public_prefixes = ("robokit/", "skills/", "memory/")
    _output_bytes = 8192 + 128
    _capture_bytes = 65536

    def __init__(
        self, root, files, *, max_calls=256, keep_key_frames=False, pi_tools=None, **options
    ):
        if type(keep_key_frames) is not bool:
            raise TypeError("keep_key_frames must be boolean")
        super().__init__(root, files, max_calls=max_calls, **options)
        if pi_tools is not None and not isinstance(pi_tools, PiFileTools):
            raise TypeError("pi_tools must be PiFileTools")
        self._pi = pi_tools
        self.catalog = ToolCatalog(EPISODE_SPECS if pi_tools is None else pi_tools.specs)
        self._keep_key_frames = keep_key_frames
        self._harness: HarnessArea | None = None
        self._images: dict[str, tuple[str, bytes]] = {}
        self._current_call: str | None = None
        self._export_digest: str | None = None
        self._image_lock = threading.Lock()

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
            return evidence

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
        for directory in ("notes", "scripts"):
            base = self._temporary / "agent" / directory
            entries += [(f"{directory}/{name}", base / name) for name in os.listdir(base)]
        # Files the harness already knows keep their place in the quota.
        for path, source in sorted(entries, key=lambda e: (e[0] not in self._written, e[0])):
            reason, text = None, None
            try:
                writable_path(path)
                info = source.lstat()
                if not source.is_file() or source.is_symlink() or info.st_nlink != 1:
                    reason = "not a plain file"
                elif info.st_size > MAX_WRITE_BYTES:
                    reason = "larger than 16 KiB"
                elif len(kept) >= MAX_WRITTEN_FILES or total + info.st_size > MAX_WRITTEN_BYTES:
                    reason = "over the episode quota"
                else:
                    source.chmod(0o600)
                    text = source.read_bytes().decode("utf-8")
            except UnicodeDecodeError:
                reason = "not UTF-8 text"
            except ValueError:
                reason = "not named notes/<name> or scripts/<name>"
            if reason is None:
                kept[path] = text
                total += len(text.encode("utf-8"))
                continue
            if source.is_dir() and not source.is_symlink():
                for directory in [source, *(d for d in source.rglob("*") if d.is_dir())]:
                    if not directory.is_symlink():
                        directory.chmod(0o700)
                shutil.rmtree(source)
            else:
                source.unlink()
            removed.append((path, reason))
        for path in [name for name in self._files if name.startswith(("notes/", "scripts/"))]:
            del self._files[path]
        self._files.update(kept)
        self._written = {
            path: hashlib.sha256(text.encode("utf-8")).hexdigest() for path, text in kept.items()
        }
        return removed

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

        result = self._pi.call(
            {
                "tool": tool,
                "arguments": dict(arguments),
                "call_id": self._current_call or "prepare",
                "engine": self._engine,
                "engine_env": self._env,
                "container": self._container,
                "python": self._python,
                "written": self._written,
            },
            timeout_s=max(0.001, deadline - time.monotonic()),
        )
        if not result["kernel_facts"]:
            raise RuntimeError("Pi file tool made no workspace operation")
        for facts in result["kernel_facts"]:
            self._validate_kernel_facts(facts)
        self._facts = result["kernel_facts"][-1]
        for written in result["writes"]:
            path = normalized_path(arguments.get("path", ""))
            content = arguments.get("content")
            if (
                tool != "write"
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
