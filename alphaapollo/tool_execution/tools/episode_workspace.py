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

import dataclasses
import hashlib
import json
import re
import threading
from collections.abc import Iterable
from pathlib import Path

from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools._harness_area import HarnessArea, is_image
from alphaapollo.tool_execution.tools._readonly_worker import normalized_path
from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.tool_execution.tools.bounded_workspace import (
    WRITE_SPEC,
    PodmanBoundedWorkspaceExecutor,
)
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


def workspace_readme(*, facts_guide: bool = False) -> str:
    """The README the agent reads, with the opt-in facts guide appended."""

    return WORKSPACE_README + FACTS_GUIDE if facts_guide else WORKSPACE_README


def interface_sha256(tool_ids: Iterable[str], *, facts_guide: bool = False) -> str:
    """Digest of what the agent is told: the README and the granted tool specs."""

    granted = set(tool_ids)
    tools = [spec.to_openai_tool() for spec in EPISODE_SPECS if spec.tool_id in granted]
    contract = {"readme": workspace_readme(facts_guide=facts_guide), "tools": tools}
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


_WORKER = Path(__file__).with_name("_episode_worker.py")
_BOUNDED_CORE = Path(__file__).with_name("_bounded_write_worker.py")
_CITED_CALL = re.compile(r"obs/call_(\d{4,6})")


class PodmanEpisodeWorkspaceExecutor(PodmanBoundedWorkspaceExecutor):
    """One episode's workspace: harness files, agent notes, public snapshots."""

    _kind = "rootless_podman_episode_workspace"
    _writable_mounts = frozenset({"/workspace/notes", "/workspace/scripts"})
    _public_prefixes = ("robokit/", "skills/", "memory/")
    _output_bytes = 8192 + 128
    _capture_bytes = 65536

    def __init__(self, root, files, *, max_calls=256, keep_key_frames=False, **options):
        if type(keep_key_frames) is not bool:
            raise TypeError("keep_key_frames must be boolean")
        super().__init__(root, files, max_calls=max_calls, **options)
        self.catalog = ToolCatalog(EPISODE_SPECS)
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

    # -- requests ------------------------------------------------------------
    def _path_error(self, request, path):
        if request.tool_id == "write":
            return super()._path_error(request, path)
        return None  # Existence is checked inside the worker and refused there.

    @staticmethod
    def _relative_write(request):
        """Let ``write`` take /workspace/notes/name like the other workspace tools."""

        path = request.arguments.get("path") if request.tool_id == "write" else None
        if isinstance(path, str) and path.startswith("/workspace/"):
            arguments = {**request.arguments, "path": path[len("/workspace/") :]}
            return dataclasses.replace(request, arguments=arguments)
        return request

    def preflight(self, request, context):
        return super().preflight(self._relative_write(request), context)

    def execute(self, request, context):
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
