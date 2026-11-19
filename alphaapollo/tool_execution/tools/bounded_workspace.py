"""Opt-in bounded file writes in a rootless workspace; no script execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools._bounded_write_worker import (
    MAX_REQUEST_BYTES,
    MAX_WRITE_BYTES,
    MAX_WRITTEN_BYTES,
    MAX_WRITTEN_FILES,
    writable_path,
)
from alphaapollo.tool_execution.tools.base import ToolSpec
from alphaapollo.tool_execution.tools.readonly_podman import (
    WORKSPACE_SPECS,
    PodmanReadOnlyWorkspaceExecutor,
)

WRITE_SPEC = ToolSpec(
    tool_id="write",
    description=(
        "Write at most 16 KiB of UTF-8 text to notes/name or scripts/name. "
        "Replacing a file requires its current expected_sha256. Text is never executed."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"},
            "expected_sha256": {"type": "string"},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
)


class PodmanBoundedWorkspaceExecutor(PodmanReadOnlyWorkspaceExecutor):
    """Fixed read/write API; unavailable aggregate quotas do not enable shell.

    Registered public files must live under robokit/. The only writable paths
    are notes/name and scripts/name, with a 32-file/256-KiB episode quota.
    Neither arbitrary Python nor shell tools are exposed. No RLIMIT_NPROC is
    changed; this fixed worker does not fork or execute model-authored code.
    """

    _kind = "rootless_podman_bounded_write"
    _writable_mounts = frozenset({"/workspace"})
    _public_prefixes = ("robokit/",)

    def __init__(self, root, files, **options):
        if any(not name.startswith(self._public_prefixes) for name in files):
            raise ValueError(
                "public files must be registered beneath " + ", ".join(self._public_prefixes)
            )
        super().__init__(root, files, **options)
        self.catalog = ToolCatalog((*WORKSPACE_SPECS, WRITE_SPEC))
        self._written = {}

    @property
    def execution_evidence(self):
        with self._lock:
            evidence = super().execution_evidence
            evidence.update(
                {
                    "fixed_reader_only": False,
                    "fixed_file_operations_only": True,
                    "shell_enabled": False,
                    "written_files": dict(self._written),
                    "write_quota_files": MAX_WRITTEN_FILES,
                    "write_quota_bytes": MAX_WRITTEN_BYTES,
                    "resource_scope": "fixed file worker; no aggregate cgroup quota claim",
                }
            )
            return evidence

    def _configure_mounts(self, data, reader, metadata):
        root = self._temporary / "workspace"
        root.mkdir(mode=0o700)
        for name in ("notes", "scripts", "robokit"):
            (root / name).mkdir(mode=0o700)
        core = self._temporary / "readonly-core.py"
        core.write_bytes(Path(__file__).with_name("_readonly_worker.py").read_bytes())
        core.chmod(0o444)
        reader.chmod(0o600)
        reader.write_bytes(Path(__file__).with_name("_bounded_write_worker.py").read_bytes())
        reader.chmod(0o444)
        self._mounts = {
            "/workspace": root,
            "/workspace/robokit": data / "robokit",
            "/opt/workspace-reader.py": reader,
            "/opt/readonly-core.py": core,
            "/opt/workspace-manifest.json": metadata,
        }

    def _extra_container_arguments(self):
        return ["--userns=keep-id:uid=65532,gid=65532"]

    def _path_error(self, request, path):
        if request.tool_id != "write":
            return super()._path_error(request, path)
        try:
            if request.arguments["path"] != path:
                raise ValueError("write path must be relative")
            writable_path(path)
        except ValueError:
            return self._error(
                request, "path_forbidden", "Write requires notes/name or scripts/name."
            )
        content = request.arguments["content"]
        if len(content) > MAX_WRITE_BYTES:
            return self._error(request, "content_limit", "Write content exceeds 16 KiB.")
        try:
            data = content.encode("utf-8")
        except UnicodeEncodeError:
            return self._error(request, "invalid_content", "Write requires valid UTF-8 text.")
        if len(data) > MAX_WRITE_BYTES:
            return self._error(request, "content_limit", "Write content exceeds 16 KiB.")
        expected = request.arguments.get("expected_sha256")
        previous = self._written.get(path)
        if expected != previous:
            return self._error(
                request, "snapshot_mismatch", "Use the current file SHA-256 to replace it."
            )
        sizes = {name: len(self._files[name].encode("utf-8")) for name in self._written}
        sizes[path] = len(content.encode("utf-8"))
        if len(sizes) > MAX_WRITTEN_FILES or sum(sizes.values()) > MAX_WRITTEN_BYTES:
            return self._error(request, "workspace_quota", "Workspace file or byte quota exceeded.")
        if (
            len(self._worker_payload(request.tool_id, request.arguments).encode("utf-8"))
            > MAX_REQUEST_BYTES
        ):
            return self._error(request, "protocol_limit", "Encoded request exceeds its bound.")
        return None

    def _worker_payload(self, tool, arguments):
        return json.dumps(
            {"tool": tool, "arguments": dict(arguments), "written": self._written},
            ensure_ascii=False,
        )

    def _validate_kernel_facts(self, facts):
        if (
            facts["uid"] != 65532
            or facts["gid"] != 65532
            or facts["capabilities"] != 0
            or facts["no_new_privileges"] is not True
            or facts["root_readonly"] is not True
            or facts["workspace_writable_noexec_nodev_nosuid"] is not True
            or facts["robokit_readonly_noexec_nodev_nosuid"] is not True
            or facts["shared_uid_nproc_changed"] is not False
            or facts["network_interfaces"] != ["lo"]
        ):
            raise RuntimeError("bounded workspace kernel isolation check failed")

    def _read_worker(self, tool, arguments, deadline):
        output = super()._read_worker(tool, arguments, deadline)
        if tool == "write":
            result = json.loads(output)
            expected = hashlib.sha256(arguments["content"].encode("utf-8")).hexdigest()
            if result != {
                "path": arguments["path"],
                "bytes": len(arguments["content"].encode("utf-8")),
                "sha256": expected,
            }:
                raise RuntimeError("workspace write receipt identity mismatch")
            self._written[arguments["path"]] = expected
            self._files[arguments["path"]] = arguments["content"]
        return output
