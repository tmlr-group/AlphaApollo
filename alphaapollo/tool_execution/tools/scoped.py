"""Approved numeric configuration patches and a fixed, immutable fixture test.

This native capability deliberately cannot edit executable code. Allowlisting a
test argv would not contain arbitrary model-written Python on the host.
"""

import difflib
import hashlib
import json
import os
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

from alphaapollo.tool_execution.sandbox._podman.runner import streaming_runner
from alphaapollo.tool_execution.tools.base import ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.readonly import (
    READ_ONLY_SPECS,
    ReadOnlyWorkspaceExecutor,
    _read_registered,
)
from alphaapollo.tool_execution.tools.registry import ToolCatalog

SCOPED_SPECS = (
    *(
        replace(
            spec,
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        )
        if spec.tool_id == "read"
        else spec
        for spec in READ_ONLY_SPECS
    ),
    ToolSpec(
        tool_id="edit",
        description="Propose an exact replacement in the registered settings JSON. "
        "Requires user approval. Only multiplier (integer 1–1000) may change.",
        source="AlphaApollo scoped configuration edit",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "oldText": {"type": "string"},
                "newText": {"type": "string"},
            },
            "required": ["path", "oldText", "newText"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        tool_id="run_tests",
        description="Run the immutable registered project test after user approval. "
        "Report the actual exit status.",
        source="AlphaApollo fixed fixture test",
        parameters={
            "type": "object",
            "properties": {"command": {"type": "string", "enum": ["project_tests"]}},
            "required": ["command"],
            "additionalProperties": False,
        },
    ),
)
SCOPED_TOOL_IDS = tuple(s.tool_id for s in SCOPED_SPECS)


def validate_scoped(options):
    for key in ("edit_file", "test_file"):
        name = options.get(key)
        if (
            not isinstance(name, str)
            or "/" in name
            or name.startswith(".")
            or name not in options["files"]
        ):
            raise ValueError(f"{key} must name one registered top-level file")
    if not options["edit_file"].endswith(".json") or options["edit_file"] == options["test_file"]:
        raise ValueError("edit_file must be a JSON data file distinct from the immutable test")


class ScopedWorkspaceExecutor(ReadOnlyWorkspaceExecutor):
    def __init__(self, root, files, edit_file, test_file, control=None):
        validate_scoped(dict(files=files, edit_file=edit_file, test_file=test_file))
        if str(Path(root).resolve(strict=True)) != root:
            raise ValueError("scoped workspace requires a canonical root without symlink ancestors")
        super().__init__(root, files, control)
        self.root, self.edit_file, self.test_file = root, edit_file, test_file
        self.catalog = ToolCatalog(SCOPED_SPECS)
        self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        self.root_identity = self._identity(os.fstat(self.fd))
        self.expected = dict(files)
        self.grants = {}

    @staticmethod
    def _identity(info):
        return [info.st_dev, info.st_ino]

    def _revisions(self):
        if self._identity(os.stat(self.root, follow_symlinks=False)) != self.root_identity:
            raise ValueError("Workspace identity changed; approval is stale.")
        revisions = {
            name: hashlib.sha256(_read_registered(self.fd, name)).hexdigest()
            for name in self.expected
        }
        if revisions != self.expected:
            raise ValueError(
                "Registered file revision changed; approval is stale. Register a fresh workspace."
            )
        return revisions

    def _proposal(self, request, context):
        revisions = self._revisions()
        proposal = {
            "context": asdict(context),
            "call_id": request.call_id,
            "tool": request.tool_id,
            "arguments": dict(request.arguments),
            "workspace": self.root_identity,
            "revisions": revisions,
            "cwd": "/workspace",
            "timeout_s": context.effective_timeout_s(10),
            "output_bytes": 1024,
        }
        if request.tool_id == "edit":
            path = self._path(request.arguments["path"])
            if path != self.edit_file:
                raise ValueError("Only the registered JSON settings file may be edited.")
            old, new = request.arguments["oldText"], request.arguments["newText"]
            before = _read_registered(self.fd, path).decode()
            if (
                not old
                or len(old.encode()) > 2048
                or len(new.encode()) > 2048
                or before.count(old) != 1
            ):
                raise ValueError(
                    "Edit requires one exact nonempty match and at most 2048-byte fragments."
                )
            after = before.replace(old, new, 1)
            parsed = json.loads(after)
            if (
                not isinstance(parsed, dict)
                or set(parsed) != {"multiplier"}
                or type(parsed["multiplier"]) is not int
                or not 1 <= parsed["multiplier"] <= 1000
                or len(after.encode()) > 4096
            ):
                raise ValueError(
                    "Only JSON {multiplier: integer 1–1000} is allowed; "
                    "executable code is forbidden."
                )
            proposal["diff"] = "".join(
                difflib.unified_diff(
                    before.splitlines(True), after.splitlines(True), fromfile=path, tofile=path
                )
            )
            proposal["after_sha256"] = hashlib.sha256(after.encode()).hexdigest()
        else:
            proposal["command"] = ["registered Python", "-I", "-B", self.test_file]
        return proposal

    def preflight(self, request, context):
        error = super().preflight(request, context)
        if error is not None or request.tool_id not in {"edit", "run_tests"}:
            return error
        if self.control is None or not callable(getattr(self.control, "propose", None)):
            return self._error(
                request, "approval_required", "Explicit task-bound approval is required."
            )
        try:
            proposal = self._proposal(request, context)
            previous = self.grants.get(request.call_id)
            if previous is not None:
                if previous[0] != proposal:
                    raise ValueError(
                        "Action arguments or revision changed; earlier approval is stale."
                    )
                return None
            self._session = context
            identity = self.control.propose(proposal)
            if identity is None:
                self._seen.add(request.call_id)
                return self._error(request, "permission_denied", "Action denied; nothing executed.")
            self.grants[request.call_id] = (proposal, identity)
            if self._proposal(request, context) != proposal:
                raise ValueError("Action changed while approval was pending; nothing executed.")
            return None
        except (ValueError, OSError) as exc:
            grant = self.grants.pop(request.call_id, None)
            if grant:
                self.control.receipt(grant[1], "stale", reason=str(exc))
            return self._error(request, "stale_or_invalid_action", str(exc))

    def execute(self, request, context):
        if request.tool_id not in {"edit", "run_tests"}:
            return super().execute(request, context)
        error = self.preflight(request, context)
        if error is not None:
            return ToolResponse(request.call_id, request.tool_id, stderr=error.message, exit_code=1)
        proposal, identity = self.grants.pop(request.call_id)
        self.control.check()
        self._seen.add(request.call_id)
        # Persist intent before the effect. Failure after this point is uncertain,
        # never an implicit permission to retry the write or command.
        self.control.receipt(identity, "started")
        started = time.monotonic()
        settled = False
        try:
            self._revisions()
            if request.tool_id == "edit":
                before = _read_registered(self.fd, self.edit_file).decode()
                after = before.replace(
                    request.arguments["oldText"], request.arguments["newText"], 1
                )
                temporary = ".apollo-" + identity
                fd = os.open(
                    temporary,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=self.fd,
                )
                try:
                    with os.fdopen(fd, "w") as out:
                        out.write(after)
                        out.flush()
                        os.fsync(out.fileno())
                    self.control.check()
                    self._revisions()
                    os.replace(temporary, self.edit_file, src_dir_fd=self.fd, dst_dir_fd=self.fd)
                    os.fsync(self.fd)
                finally:
                    try:
                        os.unlink(temporary, dir_fd=self.fd)
                    except FileNotFoundError:
                        pass
                self.expected[self.edit_file] = proposal["after_sha256"]
                self._files[self.edit_file] = after
                result = {
                    "stdout": "Applied approved patch to " + self.edit_file,
                    "stderr": "",
                    "exit_code": 0,
                    "after_sha256": self.expected[self.edit_file],
                }
            else:
                self.control.check()
                # Only immutable operator-registered test code executes; no shell
                # or model-controlled argv/import paths/environment are accepted.
                # Copy verified bytes, not paths reopened after approval. Model
                # edits affect data only; the script and its imports are operator-owned.
                captured = {name: _read_registered(self.fd, name) for name in self.expected}
                if {n: hashlib.sha256(b).hexdigest() for n, b in captured.items()} != self.expected:
                    raise ValueError("Test snapshot changed after approval.")
                with tempfile.TemporaryDirectory(prefix="apollo-test-workspace-") as home:
                    for name, data in captured.items():
                        target = Path(home) / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                    result_obj = streaming_runner(
                        [sys.executable, "-I", "-B", str(Path(home) / self.test_file)],
                        timeout_seconds=proposal["timeout_s"],
                        cancellation=self.control,
                        cwd=home,
                        max_capture_bytes=65536,
                        env={"PATH": "/usr/bin:/bin", "HOME": home, "LANG": "C.UTF-8"},
                    )
                result = {
                    "stdout": result_obj.stdout.encode()[:1024].decode(errors="ignore"),
                    "stderr": result_obj.stderr.encode()[:1024].decode(errors="ignore"),
                    "exit_code": result_obj.exit_code,
                    "process_returncode": result_obj.process_returncode,
                    "process_pid": result_obj.process_pid,
                    "cancelled": result_obj.cancelled,
                    "timed_out": result_obj.timed_out,
                    "output_limit_exceeded": result_obj.output_limit_exceeded,
                    "output_truncated": len(result_obj.stdout.encode()) > 1024
                    or len(result_obj.stderr.encode()) > 1024,
                    "working_directory": "disposable verified /workspace snapshot",
                    "snapshot_revisions": self.expected,
                }
                if result_obj.exit_code == -1:
                    self.control.cleanup_errors.append("Tool process outcome is unknown.")
                if not (
                    result_obj.cancelled or result_obj.timed_out or result_obj.output_limit_exceeded
                ):
                    # A successful native parent may leave descendants running.
                    # Never infer their termination from its return code or PID.
                    result["descendant_cleanup"] = "unknown"
                    self.control.cleanup_unknown.append(
                        "A completed native test does not establish descendant termination."
                    )
                for capture in (result_obj.stdout_capture_path, result_obj.stderr_capture_path):
                    if capture is not None:
                        capture.unlink(missing_ok=True)
            result["elapsed_s"] = time.monotonic() - started
            self.control.receipt(
                identity, "completed" if result["exit_code"] == 0 else "failed", **result
            )
            settled = True
            self.control.check()
            return ToolResponse(
                request.call_id,
                request.tool_id,
                stdout=result["stdout"],
                stderr=result["stderr"],
                exit_code=result["exit_code"],
            )
        except Exception:
            if not settled:
                self.control.receipt(
                    identity,
                    "uncertain",
                    reason="Operation did not produce a settled receipt; "
                    "inspect files before any retry.",
                )
            raise

    def close(self):
        if not self._closed:
            os.close(self.fd)
        super().close()
