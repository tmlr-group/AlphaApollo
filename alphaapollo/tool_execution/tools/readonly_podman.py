"""Episode-owned rootless Podman for a fixed, read-only file capability.

Only the verified public snapshot and an immutable reader enter the container.
The model remains on the host. No model argument becomes code, an executable,
a mount, a container option, or a host path. Process rlimits bound this fixed
reader; they are not a claim of cgroup isolation for future arbitrary shell.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from alphacore.execution.sandbox._podman.runner import streaming_runner

from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools._readonly_worker import normalized_path
from alphaapollo.tool_execution.tools.base import ToolError, ToolResponse, ToolSpec
from alphaapollo.tool_execution.tools.readonly import READ_ONLY_SPECS, ReadOnlyWorkspaceExecutor

WORKSPACE_TOOL_IDS = ("read", "ls", "grep", "find")
WORKSPACE_SPECS = (
    *(spec for spec in READ_ONLY_SPECS if spec.tool_id in {"read", "ls", "grep"}),
    ToolSpec(
        tool_id="find",
        description="Find registered workspace paths with a glob of at most 128 characters.",
        source="AlphaApollo fixed read-only workspace reader",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "pattern": {"type": "string"},
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    ),
)
_IMAGE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_CID = re.compile(r"[0-9a-f]{64}\Z")


def _inspection(raw):
    data = json.loads(raw)
    if not isinstance(data, list) or len(data) != 1:
        raise RuntimeError("workspace inspect returned an ambiguous identity")
    item = data[0]
    return {
        "id": item["Id"],
        "image": item["Image"],
        "labels": item["Config"]["Labels"] or {},
        "user": item["Config"]["User"],
        "network": item["HostConfig"]["NetworkMode"],
        "readonly": item["HostConfig"]["ReadonlyRootfs"],
        "privileged": item["HostConfig"]["Privileged"],
        "mounts": item["Mounts"],
    }


_IDLE = "import signal,sys;signal.signal(signal.SIGTERM,lambda *_:sys.exit(0));signal.pause()"
# PID 1 of a container that runs commands (the episode workspace's opt-in shell):
# idle until stopped, and it reaps every orphan re-parented to it, so an orphan never
# stays behind as a zombie that counts toward the process limit.
REAPING_IDLE = (
    "import os,signal,sys\n"
    "signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))\n"
    "signal.pthread_sigmask(signal.SIG_BLOCK,[signal.SIGCHLD])\n"
    "while True:\n"
    " try:\n"
    "  while os.waitpid(-1,os.WNOHANG)[0]:pass\n"
    " except ChildProcessError:pass\n"
    " signal.sigtimedwait([signal.SIGCHLD],60)\n"
)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _stable_context(context):
    # Time and remaining native steps legitimately change between calls.
    return (
        context.session_id,
        context.branch_id,
        context.actor,
        context.mode,
        context.workspace_snapshot_ref,
    )


class WorkspaceRefusal(Exception):
    """An agent-correctable refusal: report it without failing the workspace."""


class WorkspaceSetupError(RuntimeError):
    """The container could not be set up before the model acted: infrastructure."""


# Setting up the container (engine queries, create, start, the first worker call)
# may take this long, longer than one ordinary call: a loaded host (a simulator
# booting, a busy engine database) can take tens of seconds for each engine call.
SETUP_TIMEOUT_S = 120.0


class PodmanReadOnlyWorkspaceExecutor(ReadOnlyWorkspaceExecutor):
    """One immutable workspace and container for exactly one RobotEnvironment.

    An explicit Environment claim is required before dispatch. The local engine
    must be rootless; remote Podman connections and floating image tags are not
    accepted. No workspace or generic shell tools are enabled by default.
    """

    _kind = "rootless_podman_readonly"
    _writable_mounts = frozenset()
    # Whether a call that runs out of time fails alone (see _recover) or, as
    # for this fixed reader, ends the workspace.
    _survives_timeout = False
    setup_timeout_s = SETUP_TIMEOUT_S
    _output_bytes = 1024
    _capture_bytes = 8192

    def __init__(
        self,
        root,
        files,
        *,
        image,
        python_executable="/usr/bin/python3",
        timeout_s=10,
        max_calls=64,
        control=None,
    ):
        if not isinstance(image, str) or not _IMAGE.fullmatch(image):
            raise ValueError(
                "workspace image must be a locally installed immutable sha256 image ID"
            )
        if python_executable not in {"/usr/bin/python3", "/usr/local/bin/python"}:
            raise ValueError("workspace requires an approved Python interpreter path")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or not 0 < timeout_s <= 30
        ):
            raise ValueError("workspace timeout_s must be finite and within (0, 30]")
        if type(max_calls) is not int or not 1 <= max_calls <= 256:
            raise ValueError("workspace max_calls must be within 1..256")
        super().__init__(root, files, control=control)
        for name in self._files:
            if normalized_path(name) != name or name == ".":
                raise ValueError("registered workspace paths must be normalized")
        self.catalog = ToolCatalog(WORKSPACE_SPECS)
        self.image = image
        self._python = python_executable
        self._timeout = timeout_s
        self._max_calls = max_calls
        self._lock = threading.RLock()
        self._owner = self._context = None
        self._container = None
        self._name = "apollo-readonly-" + uuid4().hex
        self._nonce = uuid4().hex
        self._attempted_create = self._failed = False
        self._engine = self._env = None
        self._temporary = None
        self._facts = {}
        self._calls = []
        self._cleanup_unconfirmed = False
        self._snapshot_digest = _digest(dict(files))

    def claim_environment(self, owner_id):
        """Bind resource ownership before an Environment can initialize or call it."""
        with self._lock:
            if self._closed or (self._owner is not None and self._owner != owner_id):
                raise ValueError("workspace already belongs to another or closed Environment")
            if not isinstance(owner_id, str) or not owner_id:
                raise ValueError("workspace requires an Environment owner identity")
            self._owner = owner_id

    @contextmanager
    def claim_environment_for_setup(self, owner_id, *, has_owned_resources=None):
        """Release unused claims or close resources owned by a failed setup.

        An optional ownership query accounts for resources attached before the
        container starts. An uncertain query retains the claim for cleanup.
        """

        if has_owned_resources is not None and not callable(has_owned_resources):
            raise TypeError("has_owned_resources must be callable")

        already_owned = True
        try:
            with self._lock:
                already_owned = self._owner is not None
                self.claim_environment(owner_id)
            yield
        except BaseException as setup_error:
            with self._lock:
                if not already_owned and self._owner == owner_id:
                    try:
                        unused = self._context is None and not self._closed and not self._failed
                        owns_resources = False
                        if unused and has_owned_resources is not None:
                            owns_resources = has_owned_resources()
                            if type(owns_resources) is not bool:
                                raise TypeError("has_owned_resources must return a boolean")
                        if unused and not owns_resources:
                            self._owner = None
                        else:
                            self.close()
                    except BaseException as cleanup_error:
                        self._cleanup_unconfirmed = True
                        if isinstance(cleanup_error, Exception):
                            raise setup_error from cleanup_error
                        raise
            raise

    @property
    def execution_evidence(self):
        with self._lock:
            return deepcopy(
                {
                    "kind": self._kind,
                    "image_id": self.image,
                    "snapshot_sha256": self._snapshot_digest,
                    "container_id": self._container,
                    "container_name": self._name,
                    "container_removed": self._closed,
                    "fixed_reader_only": True,
                    "network": "none",
                    "kernel_facts": self._facts,
                    "resource_scope": "fixed worker rlimits; no arbitrary shell/cgroup quota claim",
                    "calls": self._calls,
                    "cleanup_unconfirmed": self._cleanup_unconfirmed,
                }
            )

    def preflight(self, request, context):
        if not self._lock.acquire(blocking=False):
            return self._error(request, "workspace_busy", "Workspace calls must run one at a time.")
        try:
            return self._preflight(request, context)
        finally:
            self._lock.release()

    def _preflight(self, request, context):
        if self._owner is None:
            return self._error(request, "environment_unbound", "Workspace requires an Environment.")
        if self._closed or self._failed:
            return self._error(request, "closed", "Read-only workspace is unavailable or closed.")
        if self.control is not None and self.control.cancelled:
            return self._error(request, "stopped", "Stop requested; tool was not dispatched.")
        if self._context is not None and self._context != _stable_context(context):
            return self._error(request, "session_mismatch", "Workspace belongs to another session.")
        if len(request.call_id) > 128:
            return self._error(
                request, "invalid_call_id", "Call identity exceeds the approved bound."
            )
        if request.call_id in self._seen:
            return self._error(
                request, "duplicate_call", "This call identity was already attempted."
            )
        if len(self._seen) >= self._max_calls:
            return self._error(request, "tool_call_limit", "Workspace call budget is exhausted.")
        for key, maximum in (("offset", 65536), ("limit", 100)):
            if key in request.arguments:
                value = request.arguments[key]
                if type(value) is not int or not 1 <= value <= maximum:
                    return self._error(request, "invalid_arguments", "Use a bounded integer.")
        spec = self.catalog.resolve(request)
        if isinstance(spec, ToolError):
            return spec
        error = self.policy.authorize(request, context, spec)
        if error is not None:
            return error
        try:
            path = normalized_path(request.arguments.get("path", "."))
        except ValueError:
            return self._error(request, "path_forbidden", "Use a registered workspace path.")
        path_error = self._path_error(request, path)
        if path_error is not None:
            return path_error
        if (
            request.tool_id in {"grep", "find"}
            and not 1 <= len(request.arguments["pattern"]) <= 128
        ):
            return self._error(
                request, "invalid_pattern", "Use a search phrase of 1..128 characters."
            )
        return None

    def _path_error(self, request, path):
        if (
            path != "."
            and path not in self._files
            and not any(name.startswith(path + "/") for name in self._files)
        ):
            return self._error(request, "path_unavailable", "Path is not registered.")
        if request.tool_id == "read" and path not in self._files:
            return self._error(request, "path_unavailable", "Read requires a registered file.")
        return None

    def _run(self, arguments, deadline, *, capture=8192, cleanup=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("workspace operation deadline exhausted")
        result = streaming_runner(
            [*self._engine, *arguments],
            timeout_seconds=remaining,
            cancellation=None if cleanup else self.control,
            env=self._env,
            max_capture_bytes=capture,
        )
        try:
            if result.timed_out and self._survives_timeout:
                raise TimeoutError("workspace engine operation timed out")
            if result.timed_out or result.cancelled or result.output_limit_exceeded:
                raise RuntimeError(
                    "workspace engine operation was interrupted or exceeded its bound"
                )
            return result.exit_code, result.stdout.strip()
        finally:
            for path in (result.stdout_capture_path, result.stderr_capture_path):
                if path is not None:
                    path.unlink(missing_ok=True)

    def _checked(self, arguments, deadline, *, capture=8192):
        code, output = self._run(arguments, deadline, capture=capture)
        if code:
            raise RuntimeError("rootless workspace engine operation failed")
        return output

    def _configure_mounts(self, data, reader, metadata):
        self._mounts = {
            "/workspace": data,
            "/opt/workspace-reader.py": reader,
            "/opt/workspace-manifest.json": metadata,
        }

    def _extra_container_arguments(self):
        return []

    def _worker_payload(self, tool, arguments):
        return json.dumps({"tool": tool, "arguments": dict(arguments)})

    def _call_timeout_s(self, request):
        """The time one call may take; each call has its own deadline."""
        return self._timeout

    def _init_program(self):
        """The program PID 1 of the container runs (``python -c``)."""
        return _IDLE

    def _recover(self):
        """Stop whatever a timed-out call left running; the workspace stays usable.

        Killing the container's init ends every process in it. The container,
        its mounts and the files in them are kept and it is started again.
        """
        deadline = time.monotonic() + 30
        self._run(["stop", "--time", "0", self._container], deadline, cleanup=True)
        self._checked(["start", self._container], deadline)

    def _prepare(self, deadline):
        if sys.platform != "linux" or os.geteuid() == 0:
            raise RuntimeError("workspace requires a local Linux rootless Podman engine")
        executable = shutil.which("podman")
        if executable is None:
            raise RuntimeError("rootless Podman is unavailable")
        self._engine = [executable, "--remote=false"]
        self._env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": os.path.expanduser("~")}
        runtime = os.environ.get("XDG_RUNTIME_DIR")
        if runtime:
            self._env["XDG_RUNTIME_DIR"] = runtime
        info = self._engine_info = json.loads(
            self._checked(["info", "--format=json"], deadline, capture=131072)
        )
        if info.get("host", {}).get("security", {}).get("rootless") is not True:
            raise RuntimeError("workspace refuses a non-rootless Podman engine")
        image = self._checked(["image", "inspect", "--format", "{{.Id}}", self.image], deadline)
        if image.removeprefix("sha256:") != self.image.removeprefix("sha256:"):
            raise RuntimeError("workspace image identity changed")
        self._temporary = Path(tempfile.mkdtemp(prefix="apollo-readonly-"))
        data = self._temporary / "snapshot"
        data.mkdir()
        manifest = {}
        for name, text in self._files.items():
            path = data / name
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = text.encode("utf-8")
            path.write_bytes(raw)
            path.chmod(0o444)
            manifest[name] = hashlib.sha256(raw).hexdigest()
        for directory in [data, *(p for p in data.rglob("*") if p.is_dir())]:
            directory.chmod(0o555)
        reader = self._temporary / "reader.py"
        reader.write_bytes(Path(__file__).with_name("_readonly_worker.py").read_bytes())
        metadata = self._temporary / "manifest.json"
        metadata.write_text(json.dumps(manifest, sort_keys=True))
        reader.chmod(0o444)
        metadata.chmod(0o444)
        self._configure_mounts(data, reader, metadata)
        command = [
            "create",
            "--name",
            self._name,
            "--pull=never",
            "--network=none",
            "--read-only",
            "--read-only-tmpfs=false",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65532:65532",
            "--ipc=private",
            "--pid=private",
            "--uts=private",
            "--systemd=false",
            "--image-volume=ignore",
            "--http-proxy=false",
            "--shm-size=1m",
            "--env=NVIDIA_VISIBLE_DEVICES=void",
            "--env=CUDA_VISIBLE_DEVICES=",
            "--log-driver=none",
            "--label",
            "io.alphaapollo.readonly=" + self._nonce,
            # Keep OCI startup descriptors available; the fixed worker
            # lowers its own limit to 64 after loading the interpreter.
            "--ulimit=nofile=4096:4096",
            "--ulimit=core=0:0",
            "--workdir=/workspace",
            "--entrypoint=" + self._python,
        ]
        command += self._extra_container_arguments()
        for target, source in self._mounts.items():
            mode = "rw" if target in self._writable_mounts else "ro"
            command += [
                "--volume",
                str(source) + ":" + target + ":" + mode + ",noexec,nosuid,nodev",
            ]
        command += [self.image, "-I", "-S", "-B", "-u", "-c", self._init_program()]
        self._attempted_create = True
        identifier = self._checked(command, deadline)
        if not _CID.fullmatch(identifier):
            raise RuntimeError("workspace engine did not return a complete container identity")
        self._container = identifier
        inspected = _inspection(
            self._checked(["inspect", "--type=container", identifier], deadline, capture=131072)
        )
        if (
            inspected["id"] != identifier
            or inspected["image"].removeprefix("sha256:") != self.image.removeprefix("sha256:")
            or inspected["labels"].get("io.alphaapollo.readonly") != self._nonce
            or inspected["user"] != "65532:65532"
            or inspected["network"] != "none"
            or inspected["readonly"] is not True
            or inspected["privileged"] is not False
        ):
            raise RuntimeError("workspace container isolation configuration changed")
        mounts = inspected["mounts"]
        if len(mounts) != len(self._mounts) or any(
            mount["Destination"] not in self._mounts
            or mount["RW"] is not (mount["Destination"] in self._writable_mounts)
            or Path(mount["Source"]) != self._mounts[mount["Destination"]]
            for mount in mounts
        ):
            raise RuntimeError("workspace container has an unexpected mount")
        self._checked(["start", identifier], deadline)

    def _read_worker(self, tool, arguments, deadline):
        payload = self._worker_payload(tool, arguments)
        raw = self._checked(
            [
                "exec",
                self._container,
                self._python,
                "-I",
                "-S",
                "-B",
                "-u",
                "/opt/workspace-reader.py",
                payload,
            ],
            deadline,
            capture=self._capture_bytes,
        )
        result = json.loads(raw)
        if (
            not isinstance(result.get("stdout"), str)
            or len(result["stdout"].encode()) > self._output_bytes
        ):
            raise RuntimeError("workspace returned an invalid response")
        self._validate_kernel_facts(result["kernel_facts"])
        self._facts = result["kernel_facts"]
        self._last_worker_result = result
        return result["stdout"]

    def _validate_kernel_facts(self, facts):
        if (
            facts["uid"] != 65532
            or facts["gid"] != 65532
            or facts["capabilities"] != 0
            or facts["no_new_privileges"] is not True
            or facts["root_readonly"] is not True
            or facts["workspace_readonly_noexec_nodev_nosuid"] is not True
            or facts["network_interfaces"] != ["lo"]
        ):
            raise RuntimeError("workspace kernel isolation check failed")

    def prepare(self, context):
        """Environment initialization validates the real boundary before model use."""
        with self._lock:
            if self._owner is None or self._closed or self._failed:
                raise RuntimeError("workspace requires an active Environment owner")
            if self._context is not None and self._context != _stable_context(context):
                raise ValueError("workspace belongs to another session")
            self._context = _stable_context(context)
            if self._container is not None:
                return
            timeout = context.effective_timeout_s(max(self._timeout, self.setup_timeout_s))
            started = time.monotonic()
            try:
                if self.control is not None and self.control.cancelled:
                    raise RuntimeError("workspace initialization was cancelled")
                self._prepare(started + timeout)
                self._read_worker("ls", {}, started + timeout)
            except BaseException as exc:
                self._failed = True
                try:
                    self._close()
                except Exception:
                    self._cleanup_unconfirmed = True
                cancelled = self.control is not None and self.control.cancelled
                if isinstance(exc, Exception) and not cancelled:
                    # Nothing the model did: say so, with what failed and when.
                    raise WorkspaceSetupError(
                        "workspace setup failed (infrastructure) after "
                        f"{time.monotonic() - started:.1f} of {timeout:g} s: "
                        f"{type(exc).__name__}: {str(exc)[:300]}"
                    ) from exc
                raise

    def execute(self, request, context):
        timeout = context.effective_timeout_s(self._call_timeout_s(request))
        started = time.monotonic()
        deadline = started + timeout
        if not self._lock.acquire(blocking=False):
            return ToolResponse(
                request.call_id,
                request.tool_id,
                stderr="Workspace calls must run one at a time.",
                exit_code=1,
            )
        try:
            error = self._preflight(request, context)
            if error is not None:
                return ToolResponse(
                    request.call_id, request.tool_id, stderr=error.message, exit_code=1
                )
            self._context = _stable_context(context)
            self._seen.add(request.call_id)
            row = {
                "call_id": request.call_id,
                "tool_id": request.tool_id,
                "effective_timeout_s": timeout,
                "completed": False,
            }
            self._calls.append(row)
            try:
                if self._container is None:
                    self._prepare(deadline)
                try:
                    output = self._read_worker(request.tool_id, request.arguments, deadline)
                except (TimeoutError, subprocess.TimeoutExpired):
                    if not self._survives_timeout:
                        raise
                    # A slow call fails alone: it is stopped and reported to the
                    # agent as a failed call, and the episode goes on.
                    self._recover()
                    row["timed_out"] = True
                    return ToolResponse(
                        request.call_id,
                        request.tool_id,
                        stderr=f"Workspace call timed out after {timeout:g} seconds and was "
                        "stopped; the workspace is still available.",
                        exit_code=1,
                    )
                row["completed"] = True
                return ToolResponse(request.call_id, request.tool_id, stdout=output)
            except WorkspaceRefusal as refusal:
                row["completed"] = True
                row["refused"] = True
                return ToolResponse(
                    request.call_id, request.tool_id, stderr=str(refusal), exit_code=1
                )
            except BaseException as exc:
                self._failed = True
                row["failure_type"] = type(exc).__name__
                try:
                    self._close()
                except Exception:
                    row["cleanup_unconfirmed"] = True
                    self._cleanup_unconfirmed = True
                if not isinstance(exc, Exception):
                    raise
                return ToolResponse(
                    request.call_id,
                    request.tool_id,
                    stderr="Read-only workspace failed; this call must not be replayed.",
                    exit_code=1,
                )
            finally:
                row["elapsed_s"] = time.monotonic() - started
        finally:
            self._lock.release()

    def _close(self):
        if self._closed:
            return
        if self._attempted_create:
            deadline = time.monotonic() + 5
            target = self._container or self._name
            code, _ = self._run(["container", "exists", target], deadline, cleanup=True)
            if code == 0:
                code, raw = self._run(
                    ["inspect", "--type=container", target], deadline, cleanup=True, capture=131072
                )
                if code or _inspection(raw)["labels"].get("io.alphaapollo.readonly") != self._nonce:
                    raise RuntimeError("workspace cleanup ownership is unconfirmed")
                identity = _inspection(raw)["id"]
                if not _CID.fullmatch(identity):
                    raise RuntimeError("workspace cleanup identity is invalid")
                code, _ = self._run(
                    ["rm", "--force", "--time", "1", identity], deadline, cleanup=True
                )
                if code:
                    raise RuntimeError("workspace container cleanup failed")
                code, _ = self._run(["container", "exists", identity], deadline, cleanup=True)
            if code != 1:
                raise RuntimeError("workspace container removal is unconfirmed")
        if self._temporary is not None:
            for directory in self._temporary.rglob("*"):
                if directory.is_dir() and not directory.is_symlink():
                    directory.chmod(0o700)
            shutil.rmtree(self._temporary)
        self._files.clear()
        self._closed = True
        self._cleanup_unconfirmed = False

    def close(self):
        with self._lock:
            try:
                self._close()
            except BaseException:
                self._cleanup_unconfirmed = True
                raise
