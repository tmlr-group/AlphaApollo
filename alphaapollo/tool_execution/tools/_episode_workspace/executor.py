"""Podman episode workspace executor facade over mounts, policy, and Pi shell helpers."""

from __future__ import annotations

import threading
from pathlib import Path

from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools._episode_workspace.guides import EPISODE_SPECS
from alphaapollo.tool_execution.tools._episode_workspace.mounts import (
    build_shell_environment,
    build_shell_evidence,
    compute_cgroup_limits,
    configure_episode_mounts,
    container_is_idle,
    extra_episode_mounts,
    shell_container_arguments,
)
from alphaapollo.tool_execution.tools._episode_workspace.policy import (
    _IDLE_UNDUMPABLE,
    cited_calls_from_files,
    read_agent_file,
    relative_write_request,
    resync_agent_area,
    validate_kernel_facts,
    validate_pi_preflight,
    validate_pi_write_path,
)
from alphaapollo.tool_execution.tools._episode_workspace.shell_tools import (
    build_shell_request,
    finish_bash,
    run_pi_tool_call,
    watching_agent_area,
)
from alphaapollo.tool_execution.tools._harness_area import HarnessArea, is_image
from alphaapollo.tool_execution.tools._readonly_worker import normalized_path
from alphaapollo.tool_execution.tools.bounded_workspace import PodmanBoundedWorkspaceExecutor
from alphaapollo.tool_execution.tools.pi_file_tools import PiFileTools
from alphaapollo.tool_execution.tools.pi_shell_tools import CALL_OVERHEAD_S, PiShellTools
from alphaapollo.tool_execution.tools.readonly_podman import _IDLE, WorkspaceRefusal


class PodmanEpisodeWorkspaceExecutor(PodmanBoundedWorkspaceExecutor):
    """One episode's workspace: harness files, agent notes, public snapshots."""

    _kind = "rootless_podman_episode_workspace"
    _writable_mounts = frozenset({"/workspace/notes", "/workspace/scripts"})
    _public_prefixes = ("robokit/", "skills/", "memory/")
    _output_bytes = 8192 + 128
    _capture_bytes = 65536
    # A relay object that owns a Unix socket and the read-only ``robot`` module.
    # Both are mounted into the container (_extra_mounts); programs find the
    # module through PYTHONPATH in the fixed environment of every ``bash``
    # command (_shell_environment). The relay serves a program only while the
    # ``bash`` call that started it runs (_pi_call).
    _robot = None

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

        return cited_calls_from_files(self._files)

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
        return build_shell_evidence(self._shell.options, self._cgroup_limits, self._shell_observed)

    def take_shell_receipt(self, call_id: str) -> dict | None:
        """What a ``bash`` call did (exit code, time, output sizes), at most once."""

        with self._image_lock:
            return self._shell_receipts.pop(call_id, None)

    def note_robot_activity(self) -> None:
        """Tell the running ``bash`` call that its command drove the robot."""

        if self._shell is not None and self._temporary is not None:
            (self._temporary / "robot-activity").touch()

    # -- container layout --------------------------------------------------
    def _configure_mounts(self, data, reader, metadata):
        self._harness, self._mounts = configure_episode_mounts(
            self._temporary,
            data,
            reader,
            metadata,
            cited_calls=self._cited_calls if self._keep_key_frames else None,
            has_pi_tools=self._pi is not None,
            extra_mounts=self._extra_mounts(),
        )

    def _extra_mounts(self):
        return extra_episode_mounts(
            self._temporary, has_shell=self._shell is not None, robot=self._robot
        )

    def _extra_container_arguments(self):
        arguments = super()._extra_container_arguments()
        if self._shell is None:
            return arguments
        self._cgroup_limits = compute_cgroup_limits(self._engine_info)
        return shell_container_arguments(arguments, self._shell.options, self._cgroup_limits)

    def _shell_environment(self):
        return build_shell_environment(self._files, self._robot)

    def call_timeout_s(self, tool_id):
        """The time one call of ``tool_id`` may take when the tool sets its own limit."""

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
        validate_kernel_facts(facts)

    # -- agent files ----------------------------------------------------------
    def _recover(self):
        super()._recover()
        # The stopped call may have been in the middle of a write.
        self._resync()

    def _resync(self):
        removed, self._written = resync_agent_area(
            self._temporary,
            self._files,
            self._written,
            read_file_fn=self._read_agent_file,
        )
        return removed

    @staticmethod
    def _read_agent_file(base_fd, name, *, files, total):
        return read_agent_file(base_fd, name, files=files, total=total)

    # -- requests ------------------------------------------------------------
    def _preflight(self, request, context):
        if self._pi is None:
            return super()._preflight(request, context)
        error, trimmed = validate_pi_preflight(request, self._error)
        if error is not None:
            return error
        return super()._preflight(trimmed, context)

    def _path_error(self, request, path):
        if request.tool_id != "write":
            return None  # Existence is checked inside the worker and refused there.
        if self._pi is None:
            return super()._path_error(request, path)
        return validate_pi_write_path(request, path, self._error)

    @staticmethod
    def _relative_write(request):
        return relative_write_request(request)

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
        return run_pi_tool_call(self, tool, arguments, deadline)

    def _shell_request(self, deadline):
        return build_shell_request(
            self._shell.options,
            self._temporary,
            self._cgroup_limits,
            self._nonce,
            self._shell_environment(),
            deadline,
        )

    def _watching_agent_area(self, stop, verdict):
        return watching_agent_area(self._temporary, self._run, self._container, stop, verdict)

    def _container_is_idle(self):
        return container_is_idle(self._run, self._container)

    def _finish_bash(self, facts, text, watch=None):
        return finish_bash(self, facts, text, watch, recover_container=super()._recover)

    # -- robot module (opt-in) -------------------------------------------------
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
