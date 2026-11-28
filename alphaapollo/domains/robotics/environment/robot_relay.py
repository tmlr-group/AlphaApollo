"""Let a program in the episode container call the robot through the Environment.

The container has no network. This relay listens on a Unix socket that is
bind-mounted into the container (``/run/robot.sock``) next to a fixed, read-only
``robot`` module (``/opt/robot/robot.py``). A program sends ``{tool, arguments}``;
the relay admits it through a :class:`ScriptRequestBroker`, so every action is an
ordinary ``RobotEnvironment.step`` with the frozen grant set: same validation,
step and turn budgets, records and public result as a call the model makes
directly. The socket carries no credential and the gateway endpoint (port, bearer
token) is never mounted, written or sent.

Requests are only served while the ``bash`` call that started the program is
running (:meth:`RobotRelay.during_bash`) and on that call's own thread: the call is
itself an Environment step in progress, and the workspace it holds must stay
serialized. One action runs at a time.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import queue
import re
import shutil
import socket
import stat
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.environment._harness_journal import public_payload
from alphaapollo.domains.robotics.environment.script_requests import ScriptRequestBroker
from alphaapollo.tool_execution.environments.base import EnvironmentState

__all__ = [
    "CONTAINER_MODULE_DIR",
    "CONTAINER_SOCKET",
    "MODULE",
    "RobotRelay",
    "module_identity",
    "tool_documents",
]

MODULE = Path(__file__).parents[3] / "tool_execution/tools/_robot_module.py"
CONTAINER_SOCKET = "/run/robot.sock"
CONTAINER_MODULE_DIR = "/opt/robot"
PROTOCOL_VERSION = 1
DEFAULT_MAX_ACTIONS = 64
DEFAULT_BASH_TIMEOUT_S = 600.0
MAX_REQUEST_BYTES = 64 * 1024
_MAX_DISCARD_BYTES = 4 * 1024 * 1024
_READ_TIMEOUT_S = 5.0
_MAX_CALL_ROWS = 256
_MAX_LABEL_CHARS = 48
_DATA_URL = re.compile(r"data:(image/(?:png|jpeg));base64,(.+)\Z", re.DOTALL)
_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg"}
_ENDED = object()
# sun_path holds 108 bytes including the terminating NUL.
MAX_SOCKET_PATH_BYTES = 107


def _socket_parent() -> str:
    """A short parent for the relay's private directory, independent of ``TMPDIR``.

    A launcher may point ``TMPDIR`` at a long path on a data disk, which would
    make the socket path longer than a Unix socket allows. ``XDG_RUNTIME_DIR``
    (private to the user) when it is a writable directory of ours, else /tmp.
    """

    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime and os.path.isabs(runtime):
        try:
            info = os.stat(runtime)
        except OSError:
            info = None
        if (
            info is not None
            and stat.S_ISDIR(info.st_mode)
            and info.st_uid == os.getuid()
            and os.access(runtime, os.W_OK | os.X_OK)
        ):
            return runtime
    return "/tmp"


# After the episode ended or the call's actions ran out, how long the program may
# still print before it is stopped.
_STOP_GRACE_S = 1.0
# Refusals after which a program can do nothing more on the robot in this call.
_FINAL_REFUSALS = frozenset({"episode_ended", "action_limit", "stopped_after_failure"})
# Opt-in (stop_after_failure): after the first grasp without contact or move that ends
# stalled or unreachable, a program may still open and lift clear, then it is stopped.
_RECOVERY_TOOLS = frozenset({"release", "move"})
_RECOVERY_ACTIONS = 2
# A move that stalls this close to its target is a normal touch-down, not a failure. The
# pick_and_place skill uses the same value (DESCEND_TOLERANCE_M); a test keeps them equal.
STALL_TOLERANCE_M = 0.015
_FAILURE_STOP = "program stopped after a failed grasp or move; look at the images and measure again"
# A relayed step raised while the episode goes on: the action may have run.
_RELAY_FAILED = (
    "The robot call failed and this program can make no more robot calls; the robot may "
    "have moved. Check the scene with observe before you act again."
)


def _failed_action(tool: str, result: Mapping[str, Any]) -> bool:
    """A grasp that left an arm without contact, or a move that ended unreachable or
    stalled more than STALL_TOLERANCE_M from its target (or with no error reported)."""

    arms = result.get("arms")
    arms = (
        [arm for arm in arms.values() if isinstance(arm, Mapping)]
        if isinstance(arms, Mapping)
        else []
    )
    if tool == "grasp":
        return any(arm.get("contact") is False for arm in arms)
    if tool != "move":
        return False
    if result.get("stop_reason") == "unreachable":
        return True
    if result.get("stop_reason") != "stalled":
        return False
    errors = [arm.get("position_error_m") for arm in arms if "pose_reached" in arm]
    if not errors or any(not isinstance(error, (int, float)) for error in errors):
        return True
    return max(errors) > STALL_TOLERANCE_M


def _terminated_guidance() -> str:
    # The same text a direct tool call receives after the episode has ended.
    from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
        _TERMINATED_GUIDANCE,
    )

    return _TERMINATED_GUIDANCE


def tool_documents(specs: Iterable[Any]) -> list[dict[str, Any]]:
    """Name, description and parameter schema of each tool, from its spec."""

    documents = []
    for spec in specs:
        function = spec.to_openai_tool()["function"]
        documents.append(
            {
                "name": function["name"],
                "description": function.get("description", ""),
                "parameters": function.get("parameters", {}),
            }
        )
    return documents


def module_identity(
    *, max_actions_per_call: int, bash_timeout_s: float, stop_after_failure: bool = False
) -> dict[str, Any]:
    """What changes the method when programs may call the robot."""

    identity = {
        "protocol": PROTOCOL_VERSION,
        "module_sha256": hashlib.sha256(MODULE.read_bytes()).hexdigest(),
        "relay_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "max_actions_per_call": max_actions_per_call,
        "bash_timeout_s": bash_timeout_s,
    }
    if stop_after_failure:
        # Absent when off, so the identity of a relay without the rule keeps its keys.
        identity["stop_after_failure"] = True
    return identity


def _strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(_value):
    raise ValueError("nonfinite JSON number")


def _nothing() -> None:
    return None


def _refusal(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "code": code, "message": message}


class _Pending:
    __slots__ = ("arguments", "done", "reply", "tool")

    def __init__(self, tool: str, arguments: dict[str, Any]) -> None:
        self.tool = tool
        self.arguments = arguments
        self.reply: dict[str, Any] | None = None
        self.done = threading.Event()


class _Call:
    """One bash call during which a program may act."""

    def __init__(self, call_id: str) -> None:
        self.call_id = call_id
        self.requests: queue.Queue[Any] = queue.Queue()
        self.sequence = 0
        self.actions = 0
        self.refused: dict[str, int] = {}
        self.terminal: Any = None
        self.broken = False
        self.stopped = False
        # stop_after_failure: actions still admitted after the first failure, or None.
        self.recovery_left: int | None = None
        # Opt-in workflow control plane payloads (None when workflow is off).
        self.workflow_pause: dict[str, Any] | None = None
        self.workflow_push: dict[str, Any] | None = None


class RobotRelay:
    """Host end of the ``robot`` module of one episode."""

    def __init__(
        self,
        *,
        max_actions_per_call: int = DEFAULT_MAX_ACTIONS,
        bash_timeout_s: float = DEFAULT_BASH_TIMEOUT_S,
        stop_after_failure: bool = False,
    ) -> None:
        if type(stop_after_failure) is not bool:
            raise ValueError("stop_after_failure must be a boolean")
        self._stop_after_failure = stop_after_failure
        if type(max_actions_per_call) is not int or not 1 <= max_actions_per_call <= 128:
            raise ValueError("max_actions_per_call must be within 1..128")
        if (
            isinstance(bash_timeout_s, bool)
            or not isinstance(bash_timeout_s, (int, float))
            or not math.isfinite(bash_timeout_s)
            or bash_timeout_s <= 0
        ):
            raise ValueError("bash_timeout_s must be finite and positive")
        self._max_actions = max_actions_per_call
        self._bash_timeout_s = float(bash_timeout_s)
        self._environment: Any = None
        self._workspace: Any = None
        self._tools: frozenset[str] = frozenset()
        self._lock = threading.Lock()
        self._call: _Call | None = None
        self._closed = False
        self._rows: list[dict[str, Any]] = []
        self._outside_call = 0
        self._invalid = 0
        self._image_errors = 0
        # A private (0700) directory: other host users cannot reach the socket, and
        # the container sees only the two mounts below. Its parent is short and
        # fixed, never TMPDIR, so the socket path fits a Unix socket address.
        self._directory = Path(tempfile.mkdtemp(prefix="apollo-robot-", dir=_socket_parent()))
        try:
            module = self._directory / "module"
            module.mkdir(mode=0o755)
            (module / "robot.py").write_bytes(MODULE.read_bytes())
            (module / "robot.py").chmod(0o444)
            self._tools_file = module / "tools.json"
            self._tools_file.write_text("[]", encoding="utf-8")
            if stop_after_failure:
                # help(robot) states the rule (the module reads this file if present).
                from alphaapollo.tool_execution.tools.episode_workspace import ROBOT_STOP_GUIDE

                (module / "rules.txt").write_text(ROBOT_STOP_GUIDE, encoding="utf-8")
                (module / "rules.txt").chmod(0o444)
            self._socket_path = self._directory / "robot.sock"
            if len(os.fsencode(self._socket_path)) > MAX_SOCKET_PATH_BYTES:
                raise RuntimeError(
                    f"robot relay socket path {str(self._socket_path)!r} is longer than "
                    f"{MAX_SOCKET_PATH_BYTES} bytes; set XDG_RUNTIME_DIR to a short directory"
                )
            self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                self._server.bind(str(self._socket_path))
                self._socket_path.chmod(0o600)
                self._server.listen(8)
                self._server.settimeout(0.2)
            except BaseException:
                self._server.close()
                raise
        except BaseException:
            shutil.rmtree(self._directory, ignore_errors=True)
            raise
        self._thread = threading.Thread(target=self._serve, name="robot-relay", daemon=True)
        self._thread.start()

    # -- wiring ------------------------------------------------------------
    @property
    def socket_path(self) -> Path:
        return self._socket_path

    @property
    def bash_timeout_s(self) -> float:
        return self._bash_timeout_s

    @property
    def mounts(self) -> dict[str, Path]:
        """Container path -> host path, both mounted read-only."""

        return {
            CONTAINER_SOCKET: self._socket_path,
            CONTAINER_MODULE_DIR: self._directory / "module",
        }

    @property
    def container_environment(self) -> dict[str, str]:
        """Environment variables a program needs to ``import robot``."""

        return {"PYTHONPATH": CONTAINER_MODULE_DIR}

    def bind(self, environment: Any, *, tool_specs: Iterable[Any], workspace: Any = None) -> None:
        """Attach the Environment and the robot tools this episode grants to programs."""

        specs = [spec for spec in tool_specs if spec.model_visible]
        with self._lock:
            if self._closed or self._environment is not None:
                raise RuntimeError("robot relay is closed or already bound")
            if not specs:
                raise ValueError("robot relay requires at least one robot tool")
            previous = self._environment, self._workspace, self._tools
            temporary = self._tools_file.with_suffix(".tmp")
            try:
                tools = frozenset(spec.tool_id for spec in specs)
                # Preserve the parameter order declared by each tool's spec.
                document = json.dumps(tool_documents(specs))
                temporary.write_text(document, encoding="utf-8")
                temporary.chmod(0o444)
                temporary.replace(self._tools_file)
                self._environment = environment
                self._workspace = workspace
                self._tools = tools
            except BaseException as binding_error:
                self._environment, self._workspace, self._tools = previous
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    raise binding_error from cleanup_error
                raise

    def is_bound_to(self, environment: Any) -> bool:
        """Identify the binding owner, including after its relay has been closed."""

        with self._lock:
            return self._environment is not None and self._environment is environment

    @property
    def execution_evidence(self) -> dict[str, Any]:
        with self._lock:
            return {
                "kind": "robot_relay",
                "protocol": PROTOCOL_VERSION,
                "container_socket": CONTAINER_SOCKET,
                "allowed_tool_ids": sorted(self._tools),
                "max_actions_per_call": self._max_actions,
                "bash_timeout_s": self._bash_timeout_s,
                **({"stop_after_failure": True} if self._stop_after_failure else {}),
                "calls": json.loads(json.dumps(self._rows)),
                "refused_outside_call": self._outside_call,
                "invalid_requests": self._invalid,
                "image_errors": self._image_errors,
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._server.close()
        finally:
            self._thread.join(timeout=2.0)
            shutil.rmtree(self._directory, ignore_errors=True)

    # -- the bash call -----------------------------------------------------
    def _begin_bash_call(
        self, call_id: str, timeout_s: float | None
    ) -> tuple[Any, _Call, ScriptRequestBroker | None]:
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("during_bash requires the bash call identity")
        with self._lock:
            environment = self._environment
            if environment is None:
                raise RuntimeError("robot relay is not bound to an Environment")
            timeout = self._bash_timeout_s if timeout_s is None else float(timeout_s)
            call = _Call(call_id)
            if self._closed:
                raise RuntimeError("robot relay is closed")
            if self._call is not None:
                raise RuntimeError("robot relay serves one bash call at a time")
            self._call = call
        try:
            broker: ScriptRequestBroker | None = ScriptRequestBroker(
                environment,
                allowed_tool_ids=self._tools,
                deadline_monotonic=time.monotonic() + timeout,
                max_requests=self._max_actions,
                origin={"via": "bash", "call_id": call_id},
            )
        except ValueError:
            # No active episode or no time left: every request is answered as ended.
            broker = None
        return environment, call, broker

    def _serve_bash_call(
        self,
        call: _Call,
        broker: ScriptRequestBroker | None,
        stop: Callable[[], None] | None,
    ) -> None:
        stop_at: float | None = None
        while True:
            try:
                # After the stop, wait without a limit for ``run`` to return.
                pending = call.requests.get(
                    timeout=None
                    if stop_at is None or call.stopped
                    else max(0.0, stop_at - time.monotonic())
                )
            except queue.Empty:
                # The program had its moment to print; it is stopped now.
                call.stopped = True
                stop()
                continue
            if pending is _ENDED:
                break
            try:
                pending.reply = self._handle(call, broker, pending.tool, pending.arguments)
            except Exception as error:  # noqa: BLE001 - the program gets a refusal
                pending.reply = _refusal(
                    "relay_failed", f"robot relay failed: {type(error).__name__}"
                )
            finally:
                pending.done.set()
            if (
                stop is not None
                and stop_at is None
                and (
                    call.terminal is not None
                    or call.broken
                    or call.workflow_pause is not None
                    or pending.reply.get("code") in _FINAL_REFUSALS
                )
            ):
                stop_at = time.monotonic() + _STOP_GRACE_S

    def _finish_bash_call(
        self,
        environment: Any,
        call: _Call,
        broker: ScriptRequestBroker | None,
        started: float,
    ) -> None:
        with self._lock:
            self._call = None
            while True:
                try:
                    late = call.requests.get_nowait()
                except queue.Empty:
                    break
                if late is not _ENDED:
                    late.reply = self._no_call()
                    late.done.set()
            row: dict[str, Any] = {
                "call_id": call.call_id,
                "actions": call.actions,
                "refused": dict(call.refused),
                "ended_episode": call.terminal is not None,
                "program_stopped": call.stopped,
                "elapsed_s": time.monotonic() - started,
            }
            if call.workflow_pause is not None:
                row["workflow_pause"] = call.workflow_pause
            if call.workflow_push is not None:
                row["workflow_push"] = call.workflow_push
            if broker is not None:
                broker.close()
                row["requests"] = broker.execution_evidence
            if len(self._rows) < _MAX_CALL_ROWS:
                self._rows.append(row)
        note = getattr(environment, "record_program_actions", None)
        if callable(note):
            if call.workflow_pause is not None or call.workflow_push is not None:
                note(
                    call.call_id,
                    call.actions,
                    call.terminal,
                    call.workflow_pause,
                    call.workflow_push,
                )
            else:
                note(call.call_id, call.actions, call.terminal)

    def during_bash(
        self,
        call_id: str,
        run: Callable[[], Any],
        *,
        timeout_s: float | None = None,
        stop: Callable[[], None] | None = None,
    ) -> Any:
        """Run ``run`` (the blocking container command) and serve its program meanwhile.

        ``run`` executes on a helper thread; requests from the program are stepped
        on the calling thread, which is the thread of the enclosing ``bash`` step.
        Returns what ``run`` returns, or raises what it raises. ``stop`` (which
        must make ``run`` return soon) is called once the program can do nothing
        more on the robot in this call: an action ended the episode, or a request
        was refused because the episode ended or the call's actions are used up.
        """

        environment, call, broker = self._begin_bash_call(call_id, timeout_s)
        outcome: dict[str, Any] = {}

        def work() -> None:
            try:
                outcome["value"] = run()
            except BaseException as error:  # noqa: BLE001 - re-raised on the caller's thread
                outcome["error"] = error
            finally:
                call.requests.put(_ENDED)

        worker = threading.Thread(target=work, name="robot-relay-bash", daemon=True)
        started = time.monotonic()
        try:
            worker.start()
            self._serve_bash_call(call, broker, stop)
        finally:
            self._finish_bash_call(environment, call, broker, started)
        worker.join()
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    def _handle(self, call: _Call, broker: Any, tool: str, arguments: dict[str, Any]) -> dict:
        def refuse(code: str, message: str) -> dict[str, Any]:
            call.refused[code] = call.refused.get(code, 0) + 1
            return _refusal(code, message)

        if tool not in self._tools:
            return refuse(
                "tool_not_allowed",
                f"{tool!r} cannot be called from a program. "
                f"Available: {', '.join(sorted(self._tools))}.",
            )
        environment = self._environment
        if (
            broker is None
            or call.terminal is not None
            or environment.state is not EnvironmentState.ACTIVE
        ):
            return refuse("episode_ended", _terminated_guidance())
        if call.broken:
            return refuse("relay_failed", _RELAY_FAILED)
        if call.workflow_pause is not None:
            hint = call.workflow_pause.get("hint") or call.workflow_pause.get("next_action")
            return refuse(
                "workflow_paused",
                str(hint) if isinstance(hint, str) and hint else "Inspect the latest scene.",
            )
        if call.recovery_left is not None and (
            tool not in _RECOVERY_TOOLS or call.recovery_left == 0
        ):
            return refuse("stopped_after_failure", _FAILURE_STOP)
        # The command may now run up to the robot limit (bash_timeout_s) instead of
        # the shell's plain limit, until it has acted on the robot for none of the
        # last shell.timeout_s; noted before the step, which may itself be long, and
        # again after it.
        note = getattr(self._workspace, "note_robot_activity", None)
        if not callable(note):
            note = _nothing
        note()
        sequence = call.sequence + 1
        try:
            envelope = json.dumps(
                {
                    "id": f"{call.call_id[:96]}.r{sequence}",
                    "sequence": sequence,
                    "tool": tool,
                    "arguments": arguments,
                },
                allow_nan=False,
            )
        except (TypeError, ValueError):
            return refuse("invalid_request", "arguments must be finite JSON values")
        try:
            reply = broker.handle(envelope, session_token=broker.session_token)
        finally:
            note()
        error = reply.get("error")
        if error is None:
            call.sequence = sequence
            call.actions += 1
            transition = broker.last_transition
            if reply["done"]:
                call.terminal = transition
            result = public_payload(reply["observation"])
            pause = result.get("workflow_pause")
            if isinstance(pause, dict):
                call.workflow_pause = pause
            push = result.get("workflow_push")
            if isinstance(push, dict):
                call.workflow_push = push
            if call.recovery_left is not None:
                call.recovery_left -= 1
            elif self._stop_after_failure and _failed_action(tool, result):
                call.recovery_left = _RECOVERY_ACTIONS
            return {
                "ok": True,
                "result": result,
                "images": self._save_images(transition),
                "done": bool(reply["done"]),
            }
        if error == "environment_failure":
            # The step raised: the action may have run. Nothing more is admitted;
            # the enclosing step reports the Environment's state.
            call.actions += 1
            call.broken = True
            if environment.state is not EnvironmentState.ACTIVE:
                return refuse("episode_ended", _terminated_guidance())
            return refuse("relay_failed", _RELAY_FAILED)
        if error == "request_budget_exhausted":
            return refuse(
                "action_limit",
                f"This bash call has used its {self._max_actions} robot actions, so the program "
                "was stopped. Check the scene, then run a program again to continue.",
            )
        if error == "deadline_exhausted":
            return refuse(
                "deadline_exhausted",
                "Too little time is left in this bash call for another robot action.",
            )
        if error in {"environment_unavailable", "closed", "cancelled"}:
            return refuse("episode_ended", _terminated_guidance())
        return refuse("invalid_request", f"request refused: {error}")

    def _save_images(self, transition: Any) -> list[str]:
        """Write the images a direct call would have attached; return their paths."""

        blocks = getattr(self._environment, "last_image_blocks", None)
        workspace = self._workspace
        if not callable(blocks) or not callable(getattr(workspace, "put", None)):
            return []
        try:
            turn = transition.metadata["robotics_execution"]["turn"]
            directory = f"obs/call_{int(turn['request_sequence']):04d}"
            existing = {
                record["sha256"]: path
                for path, record in workspace.manifest().items()
                if path.startswith(directory + "/")
            }
        except Exception:  # noqa: BLE001 - images are an auxiliary record
            self._image_errors += 1
            return []
        paths: list[str] = []
        label = ""
        for block in blocks():
            if not isinstance(block, Mapping):
                continue
            if block.get("type") == "text":
                text = str(block.get("text", ""))
                label = text if len(text) <= _MAX_LABEL_CHARS else ""
                continue
            url = (
                block.get("image_url", {}).get("url") if block.get("type") == "image_url" else None
            )
            match = _DATA_URL.match(url) if isinstance(url, str) else None
            if match is None:
                continue
            try:
                data = base64.b64decode(match.group(2), validate=True)
                path = existing.get(hashlib.sha256(data).hexdigest())
                if path is None:
                    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:40]
                    name = f"view_{slug or 'image'}"
                    taken = {Path(p).stem for p in (*existing.values(), *paths)}
                    if name in taken:
                        name = f"{name}_{len(paths) + 1}"
                    path = f"{directory}/{name}.{_EXTENSIONS[match.group(1)]}"
                    workspace.put(path, data)
                paths.append(path)
            except Exception:  # noqa: BLE001 - keep the other images
                self._image_errors += 1
            label = ""
        return ["/workspace/" + path for path in paths]

    # -- socket ------------------------------------------------------------
    @staticmethod
    def _no_call() -> dict[str, Any]:
        return _refusal(
            "no_active_call",
            "The robot only answers a program while the bash call that started it is running.",
        )

    def _serve(self) -> None:
        while not self._closed:
            try:
                connection, _ = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with connection:
                try:
                    connection.settimeout(_READ_TIMEOUT_S)
                    reply = self._serve_one(connection)
                    connection.settimeout(_READ_TIMEOUT_S)
                    connection.sendall(json.dumps(reply, allow_nan=False).encode("utf-8") + b"\n")
                except Exception:  # noqa: BLE001 - an untrusted peer never stops the relay
                    continue

    def _serve_one(self, connection: socket.socket) -> dict[str, Any]:
        raw, received = b"", 0
        while not raw.endswith(b"\n") and received <= _MAX_DISCARD_BYTES:
            chunk = connection.recv(65536)
            if not chunk:
                break
            received += len(chunk)
            # Past the bound only the line end is kept, so the peer can finish sending.
            raw = raw + chunk if received <= MAX_REQUEST_BYTES else chunk[-1:]
        if received > MAX_REQUEST_BYTES:
            self._invalid += 1
            return _refusal("request_too_large", "A robot request is limited to 64 KiB.")
        try:
            request = json.loads(
                raw.decode("utf-8"),
                object_pairs_hook=_strict_object,
                parse_constant=_reject_constant,
            )
            if (
                not isinstance(request, dict)
                or set(request) != {"tool", "arguments"}
                or not isinstance(request["tool"], str)
                or not 1 <= len(request["tool"]) <= 64
                or not isinstance(request["arguments"], dict)
            ):
                raise ValueError("invalid request")
        except (ValueError, RecursionError):
            self._invalid += 1
            return _refusal(
                "invalid_request", 'Send one JSON line: {"tool": "<name>", "arguments": {...}}.'
            )
        pending = _Pending(request["tool"], request["arguments"])
        with self._lock:
            call = self._call
            if call is None or self._closed:
                self._outside_call += 1
                return self._no_call()
            call.requests.put(pending)
        # The reply comes from the thread of the enclosing bash step; an action
        # may take as long as the Environment's own tool timeout allows.
        connection.settimeout(None)
        pending.done.wait()
        return pending.reply or self._no_call()
