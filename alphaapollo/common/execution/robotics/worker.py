# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Exclusive canonical robot RPC v2 worker; model services remain externally owned.

The wire uses the existing POST /call transport and canonical robot records.
One client lease owns one backend lifetime; reset changes only its episode.
Use an SSH tunnel for a remote host. The default listener is loopback and this
small service deliberately does not implement network authentication.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import signal
import threading
from collections.abc import Mapping
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends.remote import _validate_reset_identity
from alphaapollo.common.execution.robotics.history import History
from alphaapollo.common.execution.robotics.protocol import RobotBackend, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotTask,
    _thaw_json,
)
from alphaapollo.common.execution.workspace import ArtifactStore

logger = logging.getLogger(__name__)


class Worker:
    """Serialize canonical requests and refuse stale or repeated execution."""

    def __init__(
        self,
        backend: RobotBackend,
        *,
        artifact_store: ArtifactStore,
        geometry: bool = False,
        benchmark: str | None = None,
    ) -> None:
        if type(geometry) is not bool:
            raise TypeError("geometry must be a bool")
        if geometry and not callable(getattr(backend, "back_project", None)):
            raise ValueError("geometry requires a backend back_project implementation")
        if benchmark is not None and benchmark != getattr(backend, "benchmark", None):
            raise ValueError("benchmark must match the selected benchmark adapter")
        self._benchmark = benchmark
        self._backend = backend
        self._store = artifact_store
        self._geometry = geometry
        self._lock = threading.RLock()
        self._session: str | None = None
        self._episode: str | None = None
        self._request = 0
        self._steps = 0
        self._unknown = False
        self._closed = False
        self._history: History | None = None
        self._sent: set[str] = set()

    def probe(self) -> dict[str, Any]:
        # An advertised implementation is not evidence of its installed source.
        identity = {
            ("alphaapollo.common.execution.robotics.backends.libero", "LiberoBackend"): (
                "harness",
                "libero",
                "native_simulator_step",
            ),
            ("alphaapollo.common.execution.robotics.backends.liberopro", "LiberoProBackend"): (
                "harness",
                "liberopro",
                "native_simulator_step",
            ),
            (
                "alphaapollo.common.execution.robotics.backends.robocasa.backend",
                "RoboCasaBackend",
            ): (
                "harness",
                "robocasa",
                "native_simulator_step",
            ),
            ("alphaapollo.common.execution.robotics.backends.robomme", "RoboMMEBackend"): (
                "harness",
                "robomme",
                "external_action",
            ),
            ("alphaapollo.common.execution.robotics.backends.calvin", "CalvinBackend"): (
                "harness",
                "calvin",
                "native_simulator_step",
            ),
        }.get(
            (type(self._backend).__module__, type(self._backend).__name__), ("custom", None, None)
        )
        capabilities = {
            "version": 2,
            "geometry": self._geometry,
            "artifacts": True,
            "exclusive": True,
            "settling": "controller",
            "history": "delta",
            "backend": identity[0],
            "benchmark": self._benchmark or identity[1],
            "step_unit": identity[2],
            "source_revision": None,
        }
        if identity[1] in {"libero", "liberopro"}:
            capabilities.update(
                seed_scope=self._backend.seed_scope,
                gripper_rule=self._backend.gripper_rule,
            )
        return capabilities

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        # timeout_s belongs to the transport; in-process test calls are synchronous.
        with self._lock:
            if method == "robot.capabilities":
                if args or kwargs:
                    raise RobotProtocolError("capabilities accepts no arguments")
                if self._closed:
                    raise RobotProtocolError("worker is closed")
                return self.probe()
            values = dict(kwargs or {})
            binding = values.pop("binding", None)
            if not isinstance(binding, Mapping) or set(binding) != {
                "version",
                "session",
                "request",
                "episode",
                "step",
            }:
                raise RobotProtocolError("worker requires an explicit v2 request binding")
            session, request = binding["session"], binding["request"]
            if self._session is not None and session != self._session:
                raise RobotProtocolError("worker is leased by another client")
            if (
                type(binding["version"]) is not int
                or binding["version"] != 2
                or not isinstance(session, str)
                or not session
                or type(request) is not int
                or request <= self._request
                or type(binding["step"]) is not int
                or binding["step"] < 0
            ):
                raise RobotProtocolError("invalid or repeated request binding")
            if method == "robot.close":
                if args or values:
                    raise RobotProtocolError("close accepts only a binding")
                if self._session is None:
                    raise RobotProtocolError("cannot close an unleased worker")
                self._request = request
                self.close()
                return self._response(binding, {"closed": True})
            if self._closed:
                raise RobotProtocolError("worker is closed")
            if method == "robot.reset":
                if len(args) != 2 or values:
                    raise RobotProtocolError("reset requires task and reset context")
                task, context = RobotTask(**args[0]), EpisodeResetContext(**args[1])
                declared = self.probe()["benchmark"]
                if declared is not None and task.benchmark != declared:
                    raise RobotProtocolError("task benchmark differs from the worker binding")
                if binding["episode"] != context.episode_id or binding["step"] != 0:
                    raise RobotProtocolError("reset identity does not match request binding")
                self._session, self._episode, self._request = session, context.episode_id, request
                self._unknown = True
                self._history, self._sent = None, set()
                try:
                    result = self._backend.reset(task, context)
                    _validate_reset_identity(task, context, result)
                    status = self._backend.status()
                    if (
                        status.done
                        or status.episode_steps_used != 0
                        or status.reset_settle_steps != 0
                    ):
                        raise RobotProtocolError("worker requires a nonterminal zero-step reset")
                    self._steps = 0
                    response = self._response(binding, self._value(result), result.observation)
                    self._unknown = False
                    return response
                except BaseException:
                    self._unknown = True
                    raise
            if self._session is None or self._episode is None or self._unknown:
                raise RobotProtocolError("worker state is unknown or not reset")
            if (
                binding["episode"] != self._episode
                or binding["step"] != self._steps
                or request != self._request + 1
            ):
                raise RobotProtocolError("stale episode, step or out-of-order request")
            self._request = request
            if method == "robot.execute":
                if len(args) != 1 or values:
                    raise RobotProtocolError("execute requires one action")
                action = RobotAction(**args[0])
                try:
                    transition = self._backend.execute(action)
                    if transition.steps_used != self._steps + 1:
                        raise RobotProtocolError("execute must confirm exactly one native step")
                    self._steps = transition.steps_used
                    return self._response(binding, self._value(transition), transition.observation)
                except BaseException:
                    self._unknown = True
                    raise
            if method == "robot.back_project":
                if not self._geometry:
                    raise RobotProtocolError("worker has no geometry capability")
                if args or set(values) != {"camera", "pixel_x", "pixel_y", "timestamp"}:
                    raise RobotProtocolError(
                        "geometry requires camera, pixel and current timestamp"
                    )
                timestamp = values.pop("timestamp")
                observation = self._backend.observe()
                if timestamp != observation.timestamp:
                    raise RobotProtocolError("geometry request references a stale frame")
                point = self._backend.back_project(**values)
                if (
                    point.steps_used != self._steps
                    or point.observation_timestamp != timestamp
                    or self._backend.steps_used != self._steps
                    or self._backend.observe() != observation
                ):
                    self._unknown = True
                    raise RobotProtocolError("geometry changed state or returned a stale frame")
                return self._response(binding, point.to_dict())
            raise RobotProtocolError(f"unsupported robot method {method!r}")

    def _value(self, result: Any) -> dict:
        observation = result.observation
        state = observation.state
        channel = state.get("public_history") if isinstance(state, Mapping) else None
        if type(channel) is not History:
            return result.to_dict()
        value = {
            item.name: _thaw_json(getattr(result, item.name))
            for item in fields(result)
            if item.name != "observation"
        }
        value["observation"] = {
            "state": {
                key: _thaw_json(item) for key, item in state.items() if key != "public_history"
            },
            "artifact_refs": [ref.model_dump(mode="json") for ref in observation.artifact_refs],
            "timestamp": observation.timestamp,
            "backend_metadata": _thaw_json(observation.backend_metadata),
        }
        return value

    def _response(self, binding: Mapping[str, Any], value: Any, observation: Any = None) -> dict:
        artifacts, delta, references = {}, None, {}
        channel = None
        if observation is not None:
            references.update((ref.id, ref) for ref in observation.artifact_refs)
            state = observation.state
            channel = state.get("public_history") if isinstance(state, Mapping) else None
            if type(channel) is History:
                offset = 0 if self._history is None else self._history.count
                previous = channel.prefix(offset).digest
                if channel.episode_id != self._episode or (
                    self._history is not None
                    and (previous != self._history.digest or channel.count != offset + 1)
                ):
                    raise RobotProtocolError(
                        "worker history prefix changed or did not append one frame"
                    )
                frames = []
                for index in range(offset, channel.count):
                    frame = channel.frames[index]
                    frames.append(
                        {
                            "front": frame["front"],
                            "wrist": frame["wrist"],
                            "state": list(frame["state"]),
                        }
                    )
                    for camera in ("front", "wrist"):
                        ref = channel.ref(frame[camera])
                        references[ref.id] = ref
                delta = {
                    "episode_id": channel.episode_id,
                    "exec_start_idx": channel.exec_start_idx,
                    "offset": offset,
                    "count": channel.count,
                    "previous": previous,
                    "digest": channel.digest,
                    "frames": frames,
                    "refs": [ref.model_dump(mode="json") for ref in references.values()],
                }
            elif self._history is not None:
                raise RobotProtocolError("worker omitted active episode history")
        for ref in references.values():
            if ref.id not in self._sent:
                artifacts[ref.id] = base64.b64encode(self._store.get(ref)).decode("ascii")
        self._sent.update(references)
        if type(channel) is History:
            self._history = channel
        response = {
            "binding": {**binding, "step": self._steps},
            "value": value,
            "artifacts": artifacts,
        }
        if delta is not None:
            response["history"] = delta
        return response

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._backend.close()


def serve(
    backend: RobotBackend,
    *,
    artifact_store: ArtifactStore,
    host: str = "127.0.0.1",
    port: int = 8080,
    geometry: bool = False,
    benchmark: str | None = None,
) -> None:
    """Serve one owned backend serially, closing it on server shutdown."""
    worker = Worker(backend, artifact_store=artifact_store, geometry=geometry, benchmark=benchmark)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/call":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 1 or length > 1024 * 1024:
                    raise ValueError("request size must be between 1 byte and 1 MiB")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or set(payload) != {"method", "args", "kwargs"}:
                    raise ValueError("expected method, args and kwargs")
                if not isinstance(payload["args"], list) or not isinstance(payload["kwargs"], dict):
                    raise ValueError("args must be a list and kwargs must be an object")
                value = worker.call(
                    payload["method"], args=tuple(payload["args"]), kwargs=payload["kwargs"]
                )
                response = {"ok": True, "result": value}
            except Exception as exc:
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            raw = json.dumps(response, allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                # The client entered UNKNOWN. It may only close or reset later.
                logger.warning("robot response was lost after dispatch")

        def log_message(self, format: str, *args: Any) -> None:
            logger.debug(format, *args)

    try:
        with HTTPServer((host, port), Handler) as server:
            server.serve_forever()
    finally:
        worker.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("libero", "liberopro", "harness", "robocasa", "robomme", "calvin"),
        required=True,
    )
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--dataset", help="CALVIN validation dataset directory")
    parser.add_argument("--adapter", choices=("harness",), default="harness")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--record-fps", type=int)
    parser.add_argument("--seed-scope", choices=("episode", "task_environment"), default="episode")
    parser.add_argument("--gripper-rule", choices=("sign", "continuous"), default="sign")
    args = parser.parse_args()
    if args.dataset is not None and args.backend != "calvin":
        parser.error("--dataset is supported only by the CALVIN backend")
    if args.depth and args.backend not in {"libero", "liberopro", "robocasa", "harness"}:
        parser.error("--depth requires libero, liberopro or robocasa")
    if args.record_dir is not None and args.backend not in {"libero", "liberopro", "harness"}:
        parser.error("--record-dir requires LIBERO or LIBERO-Pro")
    if args.seed_scope != "episode" and args.backend not in {"libero", "liberopro", "harness"}:
        parser.error("--seed-scope applies only to LIBERO or LIBERO-Pro")
    if args.record_fps is not None and (args.record_dir is None or args.record_fps < 1):
        parser.error("--record-fps requires --record-dir and a positive value")
    if args.gripper_rule != "sign" and args.backend not in {"libero", "liberopro", "harness"}:
        parser.error("--gripper-rule applies only to LIBERO or LIBERO-Pro")
    store = ArtifactStore(args.artifacts)
    if args.backend in {"libero", "harness"}:
        from alphaapollo.common.execution.robotics.backends.libero import LiberoBackend

        backend = LiberoBackend(
            artifact_store=store,
            enable_depth=args.depth,
            record_dir=args.record_dir,
            record_fps=args.record_fps or 20,
            seed_scope=args.seed_scope,
            gripper_rule=args.gripper_rule,
        )
    elif args.backend == "liberopro":
        from alphaapollo.common.execution.robotics.backends.liberopro import LiberoProBackend

        backend = LiberoProBackend(
            artifact_store=store,
            enable_depth=args.depth,
            record_dir=args.record_dir,
            record_fps=args.record_fps or 20,
            seed_scope=args.seed_scope,
            gripper_rule=args.gripper_rule,
        )
    elif args.backend == "robocasa":
        from alphaapollo.common.execution.robotics.backends.robocasa import RoboCasaBackend

        backend = RoboCasaBackend(artifact_store=store, enable_depth=args.depth)
    elif args.backend == "robomme":
        from alphaapollo.common.execution.robotics.backends.robomme import RoboMMEBackend

        backend = RoboMMEBackend(artifact_store=store)
    else:
        from alphaapollo.common.execution.robotics.backends.calvin import CalvinBackend

        backend = CalvinBackend(
            artifact_store=store, dataset_path=args.dataset or "/data/calvin/dataset/validation"
        )

    def cancel(signum: int, frame: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        serve(
            backend,
            artifact_store=store,
            host=args.host,
            port=args.port,
            geometry=args.depth,
        )
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
