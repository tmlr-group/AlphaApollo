# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Canonical ``RobotBackend`` transported to an external robot service."""

from __future__ import annotations

import base64
import http.client
import json
import math
import threading
import urllib.error
import urllib.request
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.robotics.history import History
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore


@runtime_checkable
class RobotRpcTransport(Protocol):
    """Transport for AlphaApollo's canonical robot RPC contract."""

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any: ...

    def close(self) -> None: ...


class RobotRpcError(RuntimeError):
    """Transport or remote-dispatch failure with stable method identity."""

    def __init__(self, method: str, message: str, *, traceback: str | None = None) -> None:
        super().__init__(f"{method}: {message}")
        self.method = method
        self.server_traceback = traceback


def _decode_rpc_json(value: Any) -> Any:
    if isinstance(value, dict):
        if "__ndarray__" in value and set(value) <= {"__ndarray__", "dtype", "shape"}:
            try:
                import numpy as np
            except ImportError as exc:
                raise RuntimeError(
                    "decoding canonical robot RPC ndarray responses requires the optional "
                    "robotics dependencies"
                ) from exc
            raw = base64.b64decode(value["__ndarray__"], validate=True)
            # Return plain nested lists: every decoded value feeds records
            # whose validation rejects ndarray, so an array here would only
            # guarantee a downstream ValueError.
            return (
                np.frombuffer(raw, dtype=value.get("dtype"))
                .reshape(value.get("shape", (-1,)))
                .tolist()
            )
        return {key: _decode_rpc_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_rpc_json(item) for item in value]
    return value


class _RpcJsonEncoder(json.JSONEncoder):
    def default(self, value: Any) -> Any:
        try:
            import numpy as np
        except ImportError:
            return super().default(value)
        if isinstance(value, np.ndarray):
            return {
                "__ndarray__": base64.b64encode(value.tobytes()).decode("ascii"),
                "dtype": str(value.dtype),
                "shape": list(value.shape),
            }
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        return super().default(value)


class HttpRobotRpcTransport:
    """HTTP transport for AlphaApollo's canonical robot RPC contract."""

    def __init__(self, endpoint: str, *, default_timeout_s: float = 30.0) -> None:
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint must be non-empty")
        normalized = endpoint.strip()
        if not normalized.startswith(("http://", "https://")):
            normalized = f"http://{normalized}"
        if (
            isinstance(default_timeout_s, bool)
            or not isinstance(default_timeout_s, (int, float))
            or not math.isfinite(default_timeout_s)
            or default_timeout_s <= 0
        ):
            raise ValueError("default_timeout_s must be finite and positive")
        self.endpoint = normalized.rstrip("/")
        self.default_timeout_s = float(default_timeout_s)
        self._closed = False

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        if self._closed:
            raise RuntimeError("HTTP robot RPC transport is closed")
        if not isinstance(method, str) or not method.strip():
            raise ValueError("method must be non-empty")
        timeout = self.default_timeout_s if timeout_s is None else timeout_s
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        body = json.dumps(
            {"method": method, "args": list(args), "kwargs": dict(kwargs or {})},
            cls=_RpcJsonEncoder,
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.endpoint}/call",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        status: int | None = None
        try:
            with urllib.request.urlopen(request, timeout=float(timeout)) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            try:
                raw = exc.read()
            except (OSError, http.client.HTTPException) as read_exc:
                raise RobotRpcError(
                    method, f"HTTP {exc.code} error body unreadable: {read_exc}"
                ) from read_exc
        # BadStatusLine/IncompleteRead subclass HTTPException, not OSError;
        # unwrapped they would bypass every RobotRpcError handler.
        except (OSError, http.client.HTTPException) as exc:
            raise RobotRpcError(method, f"HTTP request failed: {exc}") from exc
        try:
            envelope = _decode_rpc_json(json.loads(raw))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            # A 404 with an HTML body must say "404", not just "invalid JSON".
            prefix = f"HTTP {status} with " if status is not None else ""
            raise RobotRpcError(method, f"{prefix}invalid JSON response: {exc}") from exc
        if not isinstance(envelope, Mapping):
            raise RobotRpcError(method, f"bad response type: {type(envelope).__name__}")
        if not envelope.get("ok"):
            prefix = f"HTTP {status}: " if status is not None else ""
            raise RobotRpcError(
                method,
                prefix + str(envelope.get("error", "remote call failed")),
                traceback=envelope.get("traceback"),
            )
        return envelope.get("result")

    def close(self) -> None:
        self._closed = True


def _mapping(value: Any, *, operation: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{operation} must return a mapping")
    return dict(value)


def _keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str] = frozenset(),
    operation: str,
) -> None:
    missing = sorted(required - set(value))
    unexpected = sorted(set(value) - required - optional)
    if missing or unexpected:
        raise ValueError(
            f"{operation} response schema mismatch: missing={missing}, unexpected={unexpected}"
        )


def _observation(value: Any, *, operation: str) -> RobotObservation:
    payload = _mapping(value, operation=operation)
    _keys(
        payload,
        required={"state", "artifact_refs", "timestamp", "backend_metadata"},
        operation=operation,
    )
    refs = payload["artifact_refs"]
    if isinstance(refs, (str, bytes, bytearray)) or not isinstance(refs, Sequence):
        raise TypeError(f"{operation}.artifact_refs must be a sequence")
    return RobotObservation(
        state=payload["state"],
        artifact_refs=tuple(refs),
        timestamp=payload["timestamp"],
        backend_metadata=payload["backend_metadata"],
    )


def _reset_result(value: Any) -> RobotResetResult:
    payload = _mapping(value, operation="robot.reset")
    _keys(payload, required={"observation", "info"}, operation="robot.reset")
    return RobotResetResult(
        observation=_observation(payload["observation"], operation="robot.reset.observation"),
        info=payload["info"],
    )


def _validate_reset_identity(
    task: RobotTask,
    context: EpisodeResetContext,
    result: RobotResetResult,
) -> None:
    """Require the remote worker to identify the episode it actually opened."""

    environment = result.info.get("environment")
    if not isinstance(environment, Mapping):
        raise ValueError("robot.reset response is missing info.environment identity metadata")
    for field in ("task_id", "benchmark", "environment_version"):
        expected = getattr(task, field)
        actual = environment.get(field)
        if actual != expected:
            raise ValueError(
                f"robot.reset environment identity mismatch for {field}: "
                f"requested {expected!r}, remote returned {actual!r}"
            )
    remote_metadata = environment.get("backend_metadata")
    if not isinstance(remote_metadata, Mapping):
        raise ValueError("robot.reset response environment identity is missing backend_metadata")
    expected_metadata = dict(task.backend_metadata)
    mismatches = {
        key: (expected, remote_metadata.get(key))
        for key, expected in expected_metadata.items()
        if remote_metadata.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"robot.reset environment backend_metadata mismatch: {mismatches!r}")
    remote_context = result.info.get("reset_context")
    if not isinstance(remote_context, Mapping):
        raise ValueError("robot.reset response is missing info.reset_context provenance")
    expected_context = context.to_dict()
    if dict(remote_context) != expected_context:
        raise ValueError(
            "robot.reset context mismatch: "
            f"requested {expected_context!r}, remote returned {dict(remote_context)!r}"
        )


def _transition(value: Any) -> RobotTransition:
    payload = _mapping(value, operation="robot.execute")
    _keys(
        payload,
        required={
            "observation",
            "steps_used",
            "terminated",
            "truncated",
            "success",
            "termination_reason",
            "info",
        },
        operation="robot.execute",
    )
    return RobotTransition(
        observation=_observation(payload["observation"], operation="robot.execute.observation"),
        steps_used=payload["steps_used"],
        terminated=payload["terminated"],
        truncated=payload["truncated"],
        success=payload["success"],
        termination_reason=payload["termination_reason"],
        info=payload["info"],
    )


class RemoteBackend:
    """Forward canonical records without exposing a transport to tools or agents.

    Action semantics and controller dimensions remain the remote worker's
    responsibility; this client validates only the canonical wire records.
    """

    def __init__(
        self,
        transport: RobotRpcTransport,
        *,
        timeout_s: float | None = None,
        version: int = 1,
        artifact_store: ArtifactStore | None = None,
    ) -> None:
        if not isinstance(transport, RobotRpcTransport):
            raise TypeError("transport must implement RobotRpcTransport")
        if timeout_s is not None and (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive when provided")
        if type(version) is not int or version not in (1, 2):
            raise ValueError("robot RPC version must be 1 or 2")
        if version == 2 and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("robot RPC v2 requires a local artifact_store")
        self._version = version
        self._store = artifact_store
        self._lock = threading.RLock()
        self._session = uuid.uuid4().hex
        self._request = 0
        self._episode: str | None = None
        self._leased = False
        self._capabilities: dict[str, Any] | None = None
        self._history: History | None = None
        self._received: dict[str, str] = {}
        self._transport = transport
        self._timeout_s = None if timeout_s is None else float(timeout_s)
        self._task: RobotTask | None = None
        self._observation: RobotObservation | None = None
        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._termination_reason: str | None = None
        self._steps_used = 0
        self._episode_unknown = False
        self._closed = False

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def success(self) -> bool | None:
        return self._success

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    @property
    def steps_used(self) -> int:
        return self._steps_used

    def status(self) -> RobotEpisodeStatus:
        """Return the last synchronized atomic snapshot of the remote episode.

        Refuses while the episode is unknown after a lost response, so a
        stale local count can never be published as authoritative. The
        worker protocol does not yet carry a settle audit, so
        ``reset_settle_steps`` reports zero.
        """
        with self._lock:
            self._require_active("read status")
            self._require_synchronized()
            return RobotEpisodeStatus(
                terminated=self._terminated,
                truncated=self._truncated,
                success=self._success,
                termination_reason=self._termination_reason,
                episode_steps_used=self._steps_used,
            )

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        with self._lock:
            self._require_open()
            # Clear the cached episode before issuing or parsing reset.  A
            # timeout or schema error must not make the old episode runnable.
            self._invalidate_episode()
            if not isinstance(task, RobotTask):
                raise TypeError("task must be a RobotTask")
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            if self._version == 2:
                self.probe()
                self._episode = context.episode_id
                self._leased = True
            try:
                result = _reset_result(
                    self._call(
                        "robot.reset",
                        args=(task.to_dict(), context.to_dict()),
                        timeout_s=self._timeout_s,
                    )
                )
                _validate_reset_identity(task, context, result)
            except BaseException:
                if self._version == 2:
                    self._episode_unknown = True
                try:
                    self._call("robot.close", timeout_s=self._timeout_s)
                except Exception:
                    pass
                raise
            self._task = task
            self._observation = result.observation
            self._terminated = False
            self._truncated = False
            self._success = None
            self._termination_reason = None
            self._steps_used = 0
            return result

    def observe(self) -> RobotObservation:
        with self._lock:
            self._require_active("observe")
            self._require_synchronized()
            # Same cost model as the in-process backends: reset/execute already
            # returned the current observation, so observe() serves the cache
            # instead of paying an RPC round trip per call (the #254 primitives
            # observe 2-3x per simulator step).
            cached = self._observation
            if cached is None:
                raise RuntimeError("reset must be called before observe")
            return cached

    def execute(self, action: RobotAction) -> RobotTransition:
        with self._lock:
            self._require_active("execute")
            self._require_synchronized()
            if not isinstance(action, RobotAction):
                raise TypeError("action must be a RobotAction")
            if self._terminated or self._truncated:
                raise RuntimeError("cannot execute an action after the remote episode is terminal")
            try:
                transition = _transition(
                    self._call(
                        "robot.execute",
                        args=(action.to_dict(),),
                        timeout_s=self._timeout_s,
                    )
                )
            except BaseException:
                # The worker may have stepped before the response was lost or
                # rejected.  Refuse observe/execute until reset re-establishes a
                # known episode instead of under-counting the remote step budget.
                self._episode_unknown = True
                raise
            expected_steps = self._steps_used + 1
            if transition.steps_used != expected_steps:
                self._episode_unknown = True
                raise RuntimeError(
                    "remote transition steps_used must be cumulative and advance by one: "
                    f"expected {expected_steps}, got {transition.steps_used}"
                )
            self._observation = transition.observation
            self._steps_used = transition.steps_used
            self._terminated = transition.terminated
            self._truncated = transition.truncated
            self._success = transition.success
            self._termination_reason = transition.termination_reason
            return transition

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            error: Exception | None = None
            try:
                if self._version == 1 or self._leased:
                    self._call("robot.close", timeout_s=self._timeout_s)
            except Exception as exc:  # noqa: BLE001 - transport cleanup must still run
                error = exc
            try:
                self._transport.close()
            except Exception:
                if error is None:
                    raise
            if error is not None:
                raise error

    def probe(self) -> dict[str, Any]:
        """Require an explicit v2 service; never infer capabilities from v1."""
        with self._lock:
            self._require_open()
            if self._version != 2:
                raise RuntimeError("capability negotiation requires robot RPC version=2")
            if self._capabilities is None:
                value = self._transport.call("robot.capabilities", timeout_s=self._timeout_s)
                if (
                    not isinstance(value, Mapping)
                    or type(value.get("version")) is not int
                    or value.get("version") != 2
                    or type(value.get("geometry")) is not bool
                    or value.get("artifacts") is not True
                    or value.get("exclusive") is not True
                    or value.get("settling") != "controller"
                    or value.get("history") != "delta"
                    or value.get("backend")
                    not in {"libero", "harness", "robocasa", "robomme", "custom"}
                    or value.get("benchmark")
                    not in {"libero", "liberopro", "robocasa", "robomme", "calvin", None}
                    or value.get("step_unit")
                    not in {"native_simulator_step", "external_action", None}
                    or (
                        value.get("source_revision") is not None
                        and not isinstance(value["source_revision"], str)
                    )
                ):
                    raise RobotRpcError("robot.capabilities", "unsupported worker capabilities")
                self._capabilities = dict(value)
            return dict(self._capabilities)

    def _call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        if self._version == 1:
            return self._transport.call(method, args=args, timeout_s=timeout_s)
        self._request += 1
        binding = {
            "version": 2,
            "session": self._session,
            "request": self._request,
            "episode": self._episode,
            "step": self._steps_used,
        }
        response = self._transport.call(
            method,
            args=args,
            kwargs={**dict(kwargs or {}), "binding": binding},
            timeout_s=timeout_s,
        )
        if not isinstance(response, Mapping):
            raise RobotRpcError(method, "v2 response must be a mapping")
        actual = response.get("binding")
        expected = dict(binding)
        expected["step"] += int(method == "robot.execute")
        if method == "robot.close" and isinstance(actual, Mapping):
            expected["step"] = actual.get("step")
        if actual != expected:
            self._episode_unknown = True
            raise RobotRpcError(method, "response episode/request/step binding mismatch")
        value = response.get("value")
        blobs = response.get("artifacts", {})
        if not isinstance(blobs, Mapping):
            raise RobotRpcError(method, "artifacts must be a mapping")
        observation = value.get("observation") if isinstance(value, Mapping) else None
        refs = observation.get("artifact_refs", []) if isinstance(observation, Mapping) else []
        delta = response.get("history")
        history_refs = []
        if delta is not None:
            if (
                not isinstance(delta, Mapping)
                or set(delta)
                != {
                    "episode_id",
                    "exec_start_idx",
                    "offset",
                    "count",
                    "previous",
                    "digest",
                    "frames",
                    "refs",
                }
                or not isinstance(observation, Mapping)
                or not isinstance(delta["frames"], list)
                or not isinstance(delta["refs"], list)
            ):
                raise RobotRpcError(method, "invalid history delta")
            offset = 0 if self._history is None else self._history.count
            if (
                delta["episode_id"] != self._episode
                or type(delta["offset"]) is not int
                or delta["offset"] != offset
                or type(delta["count"]) is not int
                or delta["count"] != offset + len(delta["frames"])
                or (method == "robot.execute" and len(delta["frames"]) != 1)
                or (
                    self._history is not None
                    and (
                        delta["previous"] != self._history.digest
                        or delta["exec_start_idx"] != self._history.exec_start_idx
                    )
                )
            ):
                raise RobotRpcError(method, "noncontiguous or changed episode history")
            history_refs = delta["refs"]
        elif observation is not None and self._history is not None:
            raise RobotRpcError(method, "missing episode history delta")
        records = {}
        for item in [*refs, *history_refs]:
            ref = ArtifactRef.model_validate(item)
            if ref.id in records and records[ref.id] != ref:
                raise RobotRpcError(method, "conflicting artifact references")
            records[ref.id] = ref
        expected_ids = set()
        for ref in records.values():
            encoded = blobs.get(ref.id)
            assert self._store is not None
            if encoded is None:
                if self._received.get(ref.id) != ref.hash:
                    raise RobotRpcError(method, "missing observation artifact bytes")
                self._store.get(ref)
                continue
            expected_ids.add(ref.id)
            if not isinstance(encoded, str):
                raise RobotRpcError(method, "invalid observation artifact bytes")
            content = base64.b64decode(encoded, validate=True)
            stored = self._store.put(
                content,
                type_=ref.type or "application/octet-stream",
                created_by=ref.created_by or "remote-backend",
                provenance=ref.provenance,
                contamination_flags=ref.contamination_flags,
            )
            if stored.id != ref.id or stored.hash != ref.hash:
                raise RobotRpcError(method, "observation artifact content hash mismatch")
            self._received[ref.id] = ref.hash
        if set(blobs) != expected_ids:
            raise RobotRpcError(method, "unexpected observation artifacts")
        if delta is not None:
            if self._history is None:
                if method != "robot.reset":
                    raise RobotRpcError(method, "history must begin at reset")
                history = History(
                    delta["episode_id"], delta["exec_start_idx"], delta["frames"], history_refs
                )
                if history.prefix(0).digest != delta["previous"]:
                    raise RobotRpcError(method, "history genesis digest mismatch")
            else:
                history = self._history.append(delta["frames"], history_refs)
            if history.digest != delta["digest"]:
                raise RobotRpcError(method, "history prefix digest mismatch")
            state = observation["state"]
            if not isinstance(state, Mapping) or "public_history" in state:
                raise RobotRpcError(method, "history delta requires a compact observation")
            observation["state"] = {**state, "public_history": history}
            self._history = history
        return value

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Ground only the currently cached frame, without advancing simulation."""
        with self._lock:
            self._require_active("back_project")
            self._require_synchronized()
            if not self.probe()["geometry"]:
                raise RuntimeError("remote worker does not support geometry")
            if not isinstance(camera, str) or not camera:
                raise ValueError("camera must be non-empty")
            if type(pixel_x) is not int or type(pixel_y) is not int:
                raise TypeError("pixel coordinates must be integers")
            observation = self.observe()
            value = self._call(
                "robot.back_project",
                kwargs={
                    "camera": camera,
                    "pixel_x": pixel_x,
                    "pixel_y": pixel_y,
                    "timestamp": observation.timestamp,
                },
                timeout_s=self._timeout_s,
            )
            value = _mapping(value, operation="robot.back_project")
            _keys(
                value,
                required={
                    "camera",
                    "pixel",
                    "image_size",
                    "depth_m",
                    "world_xyz",
                    "frame",
                    "episode_steps_used",
                    "observation_timestamp",
                },
                operation="robot.back_project",
            )
            if value["frame"] != "world":
                raise ValueError("grounding frame must be world")
            point = RobotGroundedPoint(
                camera=value["camera"],
                pixel_x=value["pixel"]["x"],
                pixel_y=value["pixel"]["y"],
                image_width=value["image_size"]["width"],
                image_height=value["image_size"]["height"],
                depth_m=value["depth_m"],
                world_xyz=value["world_xyz"],
                steps_used=value["episode_steps_used"],
                observation_timestamp=value["observation_timestamp"],
            )
            if (
                point.camera != camera
                or point.pixel_x != pixel_x
                or point.pixel_y != pixel_y
                or point.steps_used != self._steps_used
                or point.observation_timestamp != observation.timestamp
            ):
                raise RobotRpcError(
                    "robot.back_project", "grounding does not identify the current frame"
                )
            return point

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("remote backend is closed")

    def _invalidate_episode(self) -> None:
        """Clear all locally cached episode state before a new reset."""

        self._history, self._received = None, {}
        self._task = None
        self._observation = None
        self._terminated = False
        self._truncated = False
        self._success = None
        self._termination_reason = None
        self._steps_used = 0
        self._episode_unknown = False

    def _require_active(self, operation: str) -> None:
        self._require_open()
        if self._task is None:
            raise RuntimeError(f"reset must be called before {operation}")

    def _require_synchronized(self) -> None:
        if self._episode_unknown:
            raise RuntimeError("remote episode state is unknown; reset is required")


__all__ = [
    "HttpRobotRpcTransport",
    "RemoteBackend",
    "RobotRpcError",
    "RobotRpcTransport",
]
