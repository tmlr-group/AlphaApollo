# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Canonical ``RobotBackend`` transported to an external robot service."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution.robotics.schemas import (
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)


@runtime_checkable
class RobotRpcTransport(Protocol):
    """RPent-compatible request transport used by :class:`RemoteBackend`."""

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any: ...

    def close(self) -> None: ...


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
    """Forward canonical records without exposing a transport to tools or agents."""

    def __init__(
        self,
        transport: RobotRpcTransport,
        *,
        timeout_s: float | None = None,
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
        self._transport = transport
        self._timeout_s = None if timeout_s is None else float(timeout_s)
        self._task: RobotTask | None = None
        self._observation: RobotObservation | None = None
        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._termination_reason: str | None = None
        self._steps_used = 0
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

    def reset(self, task: RobotTask) -> RobotResetResult:
        self._require_open()
        if not isinstance(task, RobotTask):
            raise TypeError("task must be a RobotTask")
        result = _reset_result(
            self._transport.call(
                "robot.reset",
                args=(task.to_dict(),),
                timeout_s=self._timeout_s,
            )
        )
        self._task = task
        self._observation = result.observation
        self._terminated = False
        self._truncated = False
        self._success = None
        self._termination_reason = None
        self._steps_used = 0
        return result

    def observe(self) -> RobotObservation:
        self._require_active("observe")
        observation = _observation(
            self._transport.call("robot.observe", timeout_s=self._timeout_s),
            operation="robot.observe",
        )
        self._observation = observation
        return observation

    def execute(self, action: RobotAction) -> RobotTransition:
        self._require_active("execute")
        if not isinstance(action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot execute an action after the remote episode is terminal")
        transition = _transition(
            self._transport.call(
                "robot.execute",
                args=(action.to_dict(),),
                timeout_s=self._timeout_s,
            )
        )
        self._observation = transition.observation
        self._steps_used += transition.steps_used
        self._terminated = transition.terminated
        self._truncated = transition.truncated
        self._success = transition.success
        self._termination_reason = transition.termination_reason
        return transition

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error: Exception | None = None
        try:
            self._transport.call("robot.close", timeout_s=self._timeout_s)
        except Exception as exc:  # noqa: BLE001 - transport cleanup must still run
            error = exc
        try:
            self._transport.close()
        except Exception:
            if error is None:
                raise
        if error is not None:
            raise error

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("remote backend is closed")

    def _require_active(self, operation: str) -> None:
        self._require_open()
        if self._task is None:
            raise RuntimeError(f"reset must be called before {operation}")


__all__ = ["RemoteBackend", "RobotRpcTransport"]
