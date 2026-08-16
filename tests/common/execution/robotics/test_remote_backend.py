"""Remote robot backend transport and schema-boundary tests."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotBackend,
    RobotObservation,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.backends import RemoteBackend


def _observation(frame: int) -> RobotObservation:
    return RobotObservation(
        state={"frame": frame},
        timestamp=f"2026-08-16T00:00:0{frame}Z",
        backend_metadata={"backend": "remote"},
    )


def _task() -> RobotTask:
    return RobotTask(
        task_id="remote-task-1",
        benchmark="libero",
        instruction="pick up the cup",
        environment_version="libero-0.1",
        backend_metadata={"suite": "libero_spatial", "task": 0, "seed": 7},
    )


def _transition(frame: int, *, terminal: bool) -> RobotTransition:
    return RobotTransition(
        observation=_observation(frame),
        steps_used=3,
        terminated=terminal,
        truncated=False,
        success=True if terminal else None,
        termination_reason="task_success" if terminal else None,
        info={"server_step": frame},
    )


class _Transport:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], Mapping[str, Any] | None, float | None]] = []
        self.closed = False
        self.transitions = [_transition(1, terminal=False), _transition(2, terminal=True)]

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        self.calls.append((method, args, kwargs, timeout_s))
        if method == "robot.reset":
            return {"observation": _observation(0).to_dict(), "info": {"worker": "a"}}
        if method == "robot.observe":
            return _observation(0).to_dict()
        if method == "robot.execute":
            return self.transitions.pop(0).to_dict()
        if method == "robot.close":
            return {"closed": True}
        raise AssertionError(method)

    def close(self) -> None:
        self.closed = True


def test_remote_backend_round_trips_canonical_records_and_accumulates_steps() -> None:
    transport = _Transport()
    backend = RemoteBackend(transport, timeout_s=12)

    reset = backend.reset(_task())
    observed = backend.observe()
    first = backend.execute(RobotAction(kind="continuous", arguments={"values": [0.1]}))
    second = backend.execute(RobotAction(kind="continuous", arguments={"values": [0.2]}))

    assert isinstance(backend, RobotBackend)
    assert reset.info["worker"] == "a"
    assert observed.state["frame"] == 0
    assert first.done is False
    assert second.success is True
    assert backend.steps_used == 6
    assert backend.terminated is True
    assert backend.success is True
    assert transport.calls[0][0] == "robot.reset"
    assert transport.calls[0][1][0]["task_id"] == "remote-task-1"
    assert transport.calls[2][1][0]["kind"] == "continuous"
    assert all(call[3] == 12 for call in transport.calls)


def test_remote_backend_rejects_response_schema_drift_before_publishing_state() -> None:
    class _DriftedTransport(_Transport):
        def call(self, method: str, **kwargs: Any) -> Any:
            if method == "robot.reset":
                payload = {"observation": _observation(0).to_dict(), "info": {}}
                payload["invented_success"] = True
                return payload
            return super().call(method, **kwargs)

    backend = RemoteBackend(_DriftedTransport())

    with pytest.raises(ValueError, match="unexpected=.*invented_success"):
        backend.reset(_task())
    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.observe()


def test_remote_backend_closes_transport_even_when_remote_cleanup_fails() -> None:
    class _FailingCloseTransport(_Transport):
        def call(self, method: str, **kwargs: Any) -> Any:
            if method == "robot.close":
                raise TimeoutError("remote close timed out")
            return super().call(method, **kwargs)

    transport = _FailingCloseTransport()
    backend = RemoteBackend(transport)
    backend.reset(_task())

    with pytest.raises(TimeoutError, match="timed out"):
        backend.close()

    assert transport.closed is True
    backend.close()


def test_remote_backend_rejects_post_terminal_execution() -> None:
    transport = _Transport()
    transport.transitions = [_transition(1, terminal=True)]
    backend = RemoteBackend(transport)
    backend.reset(_task())
    backend.execute(RobotAction(kind="continuous", arguments={"values": [0.1]}))

    with pytest.raises(RuntimeError, match="terminal"):
        backend.execute(RobotAction(kind="continuous", arguments={"values": [0.2]}))
