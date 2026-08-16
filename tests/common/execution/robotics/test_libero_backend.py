"""LIBERO backend tests against the RPent RPC surface."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from alphaapollo.common.execution.robotics import RobotAction, RobotBackend, RobotTask
from alphaapollo.common.execution.robotics.backends import LiberoBackend
from alphaapollo.common.execution.workspace import ArtifactStore

_INSTRUCTION = "pick up the black bowl and place it on the plate"


def _task(**metadata: Any) -> RobotTask:
    values = {
        "suite": "libero_spatial",
        "task": 3,
        "seed": 7,
        "max_episode_steps": 3,
    }
    values.update(metadata)
    return RobotTask(
        task_id="libero-spatial-3-7",
        benchmark="libero",
        instruction=_INSTRUCTION,
        environment_version="libero-0.1.0",
        backend_metadata=values,
    )


def _observation(step: int) -> dict[str, Any]:
    return {
        "states": [float(step), 0.25],
        "main_images": [[[step, 0, 0]]],
        "wrist_images": None,
        "extra_view_images": None,
        "task_descriptions": [_INSTRUCTION],
    }


class _Transport:
    def __init__(self, *, succeeds_after: int | None = 2) -> None:
        self.succeeds_after = succeeds_after
        self.steps = 0
        self.closed = False
        self.calls: list[tuple[str, tuple[Any, ...], float | None]] = []
        self.metadata = {
            "suite": "libero_spatial",
            "task": 3,
            "seed": 7,
            "max_episode_steps": 3,
        }

    def call(
        self,
        method: str,
        *,
        args: tuple[Any, ...] = (),
        kwargs: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> Any:
        assert kwargs is None
        self.calls.append((method, args, timeout_s))
        if method == "env.get_env_meta":
            return dict(self.metadata)
        if method == "env.reset":
            self.steps = 0
            return _observation(0), {"reset_id": 17}
        if method == "env.get_task_language":
            return _INSTRUCTION
        if method == "env.step":
            assert args == ((0.1, -0.2),)
            self.steps += 1
            succeeded = self.succeeds_after is not None and self.steps >= self.succeeds_after
            return (
                _observation(self.steps),
                1.0 if succeeded else 0.0,
                [succeeded],
                [False],
                {"step": self.steps},
            )
        raise AssertionError(method)

    def close(self) -> None:
        self.closed = True


def _action() -> RobotAction:
    return RobotAction(
        kind="continuous",
        arguments={"values": [0.1, -0.2]},
        provenance={"provider": "fake-vla"},
    )


def _backend(transport: _Transport, artifact_dir: Path) -> LiberoBackend:
    return LiberoBackend(
        transport,
        artifact_store=ArtifactStore(artifact_dir),
        image_encoder=lambda image: f"png:{image}".encode(),
        clock=lambda: "2026-08-16T00:00:00Z",
        timeout_s=12,
    )


def test_libero_backend_uses_rpc_success_signal_and_publishes_artifacts(tmp_path: Path) -> None:
    transport = _Transport()
    backend = _backend(transport, tmp_path / "artifacts")

    reset = backend.reset(_task())
    first = backend.execute(_action())
    second = backend.execute(_action())

    assert isinstance(backend, RobotBackend)
    assert reset.info["environment"]["task"] == 3
    assert reset.observation.state["states"] == (0.0, 0.25)
    assert reset.observation.artifact_refs[0].type == "image/png"
    assert reset.observation.backend_metadata["artifact_roles"]["fixed_camera"]
    assert first.done is False
    assert first.success is None
    assert second.terminated is True
    assert second.success is True
    assert second.termination_reason == "task_success"
    assert backend.steps_used == 2
    assert all(call[2] == 12 for call in transport.calls)


def test_libero_backend_treats_truncation_as_failure(tmp_path: Path) -> None:
    transport = _Transport(succeeds_after=None)
    transport.metadata["max_episode_steps"] = 1
    backend = _backend(transport, tmp_path / "artifacts")
    backend.reset(_task(max_episode_steps=1))

    transition = backend.execute(_action())

    assert transition.terminated is False
    assert transition.truncated is True
    assert transition.success is False
    assert transition.termination_reason == "time_limit"


def test_libero_backend_rejects_stale_environment_before_reset(tmp_path: Path) -> None:
    transport = _Transport()
    transport.metadata["seed"] = 8
    backend = _backend(transport, tmp_path / "artifacts")

    with pytest.raises(ValueError, match="metadata mismatch"):
        backend.reset(_task())

    assert [call[0] for call in transport.calls] == ["env.get_env_meta"]
    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.observe()


def test_libero_backend_rejects_different_task_language(tmp_path: Path) -> None:
    class _WrongLanguageTransport(_Transport):
        def call(self, method: str, **kwargs: Any) -> Any:
            if method == "env.get_task_language":
                return "a different task"
            return super().call(method, **kwargs)

    backend = _backend(_WrongLanguageTransport(), tmp_path / "artifacts")

    with pytest.raises(ValueError, match="prepared instruction"):
        backend.reset(_task())

    with pytest.raises(RuntimeError, match="reset must be called"):
        backend.observe()


def test_libero_backend_requires_artifact_store_for_camera_observations() -> None:
    backend = LiberoBackend(_Transport(), image_encoder=lambda image: b"png")

    with pytest.raises(RuntimeError, match="artifact_store"):
        backend.reset(_task())


def test_libero_backend_validates_actions_and_closes_transport(tmp_path: Path) -> None:
    transport = _Transport()
    backend = _backend(transport, tmp_path / "artifacts")
    backend.reset(_task())

    with pytest.raises(TypeError, match="must be numeric"):
        backend.execute(RobotAction(kind="continuous", arguments={"values": [True]}))

    backend.close()
    backend.close()
    assert transport.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        backend.observe()
