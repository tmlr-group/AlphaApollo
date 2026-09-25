"""Host-runnable lifecycle contracts for the harness RoboCasa backend.

These drive the adapter through a stubbed benchmark factory (no vla_eval, no
simulator) to pin the close() threading semantics the Session/adapter split
relies on.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends import robocasa
from alphaapollo.common.execution.robotics.backends.robocasa import runtime
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotTask,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def _task() -> RobotTask:
    version = f"robocasa-{runtime.ROBOCASA_REVISION}+robosuite-{runtime.ROBOSUITE_REVISION}"
    metadata = {
        "protocol": robocasa.PROTOCOL,
        "action_format": robocasa.ACTION_FORMAT,
        "task_name": "CoffeeSetupMug",
        "suite": "atomic_seen",
        "split": "pretrain",
        "max_episode_steps": 4,
        "success_check_interval": 1,
        "source_revision": runtime.ROBOCASA_REVISION,
        "robosuite_revision": runtime.ROBOSUITE_REVISION,
    }
    return RobotTask("coffee", "robocasa", "instruction supplied by reset", version, metadata)


def _context() -> EpisodeResetContext:
    return EpisodeResetContext("episode-7", 0, 7)


def _obs() -> dict:
    return {
        "video.robot0_agentview_left": np.zeros((2, 1, 3), dtype=np.uint8),
        "video.robot0_agentview_right": np.zeros((2, 1, 3), dtype=np.uint8),
        "video.robot0_eye_in_hand": np.zeros((2, 1, 3), dtype=np.uint8),
        "state.end_effector_position_relative": np.zeros(3),
        "state.end_effector_rotation_relative": np.array([0.0, 0.0, 0.0, 1.0]),
        "state.gripper_qpos": np.zeros(2),
        "state.base_position": np.zeros(3),
        "state.base_rotation": np.array([0.0, 0.0, 0.0, 1.0]),
        "annotation.human.task_description": "put the sampled mug in the coffee machine",
    }


class _StubBenchmark:
    def __init__(self, **options: object) -> None:
        self._horizon = 4
        self.cleaned = False
        self._last = SimpleNamespace(obs=_obs(), done=False, info={"success": False}, reward=0.0)

    def get_tasks(self) -> list[dict[str, object]]:
        return [{"name": "CoffeeSetupMug", "suite": "atomic_seen"}]

    async def start_episode(self, task: dict[str, object]) -> None:
        return None

    def result(self) -> SimpleNamespace:
        return self._last

    def horizon(self) -> int:
        return self._horizon

    def native_env(self) -> None:
        return None

    def current_task(self) -> None:
        return None

    def steps(self) -> int:
        return 0

    def cleanup(self) -> None:
        self.cleaned = True


def _backend(tmp_path) -> robocasa.RoboCasaBackend:
    return robocasa.RoboCasaBackend(
        artifact_store=ArtifactStore(tmp_path),
        factory=lambda **options: _StubBenchmark(**options),
        image_encoder=lambda image: b"png",
        clock=lambda: "2026-09-21T00:00:00Z",
    )


def test_close_from_owner_thread_disposes_without_deadlock(tmp_path):
    backend = _backend(tmp_path)
    backend.reset(_task(), _context())
    benchmark = backend._benchmark
    # The single-worker executor is the simulator owner thread. Mirroring the
    # Session discipline (caller holds the lock across submit/result) pins the
    # real hazard: a lock-taking owner path would deadlock on this held lock.
    with backend._lock:
        backend._executor.submit(backend.close).result(timeout=10)
    assert backend._closed is True
    assert backend._benchmark is None
    assert benchmark.cleaned


def test_close_from_caller_thread_is_idempotent(tmp_path):
    backend = _backend(tmp_path)
    backend.reset(_task(), _context())
    benchmark = backend._benchmark
    backend.close()
    backend.close()
    assert backend._closed is True
    assert benchmark.cleaned


def test_recorder_reset_captures_retry_identity_on_owner_thread(tmp_path):
    import json

    from alphaapollo.common.execution.robotics.evidence import ExecutionJournal, execution_scope

    backend = robocasa.RoboCasaBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        factory=_StubBenchmark,
        image_encoder=lambda image: b"png",
        record_dir=tmp_path / "recordings",
        video_sink_factory=lambda *_: SimpleNamespace(append=lambda _: None, close=lambda: None),
    )
    try:
        for retry in (0, 1):
            journal = ExecutionJournal(f"execution-{retry}", metadata={"retry_ordinal": retry})
            with execution_scope(journal, journal.execution_id):
                backend.reset(_task(), _context())
    finally:
        backend.close()
    records = sorted((tmp_path / "recordings").glob("*/episode.json"))
    assert len(records) == 2
    for retry, path in enumerate(records):
        metadata = json.loads(path.read_bytes())
        assert metadata["execution"]["episode_execution_id"] == f"execution-{retry}"
        assert metadata["summary"]["frames_recorded"] == 1


def test_failed_recorder_close_during_reset_invalidates_previous_episode(tmp_path):
    from alphaapollo.common.execution.robotics import RobotAction
    from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError

    def fail_close():
        raise RuntimeError("encoder close failed")

    backend = robocasa.RoboCasaBackend(
        artifact_store=ArtifactStore(tmp_path / "artifacts"),
        factory=_StubBenchmark,
        image_encoder=lambda image: b"png",
        record_dir=tmp_path / "recordings",
        video_sink_factory=lambda *_: SimpleNamespace(append=lambda _: None, close=fail_close),
    )
    try:
        backend.reset(_task(), _context())
        benchmark = backend._benchmark
        with pytest.raises(RuntimeError, match="encoder close failed"):
            backend.reset(_task(), _context())
        assert benchmark.cleaned
        assert backend._benchmark is None
        for operation in (
            backend.observe,
            backend.status,
            lambda: backend.execute(
                RobotAction(kind="continuous", arguments={"values": [0.0] * 12})
            ),
        ):
            with pytest.raises(RobotEvidenceError, match="reset is required"):
                operation()
    finally:
        backend.close()
