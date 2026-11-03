# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Bind VLABench tasks and translate harness results to RobotBackend records."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import copy_context
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder
from alphaapollo.common.execution.robotics.backends.vlabench import observation, recording, runtime
from alphaapollo.common.execution.robotics.backends.vlabench.contracts import (
    ACTION_LAYOUT,
    ENVIRONMENT_VERSION,
    BenchmarkSession,
    action_values,
    validate_vlabench_task,
)
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotActionCapabilities,
    RobotEpisodeStatus,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore


def load() -> BenchmarkSession:
    from alphaapollo.common.execution.robotics.backends.vlabench.protocol import Benchmark

    return Benchmark()


class VLABenchBackend(harness.Session):
    """Session owns synchronization; protocol owns simulation; adapter owns binding."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        factory: Callable[[], BenchmarkSession] | None = None,
        episode_loader: Callable[[RobotTask, int], dict[str, Any]] = runtime.episode,
        environment_version: str = ENVIRONMENT_VERSION,
        camera_height: int = 480,
        camera_width: int = 480,
        record_dir: str | Path | None = None,
        record_fps: int = 10,
    ) -> None:
        if not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore")
        if environment_version != ENVIRONMENT_VERSION or (camera_height, camera_width) != (
            480,
            480,
        ):
            raise ValueError("VLABench requires its pinned runtime and 480x480 cameras")
        super().__init__(factory=factory or load)
        self._benchmark: BenchmarkSession | None = None
        self._store = artifact_store
        self._episode_loader = episode_loader
        self._verified = factory is None and episode_loader is runtime.episode
        self._recorder = None if record_dir is None else EpisodeRecorder(record_dir, fps=record_fps)

    def action_capabilities(self) -> RobotActionCapabilities:
        with self._lock:
            self._active("action_capabilities")
            return RobotActionCapabilities(native_layout=ACTION_LAYOUT)

    def status(self) -> RobotEpisodeStatus:
        with self._lock:
            self._open()
            return self._state

    def _reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        self._observation = None
        self._unknown = True
        self._state = RobotEpisodeStatus(False, False, None, None, 0)
        try:
            self._dispose()
            validate_vlabench_task(task)
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            native_task = self._episode_loader(task, context.initial_state_index)
            self._benchmark = self._factory()
            asyncio.run(self._benchmark.start_episode(native_task))
            result = self._benchmark.result()
            self._observation = observation.convert(result.obs, store=self._store, steps=0)
            info = {
                "adapter": "harness",
                "harness_revision": harness.REVISION if self._verified else None,
                "diagnostic_only": True,
                "assets_verified": False,
                "injected_runtime": not self._verified,
                "reset_context": context.to_dict(),
                "backend_metadata": task.to_dict()["backend_metadata"],
                "seed_lifecycle": {
                    "seed_scope": "episode",
                    "simulator_seed_applied": False,
                    "environment_reused": False,
                },
                "seed_note": "official track configs; no per-episode reseeding",
                "settling_owner": "benchmark",
                "required_settling_steps": 0,
                "native_reset_calls": 2,
                "reset_wait_step": 10,
                "horizon": native_task["horizon"],
                "success_rule": "native_timestep_last",
            }
            if self._recorder is not None:
                self._recorder.start(
                    {"episode_id": context.episode_id, "task_id": task.task_id, **info}
                )
                recording.record_step(self._recorder, result.obs, self._state)
            self._unknown = False
            return RobotResetResult(self._observation, info)
        except BaseException as exc:
            self._observation = None
            try:
                if self._recorder is not None:
                    self._recorder.abort(reason="reset_failed", error=exc)
            finally:
                self._abort()
            raise

    def execute(self, action: RobotAction) -> RobotTransition:
        with self._lock:
            self._active("execute")
            if self._state.done:
                raise RobotProtocolError("cannot execute after the VLABench episode is terminal")
            values = action_values(action)
            return self._executor.submit(copy_context().run, self._step, values).result()

    def _step(self, values: tuple[float, ...]) -> RobotTransition:
        try:
            result = self._benchmark.step({"actions": list(values)})
            steps = self._state.episode_steps_used + 1
            if result.info["steps"] != steps:
                raise RobotProtocolError("VLABench harness step count disagrees")
            success = bool(result.info["success"]) if result.done else None
            self._state = RobotEpisodeStatus(
                bool(success),
                result.done and not success,
                success,
                result.info.get("termination_reason"),
                steps,
            )
            self._observation = observation.convert(result.obs, store=self._store, steps=steps)
            recording.record_step_safely(self._recorder, result.obs, self._state, values)
            return RobotTransition(
                self._observation,
                steps,
                self._state.terminated,
                self._state.truncated,
                success,
                self._state.termination_reason,
                {
                    "reward": result.reward,
                    "official_last": result.info["official_last"],
                    "official_metrics": dict(result.info["official_metrics"]),
                    "requested_action": list(values),
                },
            )
        except BaseException as exc:
            self._unknown = True
            self._observation = None
            # A successful physics step can precede an observation failure.
            # Preserve consumed work, while rejecting further use until reset.
            if self._benchmark is not None:
                self._state = RobotEpisodeStatus(
                    False, False, None, None, self._benchmark.steps_used()
                )
            try:
                if self._recorder is not None:
                    self._recorder.abort(reason="step_failed", error=exc)
            finally:
                self._abort()
            raise

    def _dispose(self) -> None:
        try:
            if self._recorder is not None:
                self._recorder.finish(reason="backend_closed")
        finally:
            super()._dispose()
