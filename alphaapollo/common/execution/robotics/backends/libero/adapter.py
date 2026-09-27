# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Bind tasks and adapt benchmark reset/step results to the RobotBackend contract."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from contextvars import copy_context
from functools import partial
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.libero import control, recording, runtime
from alphaapollo.common.execution.robotics.backends.libero import observation as observations
from alphaapollo.common.execution.robotics.backends.libero.contracts import (
    BenchmarkFactory,
    BenchmarkSession,
    require_benchmark_contract,
)
from alphaapollo.common.execution.robotics.backends.libero.injected import InjectedBenchmark
from alphaapollo.common.execution.robotics.backends.libero.validation import (
    ACTION_DIM,
    ACTION_FORMAT,
    PROTOCOL,
    _Invalid,
    validate,
    validate_identity,
    validate_libero_task,
)
from alphaapollo.common.execution.robotics.backends.recording import (
    EpisodeRecorder,
    VideoSinkFactory,
    open_mp4_sink,
)
from alphaapollo.common.execution.robotics.evidence import recording_execution_metadata
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotActionCapabilities,
    RobotEpisodeStatus,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore


class LiberoConformanceError(RuntimeError):
    """The pinned harness and official LIBERO success oracle disagree."""

    def __init__(
        self,
        message: str,
        *,
        steps_used: int,
        official_done: bool,
        official_success: bool,
        observation: RobotObservation,
        info: Mapping[str, Any],
    ) -> None:
        super().__init__(message)
        self.steps_used = steps_used
        self.official_done = official_done
        self.official_success = official_success
        self.observation = observation
        self.info = dict(info)


def load(**options: Any) -> BenchmarkSession:
    from alphaapollo.common.execution.robotics.backends.libero.protocol import Benchmark

    return Benchmark(**options)


def _success(environment: Any) -> bool:
    """Read the official task oracle without treating a horizon as success."""

    for candidate in (environment, getattr(environment, "env", None)):
        oracle = getattr(candidate, "check_success", None)
        if callable(oracle):
            return bool(oracle())
    raise RobotEvidenceError(
        "LIBERO native environment exposes no check_success oracle; refusing to score"
    )


class LiberoBackend(harness.Session):
    """Own the LIBERO/Pro task binding and simulator operations.

    Session owns the executor, lock, benchmark handle and episode status.
    This adapter owns the native handle, task stream, metadata and recorder.
    The composed Observation owns encoders and geometry caches; control
    functions receive the environment and measured observation explicitly.
    validation owns prepared-task checks; control owns action validation;
    recording projects measured steps to traces/video; injected owns diagnostic
    environments.
    """

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore | None = None,
        factory: BenchmarkFactory | None = None,
        environment_version: str | None = None,
        asset_root: str | os.PathLike[str] | None = None,
        camera_height: int = 256,
        camera_width: int = 256,
        enable_depth: bool = False,
        record_dir: str | os.PathLike[str] | None = None,
        record_fps: int = 20,
        native_horizon: int | None = None,
        suite_loader: Callable[..., Any] | None = None,
        env_factory: Callable[..., Any] | None = None,
        image_encoder: observations.ImageEncoder = observations._encode_png,
        depth_converter: observations.DepthConverter = observations._default_depth_converter,
        video_sink_factory: VideoSinkFactory = open_mp4_sink,
        clock: observations.Clock = observations._utc_now,
    ) -> None:
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore")
        for name, operation in (
            ("image_encoder", image_encoder),
            ("depth_converter", depth_converter),
            ("video_sink_factory", video_sink_factory),
            ("clock", clock),
        ):
            if not callable(operation):
                raise TypeError(f"{name} must be callable")
        for name, size in (("camera_height", camera_height), ("camera_width", camera_width)):
            if isinstance(size, bool) or not isinstance(size, int) or size < 1:
                raise ValueError(f"LIBERO {name} must be a positive integer")
        if camera_height != camera_width:
            raise ValueError("LIBERO official render requires square cameras")
        if factory is None and suite_loader is None and camera_height != 256:
            raise ValueError("the official LIBERO harness render size is 256x256")
        if not isinstance(enable_depth, bool):
            raise TypeError("enable_depth must be a bool")
        if environment_version is not None and (
            not isinstance(environment_version, str) or not environment_version.strip()
        ):
            raise ValueError("LIBERO environment_version must be a nonempty string")
        if native_horizon is not None and (
            isinstance(native_horizon, bool)
            or not isinstance(native_horizon, int)
            or native_horizon < 1
        ):
            raise ValueError("native_horizon must be a positive integer")
        configured_assets = asset_root or os.environ.get("ALPHAAPOLLO_LIBEROPRO_ASSETS")
        resolved_assets = (
            None if configured_assets is None else Path(configured_assets).expanduser().resolve()
        )
        if resolved_assets is not None and not resolved_assets.is_dir():
            raise ValueError(f"LIBERO asset_root is not a directory: {resolved_assets}")
        if (suite_loader is None) != (env_factory is None):
            raise ValueError("suite_loader and env_factory must be injected together")
        if suite_loader is not None:
            if factory is not None:
                raise ValueError("factory cannot be combined with suite_loader/env_factory")
            if not callable(suite_loader) or not callable(env_factory):
                raise TypeError("suite_loader and env_factory must be callable")

            factory = partial(
                InjectedBenchmark,
                suite_loader=suite_loader,
                env_factory=env_factory,
                camera_height=camera_height,
                camera_width=camera_width,
            )
        super().__init__(factory=factory or load)
        self._benchmark: BenchmarkSession | None = None
        self._verified = factory is None
        self._version = environment_version
        self._asset_root = resolved_assets
        self._native_horizon = native_horizon
        self._observations = observations.Observation(
            artifact_store=artifact_store,
            enable_depth=enable_depth,
            image_encoder=image_encoder,
            depth_converter=depth_converter,
            clock=clock,
        )
        self._recorder = (
            None
            if record_dir is None
            else EpisodeRecorder(
                record_dir,
                fps=record_fps,
                video_sink_factory=video_sink_factory,
                clock=clock,
            )
        )
        self._native = None
        self._native_metadata: dict[str, Any] = {}
        self._task: RobotTask | None = None
        self._stream: tuple[Any, ...] | None = None
        self._owner: int | None = None
        self._horizon = 0

    def status(self) -> RobotEpisodeStatus:
        """Return lifecycle evidence even when a failed step invalidated the env.

        A simulator action can complete before observation or conformance
        validation fails.  The environment is then unusable, but the consumed
        step remains audit evidence and must stay readable by the controller.
        """

        with self._lock:
            self._open()
            return self._state

    def _reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        self._owner = threading.get_ident()
        self._observation = None
        self._unknown = True
        self._state = RobotEpisodeStatus(False, False, None, None, 0)
        try:
            if self._recorder is not None and self._recorder.active:
                self._recorder.finish(reason="superseded_by_reset")
            validate(task)
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            if self._version is not None and self._version != task.environment_version:
                raise _Invalid("LIBERO environment_version disagrees with the prepared task")
            metadata = task.backend_metadata
            runtime_provenance = (
                runtime.verify(task, asset_root=self._asset_root)
                if self._verified
                else {
                    "benchmark": task.benchmark,
                    "revision": metadata["source_revision"],
                    "injected_runtime": True,
                }
            )
            stream = (
                task.benchmark,
                metadata["suite"],
                context.simulator_seed,
                task.environment_version,
            )
            benchmark_reused = self._benchmark is not None and stream == self._stream
            environment_reused = (
                benchmark_reused and self._benchmark.current_task_id() == metadata["task_index"]
            )
            if not benchmark_reused:
                self._dispose()
                if context.initial_state_index != 0:
                    raise _Invalid(
                        "LIBERO task streams must restart from rollout zero after disposal"
                    )
                factory_options = {
                    "benchmark": task.benchmark,
                    "suite": metadata["suite"],
                    "seed": context.simulator_seed,
                }
                if self._native_horizon is not None:
                    factory_options["max_steps"] = self._native_horizon
                self._benchmark = self._factory(
                    **factory_options,
                )
                require_benchmark_contract(self._benchmark)
                self._stream = stream
            benchmark = self._benchmark
            assert benchmark is not None
            identity = benchmark.task_identity(metadata["task_index"])
            validate_identity(task, identity)
            available = benchmark.initial_states_available(metadata["task_index"])
            if available != metadata["initial_state_count"]:
                raise _Invalid(
                    "LIBERO prepared initial_state_count disagrees with the official runtime"
                )
            if context.initial_state_index >= available:
                raise _Invalid("LIBERO reset selected an unavailable initial state")
            match = next(
                item
                for item in benchmark.get_tasks()
                if item.get("task_id") == metadata["task_index"]
            )
            asyncio.run(
                benchmark.start_episode({**match, "episode_idx": context.initial_state_index})
            )
            self._horizon = benchmark.horizon()
            expected_horizon = self._native_horizon or runtime.horizon(metadata["suite"])
            if self._horizon != expected_horizon:
                raise RobotProtocolError("LIBERO harness horizon disagrees with its safety ceiling")
            self._native = benchmark.native_env()
            if _success(self._native):
                raise RobotProtocolError(
                    "LIBERO initial state is already successful; refusing to score it"
                )
            self._task = task
            reset_context = context.to_dict()
            seed_lifecycle = {
                "simulator_seed_applied": not environment_reused,
                "environment_reused": environment_reused,
                "seed_scope": "task_environment",
            }
            environment = {
                "recording": {
                    "supported": True,
                    "status": "requested" if self._recorder is not None else "not_requested",
                },
                "backend": "harness",
                "runtime": "harness",
                "benchmark": task.benchmark,
                "protocol": PROTOCOL,
                "action_format": ACTION_FORMAT,
                "task_id": task.task_id,
                "environment_version": task.environment_version,
                "backend_metadata": task.to_dict()["backend_metadata"],
                "reset_context": reset_context,
                "seed_lifecycle": seed_lifecycle,
                "harness_revision": harness.REVISION if self._verified else None,
                "diagnostic_only": not self._verified,
                "assets_verified": self._verified,
                "image_orientation": observations.IMAGE_ORIENTATION,
                "seed_scope": "task_environment",
                "settling_owner": "evaluator",
                "benchmark_settling_steps": 0,
                "success_rule": "first_success",
                "horizon": self._horizon,
                "gripper_rule": "harness_discretized_pm1_zero_neutral",
                "control_mode": "delta",
            }
            if "registry_language" in identity:
                environment["registry_language"] = identity["registry_language"]
                environment["instruction_source"] = "verified_published_bddl"
            self._native_metadata = environment
            raw = benchmark.result().obs
            self._observation = self._observations.convert(
                raw,
                task=task,
                environment=self._native,
                environment_metadata=self._native_metadata,
                steps_used=0,
                after_step=False,
            )
            self._unknown = False
            if self._recorder is not None:
                self._recorder.start(
                    {
                        "episode_id": context.episode_id,
                        **recording_execution_metadata(),
                        "task_id": task.task_id,
                        "instruction": task.instruction,
                        "environment": environment,
                    }
                )
                recording.record_step(
                    self._recorder, raw, status=self._state, action=None, reward=None
                )
            return RobotResetResult(
                observation=self._observation,
                info={
                    "environment": environment,
                    "reset_context": reset_context,
                    "seed_lifecycle": seed_lifecycle,
                    "initial_states_available": available,
                    "initial_success": False,
                    "runtime_provenance": runtime_provenance,
                },
            )
        except BaseException as exc:
            if self._recorder is not None:
                self._recorder.abort(reason="reset_failed", error=exc)
            self._abort()
            raise

    def execute(self, action: RobotAction) -> RobotTransition:
        with self._lock:
            self._active("execute")
            if self._state.done:
                raise RobotProtocolError("cannot execute after the LIBERO episode is terminal")
            if not isinstance(action, RobotAction):
                raise TypeError("action must be a RobotAction")
            if action.kind == "eef_pose":
                return self._executor.submit(
                    copy_context().run, self._execute_pose, action
                ).result()
            values = control.action_values(action)
            return self._executor.submit(copy_context().run, self._step, values).result()

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int):
        with self._lock:
            self._active("back_project")
            assert self._observation is not None
            return self._observations.back_project(
                camera=camera,
                pixel_x=pixel_x,
                pixel_y=pixel_y,
                steps_used=self._state.episode_steps_used,
                observation_timestamp=self._observation.timestamp,
            )

    def action_capabilities(self) -> RobotActionCapabilities:
        """Read reset-scoped controller facts on the simulator owner thread."""
        with self._lock:
            self._open()
            return self._executor.submit(self._action_capabilities).result()

    def _action_capabilities(self) -> RobotActionCapabilities:
        self._active("action_capabilities")
        return control.action_capabilities(self._native)

    def preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        with self._lock:
            self._open()
            return self._executor.submit(self._preview_actions, actions).result()

    def _preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        self._active("preview_actions")
        if self._state.done:
            raise RobotProtocolError("cannot preview actions after the LIBERO episode is terminal")
        if (
            isinstance(actions, (str, bytes))
            or not isinstance(actions, Sequence)
            or not 1 <= len(actions) <= 50
            or any(not isinstance(action, RobotAction) for action in actions)
        ):
            raise ValueError("preview_actions requires 1..50 RobotAction values")
        assert self._observation is not None
        return control.preview_actions(
            [control.action_values(action) for action in actions],
            environment=self._native,
            observation=self._observation,
        )

    def _execute_pose(self, action: RobotAction) -> RobotTransition:
        try:
            assert self._observation is not None
            values = control.pose_action_values(
                action, environment=self._native, observation=self._observation
            )
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise _Invalid(str(exc)) from exc
        return self._step(values)

    def _step(self, values: tuple[float, ...]) -> RobotTransition:
        try:
            result = self._benchmark.execute_action({"actions": list(values)})
            steps = self._state.episode_steps_used + 1
            self._state = RobotEpisodeStatus(False, False, None, None, steps)
            success = _success(self._native)
            assert self._task is not None
            observation = self._observations.convert(
                result.obs,
                task=self._task,
                environment=self._native,
                environment_metadata=self._native_metadata,
                steps_used=steps,
                after_step=True,
            )
            reported_success = bool(result.info.get("success"))
            if reported_success != success:
                raise LiberoConformanceError(
                    "LIBERO harness success signal disagrees with the native task oracle",
                    steps_used=steps,
                    official_done=reported_success,
                    official_success=success,
                    observation=observation,
                    info=result.info,
                )
            done = success or steps >= self._horizon
            if self._benchmark.steps() != steps or bool(result.done) != done:
                raise RobotProtocolError("LIBERO harness step count or horizon disagrees")
            decided = success if done else None
            reason = "task_success" if success else "native_horizon" if done else None
            transition = RobotTransition(
                observation=observation,
                steps_used=steps,
                terminated=done and success,
                truncated=done and not success,
                success=decided,
                termination_reason=reason,
                info={
                    "reward": observations.json_value(result.reward, path="$.reward"),
                    "requested_action": list(values),
                    "action_format": ACTION_FORMAT,
                },
            )
            self._state = RobotEpisodeStatus(
                transition.terminated,
                transition.truncated,
                decided,
                reason,
                steps,
            )
            self._observation = observation
            recording.record_step_safely(
                self._recorder,
                result.obs,
                status=self._state,
                action=values,
                reward=float(result.reward),
            )
            if done and self._recorder is not None:
                try:
                    self._recorder.finish(reason=reason or "terminal")
                except Exception:
                    # The simulator transition is authoritative. EpisodeRecorder
                    # already wrote the video failure into its summary.
                    pass
            return transition
        except BaseException as exc:
            self._unknown = True
            self._observation = None
            if self._recorder is not None:
                self._recorder.abort(reason="step_failed", error=exc)
            self._abort()
            raise

    def _dispose(self) -> None:
        try:
            super()._dispose()
        finally:
            self._stream = None
            self._native = None
            self._native_metadata = {}
            self._task = None
            self._horizon = 0
            self._observations.clear()

    def close(self) -> None:
        if threading.get_ident() != self._owner:
            with self._lock:
                if self._closed:
                    return
                try:
                    if self._recorder is not None:
                        self._recorder.finish(reason="backend_closed")
                finally:
                    super().close()
            return
        # The caller may already hold ``_lock`` while the owner-thread work is
        # in flight. Acquiring it here would deadlock the single-worker executor.
        if self._closed:
            return
        self._closed = True
        self._observation = None
        try:
            if self._recorder is not None:
                self._recorder.finish(reason="backend_closed")
            self._dispose()
        finally:
            self._executor.shutdown(wait=False)


__all__ = [
    "ACTION_DIM",
    "ACTION_FORMAT",
    "PROTOCOL",
    "LiberoBackend",
    "LiberoConformanceError",
    "load",
    "validate",
    "validate_libero_task",
]
