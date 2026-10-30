# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""RobotBackend for the shared official OpenPI RoboCasa benchmark."""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder, open_mp4_sink
from alphaapollo.common.execution.robotics.backends.robocasa import observation as observations
from alphaapollo.common.execution.robotics.backends.robocasa import runtime
from alphaapollo.common.execution.robotics.backends.robocasa.control import Control
from alphaapollo.common.execution.robotics.backends.robocasa.runtime import (
    ROBOSUITE_REVISION,
)
from alphaapollo.common.execution.robotics.evidence import recording_execution_metadata
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore

# The runtime's protocol error preserves direct-backend ``ValueError`` catches.
_Invalid = runtime._RoboCasaProtocolValueError

PROTOCOL = "openpi"
ACTION_FORMAT = "robocasa365_12d"
_SUITES = frozenset({"atomic_seen", "composite_seen", "composite_unseen"})


def validate(task: RobotTask) -> None:
    """Reject obsolete fixed scenes before any simulator resource is acquired."""
    if not isinstance(task, RobotTask):
        raise TypeError("task must be a RobotTask")
    metadata = task.backend_metadata
    if task.benchmark != "robocasa" or metadata.get("protocol") != PROTOCOL:
        raise _Invalid(
            "RoboCasa requires protocol='openpi'; regenerate the prepared dataset "
            "with prepare_robocasa. Legacy fixed-scene rows are no longer supported."
        )
    if {"layout_id", "style_id", "obj_instance_split"} & metadata.keys():
        raise _Invalid("RoboCasa OpenPI samples scenes; regenerate legacy fixed-scene rows")
    source_revision = metadata.get("source_revision")
    if source_revision not in runtime.SUPPORTED_ROBOCASA_REVISIONS:
        raise _Invalid("RoboCasa source_revision must equal a supported pinned revision")
    for field, revision in (
        ("source_revision", source_revision),
        ("robosuite_revision", ROBOSUITE_REVISION),
    ):
        if metadata.get(field) != revision:
            raise _Invalid(f"RoboCasa {field} must equal the pinned revision {revision}")
    version = f"robocasa-{metadata['source_revision']}+robosuite-{ROBOSUITE_REVISION}"
    if task.environment_version != version:
        raise _Invalid(f"RoboCasa environment_version must equal {version!r}")
    if metadata.get("action_format") != ACTION_FORMAT:
        raise _Invalid(f"RoboCasa requires action_format={ACTION_FORMAT!r}")
    if metadata.get("suite") not in _SUITES:
        raise _Invalid("RoboCasa requires an official target50 suite")
    if metadata.get("split") not in {"pretrain", "target"}:
        raise _Invalid("RoboCasa split must be pretrain or target")
    name = metadata.get("task_name")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise _Invalid("RoboCasa task_name must be a nonempty canonical name")
    horizon = metadata.get("max_episode_steps")
    extra = metadata.get("extra_episode_steps", 0)
    if type(extra) is not int or extra < 0:
        raise _Invalid("RoboCasa extra_episode_steps must be a nonnegative integer")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise _Invalid("RoboCasa max_episode_steps must be a positive integer")
    interval = metadata.get("success_check_interval", 1)
    if type(interval) is not int or interval != 1:
        raise _Invalid("RoboCasa OpenPI requires success_check_interval=1")


def validate_robocasa_task(task: RobotTask) -> None:
    validate(task)


def load(**options: Any) -> Any:
    # Benchmark verifies its upstream class when this optional module loads.
    from alphaapollo.common.execution.robotics.backends.robocasa.protocol import Benchmark

    return Benchmark(**options)


class RoboCasaBackend(Control, observations.Observation, harness.Session):
    """Diagnostic RobotBackend driven by the actual upstream benchmark.

    State ownership across the MRO (one owner per field):

    - ``harness.Session`` owns the episode lifecycle: the executor thread,
      the lock, the benchmark handle, the current observation and the
      episode status (including the ``_unknown`` abort flag).
    - ``Observation`` owns the per-episode conversion caches (camera
      metadata and depth maps, refreshed through its own methods) and the
      injected encoders (store, image encoder, depth converter, clock).
    - The backend class itself owns the stream identity (suite, seed,
      version), the horizon mirror, the verified flag, the native
      environment handle and episode metadata (``_native``,
      ``_native_metadata``, ``_task``, ``_owner``, ``_size``,
      ``_enable_depth``).
    - ``Control`` owns no state: it derives pose actions from the current
      observation and the live controller and delegates stepping back to
      the adapter.
    """

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore | None = None,
        factory: Callable[..., Any] | None = None,
        environment_version: str | None = None,
        camera_height: int | None = None,
        camera_width: int | None = None,
        enable_depth: bool = False,
        record_dir: str | None = None,
        record_fps: int = 20,
        video_sink_factory=open_mp4_sink,
        image_encoder: observations.ImageEncoder = observations._encode_png,
        depth_converter: observations.DepthConverter = observations._default_depth_converter,
        clock: observations.Clock = observations._utc_now,
    ) -> None:
        if not isinstance(enable_depth, bool):
            raise TypeError("enable_depth must be a bool")
        for name, operation in (
            ("image_encoder", image_encoder),
            ("depth_converter", depth_converter),
            ("clock", clock),
        ):
            if not callable(operation):
                raise TypeError(f"{name} must be callable")
        if (camera_height is None) != (camera_width is None):
            raise ValueError("RoboCasa camera_height and camera_width must be provided together")
        for size in (camera_height, camera_width):
            if size is not None and (
                isinstance(size, bool) or not isinstance(size, int) or size < 1
            ):
                raise ValueError("RoboCasa camera dimensions must be positive integers")
        if environment_version is not None and (
            not isinstance(environment_version, str) or not environment_version.strip()
        ):
            raise ValueError("RoboCasa environment_version must be a nonempty string")
        if camera_height != camera_width:
            raise ValueError("RoboCasa official Gym requires square cameras")
        recorder = (
            None
            if record_dir is None
            else EpisodeRecorder(
                record_dir, fps=record_fps, video_sink_factory=video_sink_factory, clock=clock
            )
        )
        super().__init__(factory=factory or load)
        self._verified = factory is None
        self._version = environment_version
        self._size = camera_height or 256
        self._horizon = 0
        self._artifact_store = artifact_store
        self._enable_depth = enable_depth
        self._image_encoder, self._depth_converter, self._clock = (
            image_encoder,
            depth_converter,
            clock,
        )
        self._native = None
        self._native_metadata = None
        self._task = None
        self._cameras, self._depth_maps = {}, {}
        self._stream = None
        self._owner = None
        self._recorder = recorder

    def _reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        self._owner = threading.get_ident()
        self._observation = None
        self._unknown = True
        self._state = RobotEpisodeStatus(
            terminated=False,
            truncated=False,
            success=None,
            termination_reason=None,
            episode_steps_used=0,
        )
        try:
            if self._recorder is not None and self._recorder.active:
                self._recorder.finish(reason="superseded_by_reset")
            validate(task)
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            if self._version is not None and self._version != task.environment_version:
                raise _Invalid("RoboCasa environment_version disagrees with the prepared task")
            metadata = task.backend_metadata
            stream = (
                metadata["split"],
                context.simulator_seed,
                task.environment_version,
            )
            benchmark_reused = self._benchmark is not None and stream == self._stream
            environment_reused = (
                benchmark_reused and self._benchmark.current_task() == metadata["task_name"]
            )
            if not benchmark_reused:
                self._dispose()
                if context.initial_state_index != 0:
                    raise _Invalid(
                        "RoboCasa rollout index must start at zero for a new task stream; "
                        "after a failed episode, replay the task from rollout zero"
                    )
                if self._verified:
                    runtime.verify(task)
                self._benchmark = self._factory(
                    tasks=None,
                    camera_size=self._size,
                    split=metadata["split"],
                    seed=context.simulator_seed,
                    enable_depth=self._enable_depth,
                )
                self._stream = stream
            benchmark = self._benchmark
            matches = [
                item
                for item in benchmark.get_tasks()
                if item.get("name") == metadata["task_name"]
                and item.get("suite") == metadata["suite"]
            ]
            if len(matches) != 1:
                raise _Invalid("RoboCasa task is absent from its declared upstream target50 suite")
            asyncio.run(
                benchmark.start_episode(
                    {
                        **matches[0],
                        "episode_idx": context.initial_state_index,
                        "extra_episode_steps": metadata.get("extra_episode_steps", 0),
                    }
                )
            )
            self._horizon = benchmark.horizon()
            if self._horizon != metadata["max_episode_steps"]:
                detail = (
                    "the pinned vla-evaluation-harness runner reported a zero horizon at "
                    f"{harness.REVISION}; the protocol seam changed"
                    if self._horizon == 0
                    else "RoboCasa registry horizon disagrees with prepared max_episode_steps"
                )
                raise _Invalid(detail)
            self._native = benchmark.native_env()
            self._task = task
            environment = self._environment_evidence(
                task, context, environment_reused=environment_reused
            )
            self._native_metadata = environment
            self._observation = self._convert(
                benchmark.result().obs, after_step=False, steps_used=0
            )
            self._unknown = False
            if self._recorder is not None:
                self._recorder.start(
                    {
                        "episode_id": context.episode_id,
                        "task_id": task.task_id,
                        **recording_execution_metadata(),
                        "environment": environment,
                    }
                )
                self._record_step(benchmark.result().obs, None, None)
            return RobotResetResult(
                self._observation,
                {
                    "environment": environment,
                    "reset_context": context.to_dict(),
                    "seed_lifecycle": environment["seed_lifecycle"],
                },
            )
        except BaseException as exc:
            if self._recorder is not None:
                self._recorder.abort(reason="reset_failed", error=exc)
            self._abort()
            raise

    def _environment_evidence(
        self, task: RobotTask, context: EpisodeResetContext, *, environment_reused: bool
    ) -> dict[str, Any]:
        return {
            "recording": {
                "supported": True,
                "status": "requested" if self._recorder is not None else "not_requested",
            },
            "backend": "harness",
            "runtime": "harness",
            "benchmark": "robocasa",
            "protocol": PROTOCOL,
            "action_format": ACTION_FORMAT,
            "task_id": task.task_id,
            "environment_version": task.environment_version,
            "backend_metadata": task.to_dict()["backend_metadata"],
            "reset_context": context.to_dict(),
            "harness_revision": harness.REVISION if self._verified else None,
            "diagnostic_only": True,
            "assets_verified": False,
            "geometry": self._enable_depth,
            "image_orientation": "upright",
            "seed_scope": "task_environment",
            "seed_lifecycle": {
                "simulator_seed_applied": not environment_reused,
                "environment_reused": environment_reused,
                "seed_scope": "task_environment",
            },
            "settling_owner": "benchmark",
            "required_settling_steps": 0,
            "success_rule": "first_success",
            "success_check_interval": 1,
            "horizon": self._horizon,
            "gripper_rule": "wrapper_close_01",
            "control_mode": "wrapper_01",
        }

    def _dispose(self):
        try:
            try:
                if self._recorder is not None:
                    self._recorder.finish(reason="backend_closed")
            finally:
                super()._dispose()
        finally:
            self._stream = None
            self._native = None
            self._native_metadata = None
            self._task = None
            self._horizon = 0
            self._cameras, self._depth_maps = {}, {}

    def close(self):
        """Close from any thread; from the owner thread, dispose inline.

        ``Session.close`` submits ``_dispose`` to the executor and blocks on
        its result, which would deadlock on the thread that owns the
        simulator. The owner-thread path therefore disposes directly and
        shuts the executor down without waiting for itself. No current code
        path closes from the owner thread; the branch pins the semantics for
        future in-step cleanup callbacks.
        """
        if threading.get_ident() != self._owner:
            return super().close()
        if self._closed:
            return
        self._closed = True
        self._observation = None
        try:
            self._dispose()
        finally:
            self._executor.shutdown(wait=False)

    def back_project(self, *, camera, pixel_x, pixel_y):
        with self._lock:
            return super().back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)

    def execute(self, action: RobotAction) -> RobotTransition:
        with self._lock:
            self._active("execute")
            if self._state.done:
                raise RobotProtocolError("cannot execute after the RoboCasa episode is terminal")
            if not isinstance(action, RobotAction):
                raise TypeError("action must be a RobotAction")
            if action.kind == "eef_pose":
                return self._executor.submit(self._execute_pose, action).result()
            if action.kind == "body_command":
                return self._executor.submit(self._execute_body, action).result()
            values = self._action_values(action)
            return self._executor.submit(self._step, values).result()

    def _execute_pose(self, action: RobotAction) -> RobotTransition:
        try:
            values = self._pose_action_values(action)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise _Invalid(str(exc)) from exc
        return self._step(values)

    def _execute_body(self, action: RobotAction) -> RobotTransition:
        try:
            values = self._body_action_values(action)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise _Invalid(str(exc)) from exc
        return self._step(values)

    @staticmethod
    def _action_values(action: RobotAction) -> tuple[float, ...]:
        values = action.arguments.get("values")
        if action.kind != "continuous" or (
            isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or len(values) != 12
        ):
            raise _Invalid("RoboCasa harness requires a continuous 12-D wrapper action")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in values
        ):
            raise _Invalid("RoboCasa action values must be finite numbers")
        return tuple(float(v) for v in values)

    def _step(self, values: tuple[float, ...]) -> RobotTransition:
        try:
            benchmark = self._benchmark
            result = benchmark.execute_action({"actions": list(values)})
            steps = self._state.episode_steps_used + 1
            done = bool(result.done)
            if benchmark.steps() != steps or done != (
                bool(result.info["success"]) or steps >= self._horizon
            ):
                raise RobotProtocolError("RoboCasa harness step count or horizon disagrees")
            succeeded = bool(result.info["success"]) if done else None
            reason = "task_success" if succeeded else "native_horizon" if done else None
            observation = self._convert(result.obs, after_step=True, steps_used=steps)
            transition = RobotTransition(
                observation=observation,
                steps_used=steps,
                terminated=done and bool(succeeded),
                truncated=done and not succeeded,
                success=succeeded,
                termination_reason=reason,
                info={
                    "reward": observations.json_value(result.reward, path="$.reward"),
                    "requested_action": list(values),
                    "action_format": ACTION_FORMAT,
                },
            )
            self._state = RobotEpisodeStatus(
                terminated=transition.terminated,
                truncated=transition.truncated,
                success=succeeded,
                termination_reason=reason,
                episode_steps_used=steps,
            )
            self._observation = observation
            if self._recorder is not None and self._recorder.active:
                try:
                    self._record_step(result.obs, values, result.reward)
                    if done:
                        self._recorder.finish(reason=reason)
                except Exception as exc:
                    self._recorder.abort(reason="recording_failed", error=exc)
            return transition
        except BaseException:
            self._unknown = True
            self._observation = None
            self._abort()
            raise

    def _record_step(self, raw, values, reward):
        self._recorder.record_step(
            step=self._state.episode_steps_used,
            action=values,
            reward=reward,
            terminated=self._state.terminated,
            truncated=self._state.truncated,
            success=self._state.success,
            frame=raw.get("video.robot0_agentview_left"),
        )

    def _convert(self, raw: Any, *, after_step: bool, steps_used: int) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise RobotProtocolError("RoboCasa wrapper observation must be a mapping")
        projected, instruction = observations.project(raw)
        projected.update(self._body_proprioception())
        self._refresh_cameras(self._native, projected)
        convert = self._convert_observation_after_step if after_step else self._convert_observation
        observation = convert(
            projected,
            task=self._task,
            cameras=self._cameras,
            environment=self._native,
            environment_metadata=self._native_metadata,
        )
        payload = observation.to_dict()
        return replace(
            observation,
            state={**payload["state"], "instruction": instruction},
            backend_metadata={
                **payload["backend_metadata"],
                "runtime": "harness",
                "steps_used": steps_used,
            },
        )


__all__ = ["RoboCasaBackend", "validate_robocasa_task"]
