"""LIBERO episode composition around the pinned upstream reset/step implementation."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path

from alphaapollo.common.execution.robotics._libero_initial_states import _INITIAL_STATE_LOAD_LOCK
from alphaapollo.common.execution.robotics.backends.harness import REVISION, Session
from alphaapollo.common.execution.robotics.backends.libero import observation as views
from alphaapollo.common.execution.robotics.backends.libero import runtime, tasks
from alphaapollo.common.execution.robotics.backends.recording import EpisodeRecorder, open_mp4_sink
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotResetResult,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore


class Episode(Session):
    """The simulator remains upstream-owned; AlphaApollo supplies optional features."""

    def __init__(
        self,
        *,
        factory,
        verified,
        artifact_store=None,
        camera_height=256,
        camera_width=256,
        environment_version=None,
        asset_root=None,
        enable_depth=False,
        record_dir=None,
        record_fps=20,
        seed_scope="episode",
        gripper_rule="sign",
        suite_loader=None,
        env_factory=None,
        image_encoder=views._encode_png,
        depth_converter=views._default_depth_converter,
        video_sink_factory=open_mp4_sink,
        clock=views._utc_now,
    ):
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore")
        self._camera_height = tasks._positive_int(camera_height, name="camera_height")
        self._camera_width = tasks._positive_int(camera_width, name="camera_width")
        if environment_version is not None:
            environment_version = tasks._nonempty_str(
                environment_version, name="environment_version"
            )
        if type(enable_depth) is not bool:
            raise TypeError("enable_depth must be a bool")
        if seed_scope not in {"episode", "task_environment"}:
            raise ValueError("seed_scope must be episode or task_environment")
        if gripper_rule not in {"sign", "continuous"}:
            raise ValueError("gripper_rule must be sign or continuous")
        if (suite_loader is None) != (env_factory is None):
            raise ValueError("suite_loader and env_factory must both be explicitly injected")
        for name, operation in (
            ("suite_loader", suite_loader),
            ("env_factory", env_factory),
            ("image_encoder", image_encoder),
            ("depth_converter", depth_converter),
            ("clock", clock),
        ):
            if operation is not None and not callable(operation):
                raise TypeError(f"{name} must be callable")
        self._asset_root = None if asset_root is None else Path(asset_root).expanduser().resolve()
        if self._asset_root is not None and not self._asset_root.is_dir():
            raise ValueError(f"LIBERO asset_root is not a directory: {asset_root}")
        self._environment_version = environment_version
        self._enable_depth = enable_depth
        self._seed_scope = seed_scope
        self._gripper_rule = gripper_rule
        self._construction = verified or suite_loader is not None
        self._runtime_checked = verified and suite_loader is None
        self._suite_loader = suite_loader
        self._env_factory = env_factory
        self._view = views.View(
            artifact_store,
            enabled=enable_depth,
            encoder=image_encoder,
            converter=depth_converter,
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
        self._key = None
        self._task = None
        self._runtime = None
        self._initial_states = None
        self._selected = None
        super().__init__(artifact_store=artifact_store, factory=factory)
        self._verified = verified

    @property
    def seed_scope(self):
        return self._seed_scope

    @property
    def gripper_rule(self):
        return self._gripper_rule

    @property
    def steps_used(self):
        return self._state.episode_steps_used

    def _assets(self, distribution, spec):
        if distribution.benchmark != "liberopro":
            return self._asset_root, None, None
        root = self._asset_root
        if root is None and not os.environ.get("LIBEROPRO_ASSET_ROOT"):
            package = runtime._import_distribution(distribution)
            bddl = Path(package.get_libero_path("bddl_files")).resolve()
            states = Path(package.get_libero_path("init_states")).resolve()
            if bddl.name != "bddl_files" or states != bddl.parent / "init_files":
                raise RobotProtocolError(
                    "LIBERO-Pro configured asset roots require explicit asset_root"
                )
            root = bddl.parent
        return tasks._resolve_pro_assets(distribution, root, spec)

    def _provenance(self, distribution, spec):
        if not self._runtime_checked:
            return None
        value = (
            runtime._preflight_official_liberopro_runtime()
            if distribution.benchmark == "liberopro"
            else runtime._preflight_official_libero_runtime()
        )
        if not isinstance(value, Mapping) or any(
            key not in value for key in ("benchmark", "revision")
        ):
            raise RobotEvidenceError(
                "official LIBERO runtime provenance is missing benchmark or revision"
            )
        if (
            value["benchmark"] != distribution.benchmark
            or value["revision"] != spec["source_revision"]
        ):
            raise RobotProtocolError(
                "prepared LIBERO source_revision does not match runtime provenance"
            )
        return dict(value)

    def _prepare(self, task, context, distribution, spec):
        self._runtime = self._provenance(distribution, spec)
        asset_root, bddl, states_path = self._assets(distribution, spec)
        loader = self._suite_loader or runtime._default_suite_loader
        suite = loader(spec["suite"], spec["task_order_index"])
        descriptor = suite.get_task(spec["task_index"])
        tasks._validate_suite_task(spec, descriptor, instruction=task.instruction, bddl_path=bddl)
        states = runtime._load_task_init_states(suite, spec["task_index"], asset_path=states_path)
        if context.initial_state_index >= len(states):
            raise tasks._LiberoProtocolValueError(
                f"LIBERO initial_state_index {context.initial_state_index} is out of range "
                f"for {len(states)} prepared initial states"
            )
        self._initial_states = len(states)
        self._benchmark._task_suite = runtime.InitialStates(suite, spec["task_index"], states)
        options = {"camera_height": self._camera_height, "camera_width": self._camera_width}
        if self._enable_depth:
            options["camera_depths"] = True
        if distribution.benchmark == "liberopro" and self._env_factory is None:
            options.update(asset_root=asset_root, asset_bddl_path=spec["asset_bddl_path"])
        environment = (self._env_factory or runtime._default_env_factory)(
            spec["problem_folder"],
            spec["bddl_file"],
            **options,
        )
        # Install before seed so an exceptional seed is released by upstream cleanup.
        self._benchmark._env = runtime.Simulator(environment, gripper_rule=self._gripper_rule)
        self._benchmark._current_task_id = spec["task_index"]
        seed = getattr(environment, "seed", None)
        if not callable(seed):
            raise RobotProtocolError("LIBERO env exposes no seed(seed) API")
        seed(context.simulator_seed)
        views._resolve_success_oracle(environment)
        return dict(
            name=task.instruction,
            suite=spec["suite"],
            task_id=spec["task_index"],
            task_obj=descriptor,
        )

    def _selection(self, task, spec, distribution):
        entries = [
            entry for entry in self._benchmark.get_tasks() if entry["task_id"] == spec["task_index"]
        ]
        if len(entries) != 1:
            raise RobotProtocolError("harness task index is missing or ambiguous")
        selected = dict(entries[0])
        if selected["suite"] != spec["suite"]:
            raise RobotProtocolError("harness suite disagrees with prepared task")
        _, bddl, _ = self._assets(distribution, spec)
        tasks._validate_suite_task(
            spec, selected["task_obj"], instruction=task.instruction, bddl_path=bddl
        )
        selected["name"] = task.instruction
        return selected

    def _reset(self, task, context):
        self._observation = None
        self._unknown = True
        self._view.clear()
        self._state = RobotEpisodeStatus(False, False, None, None, 0)
        try:
            if self._recorder is not None and self._recorder.active:
                self._recorder.finish(reason="superseded_by_reset")
            distribution, spec = tasks._task_spec(task)
            if not self._construction and spec["task_order_index"] != 0:
                raise RobotProtocolError("injected harness factory requires task_order_index=0")
            if task.benchmark != self.benchmark:
                raise RobotProtocolError(
                    f"{type(self).__name__} requires benchmark={self.benchmark!r}"
                )
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            if (
                self._environment_version is not None
                and task.environment_version.strip() != self._environment_version
            ):
                raise tasks._LiberoProtocolValueError("LIBERO environment_version mismatch")
            key = (tasks._task_environment_key(task, distribution, spec), context.simulator_seed)
            reused = (
                self._seed_scope == "task_environment"
                and self._benchmark is not None
                and self._key == key
            )
            if not reused:
                self._dispose()
                self._benchmark = self._factory(**self._options(task, context))
                if self._construction:
                    self._selected = self._prepare(task, context, distribution, spec)
                else:
                    # Scope upstream's torch.load compatibility patch to this call.
                    self._selected = self._loading(
                        lambda: self._selection(task, spec, distribution)
                    )
                self._key = key
            if (
                self._initial_states is not None
                and context.initial_state_index >= self._initial_states
            ):
                raise tasks._LiberoProtocolValueError("LIBERO initial_state_index is out of range")
            selected = dict(self._selected, episode_idx=context.initial_state_index)
            self._loading(lambda: asyncio.run(self._benchmark.start_episode(selected)))
            environment = self._benchmark._env
            if not isinstance(environment, runtime.Simulator):
                environment = runtime.Simulator(environment, gripper_rule=self._gripper_rule)
                self._benchmark._env = environment
            if bool(views._resolve_success_oracle(environment)()):
                raise RobotProtocolError("LIBERO initial state is already successful")
            if views._native_episode_done(environment):
                raise RobotProtocolError("LIBERO initial state is already native-terminal")
            lifecycle = dict(
                simulator_seed_applied=not reused,
                environment_reused=reused,
                seed_scope=self._seed_scope,
            )
            self._environment = {
                "backend": "harness",
                "benchmark": task.benchmark,
                "task_id": task.task_id,
                "environment_version": task.environment_version,
                "backend_metadata": task.to_dict()["backend_metadata"],
                "suite": spec["suite"],
                "task_order_index": spec["task_order_index"],
                "task_index": spec["task_index"],
                "task_name": spec["task_name"],
                "problem_folder": spec["problem_folder"],
                "bddl_file": spec["bddl_file"],
                "package_distribution": distribution.distribution,
                "import_root": distribution.import_root,
                "camera": {"height": self._camera_height, "width": self._camera_width},
                "reset_context": context.to_dict(),
                "seed_lifecycle": lifecycle,
                "image_orientation": "raw",
                "harness_revision": REVISION if self._verified else None,
                "simulator_verified": self._runtime is not None,
                "assets_verified": self._runtime is not None,
                "geometry": self._enable_depth,
                "seed_scope": self._seed_scope,
                "gripper_rule": self._gripper_rule,
                "settling_owner": "controller",
            }
            self._task = task
            raw = (
                environment.observation
                if environment.observation is not None
                else self._benchmark._last_result.obs
            )
            self._observation = self._convert(raw, 0, strict=True)
            if self._recorder is not None:
                self._recorder.start(
                    {
                        "episode_id": context.episode_id,
                        "task_id": task.task_id,
                        "instruction": task.instruction,
                        "environment": self._environment,
                    }
                )
                self._record(raw, None, None, strict=True)
            self._unknown = False
            return RobotResetResult(
                self._observation,
                {
                    "environment": self._environment,
                    "reset_context": context.to_dict(),
                    "seed_lifecycle": lifecycle,
                    "initial_success": False,
                    **(
                        {"initial_states_available": self._initial_states}
                        if self._initial_states is not None
                        else {}
                    ),
                    **({"runtime_provenance": self._runtime} if self._runtime is not None else {}),
                },
            )
        except BaseException as error:
            if self._recorder is not None:
                self._recorder.abort(reason="reset_failed", error=error)
            self._abort()
            raise

    def _loading(self, operation):
        if self._construction or not type(self._benchmark).__module__.startswith("vla_eval."):
            return operation()
        import torch

        with _INITIAL_STATE_LOAD_LOCK:
            original = torch.load
            try:
                return operation()
            finally:
                torch.load = original

    def execute(self, action):
        with self._lock:
            self._active()
            if self._state.done:
                raise RobotProtocolError("cannot execute after the episode is terminal")
            if not isinstance(action, RobotAction):
                raise TypeError("action must be a RobotAction")
            values = tasks._action_values(action)
            return self._executor.submit(self._step, values).result()

    def _step(self, values):
        environment = self._benchmark._env
        before = environment.completed
        previous = self._state.episode_steps_used
        environment.request = values
        try:
            asyncio.run(self._benchmark.apply_action({"actions": list(values)}))
            raw, reward, done, native_info = environment.result
            steps = previous + 1
            self._state = RobotEpisodeStatus(False, False, None, None, steps)
            reward_value, info = views._transition_info(native_info, reward)
            succeeded = bool(views._resolve_success_oracle(environment)())
            native_done = views._native_episode_done(environment)
            info.update(
                official_done=bool(done),
                official_success=succeeded,
                native_done=native_done,
                requested_action=list(values),
                executed_action=list(values)
                if self._gripper_rule == "continuous"
                else [*values[:-1], -1.0 if values[-1] < 0 else 1.0],
            )
            observation = self._convert(raw, steps, strict=False)
            if bool(done) != succeeded:
                raise tasks.LiberoConformanceError(
                    "official LIBERO done and check_success() disagree",
                    steps_used=steps,
                    official_done=bool(done),
                    official_success=succeeded,
                    observation=observation,
                    info=info,
                )
            truncated = native_done and not succeeded
            success = True if succeeded else False if truncated else None
            reason = "task_success" if succeeded else "native_horizon" if truncated else None
            self._state = RobotEpisodeStatus(succeeded, truncated, success, reason, steps)
            self._observation = observation
            transition = RobotTransition(
                observation, steps, succeeded, truncated, success, reason, info
            )
            self._record(raw, info["executed_action"], reward_value)
            return transition
        except BaseException as error:
            if environment.completed > before and self._state.episode_steps_used == previous:
                self._state = RobotEpisodeStatus(False, False, None, None, previous + 1)
            if self._recorder is not None:
                self._recorder.abort(
                    reason="conformance_invalid"
                    if isinstance(error, tasks.LiberoConformanceError)
                    else "post_step_failed"
                    if self._state.episode_steps_used > previous
                    else "step_failed",
                    error=error,
                )
            self._unknown = True
            self._observation = None
            self._view.clear()
            self._abort()
            raise

    def _convert(self, raw, steps, *, strict):
        cameras = views._camera_metadata(
            self._benchmark._env,
            names=(("agentview", "fixed_camera"), ("robot0_eye_in_hand", "wrist_camera")),
            height=self._camera_height,
            width=self._camera_width,
        )
        self._environment = {**self._environment, "cameras": cameras}
        return self._view.convert(
            raw,
            task=self._task,
            environment=self._environment,
            steps=steps,
            simulator=self._benchmark._env,
            strict=strict,
        )

    def back_project(self, *, camera, pixel_x, pixel_y):
        with self._lock:
            self._active()
            return self._view.back_project(camera=camera, pixel_x=pixel_x, pixel_y=pixel_y)

    def _record(self, raw, action, reward, *, strict=False):
        if self._recorder is None or not self._recorder.active:
            return
        try:
            frame = raw.get("agentview_image") if isinstance(raw, Mapping) else None
            proprio = (
                {
                    key: views._to_json(raw[key], path=f"$.record.{key}")
                    for key in views._PROPRIO_KEYS
                    if key in raw
                }
                if isinstance(raw, Mapping)
                else None
            )
            self._recorder.record_step(
                step=self._state.episode_steps_used,
                action=action,
                reward=reward,
                terminated=self._state.terminated,
                truncated=self._state.truncated,
                success=self._state.success,
                proprio=proprio,
                frame=None if frame is None else views._upright_video_frame(frame),
            )
            if self._state.done:
                self._recorder.finish(reason=self._state.termination_reason)
        except Exception as error:
            self._recorder.abort(reason="recording_failed", error=error)
            if strict:
                raise

    def _dispose(self):
        proxy = getattr(self._benchmark, "_env", None)
        self._key = None
        try:
            if self._recorder is not None and self._recorder.active:
                self._recorder.finish(reason="backend_closed")
        finally:
            super()._dispose()
            if isinstance(proxy, runtime.Simulator) and proxy.close_error is not None:
                raise proxy.close_error
