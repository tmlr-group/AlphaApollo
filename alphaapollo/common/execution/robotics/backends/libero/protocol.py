# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Official OpenPI task stream over the pinned harness LIBERO adapter."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.libero import runtime
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError

LIBEROBenchmark = harness.resolve("vla_eval.benchmarks.libero.benchmark", "LIBEROBenchmark")

from vla_eval.benchmarks.base import StepResult  # noqa: E402
from vla_eval.recording import EpisodeRecorder, NullEpisodeRecorder  # noqa: E402


class _ScopedInitialStates:
    """Delegate a suite while containing PyTorch's process-wide allowlist."""

    def __init__(self, suite: Any) -> None:
        self._suite = suite

    def get_task_init_states(self, task_id: int) -> Any:
        return runtime.load_initial_states(self._suite, task_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._suite, name)


class _HarnessBenchmark(LIBEROBenchmark):
    """Contain the two fields the pinned harness has no public accessors for.

    ``_task_suite`` is assigned once so public get_tasks/reset never enter the
    upstream initializer that permanently patches torch.load. ``_env`` is
    read only through native_env for the official oracle and control geometry.
    Recording uses the public start_episode(recorder=...) contract. No upstream
    private method is called or overridden here.
    """

    def __init__(self, **options: Any) -> None:
        # Check public call shapes before constructing a suite or simulator.
        for name, arguments, keywords in (
            ("get_tasks", (self,), {}),
            ("reset", (self, {}), {}),
            ("step", (self, {}), {}),
            ("start_episode", (self, {}), {"recorder": None}),
            ("cleanup", (self,), {}),
        ):
            operation = getattr(LIBEROBenchmark, name, None)
            if not callable(operation):
                raise RobotProtocolError(f"LIBERO harness requires callable {name}")
            try:
                inspect.signature(operation).bind(*arguments, **keywords)
            except (TypeError, ValueError) as exc:
                raise RobotProtocolError(
                    f"LIBERO harness {harness.REVISION} has incompatible {name} signature"
                ) from exc
            if name == "start_episode" and not inspect.iscoroutinefunction(operation):
                raise RobotProtocolError("LIBERO harness start_episode must be async")
        super().__init__(**options)
        missing = {"_env", "_task_suite"} - vars(self).keys()
        if missing:
            raise RobotProtocolError(
                f"LIBERO harness {harness.REVISION} lacks required fields {sorted(missing)}"
            )
        if self._env is not None or self._task_suite is not None:
            raise RobotProtocolError("LIBERO harness must construct an uninitialized benchmark")
        from libero.libero import benchmark

        benchmark_dict = benchmark.get_benchmark_dict()
        self._scoped_suite = _ScopedInitialStates(benchmark_dict[self.suite]())
        self._task_suite = self._scoped_suite
        self._episode_recorder: EpisodeRecorder | None = None

    async def start_episode(
        self, task: dict[str, Any], recorder: EpisodeRecorder | None = None
    ) -> None:
        self._episode_recorder = recorder if recorder is not None else NullEpisodeRecorder()
        await super().start_episode(task, recorder=self._episode_recorder)

    def native_env(self) -> Any:
        return self._env

    def step(self, action: dict[str, Any]) -> StepResult:
        """Preserve native zero-gripper input and the harness recorder lifecycle."""

        values = action.get("actions", action.get("action"))
        if values is None or len(values) != 7 or values[-1] != 0:
            return super().step(action)
        # The lifelong recipe uses zero to hold the gripper during settling.
        # Upstream treats every nonnegative value as +1; its nonzero actions
        # remain unchanged, while neutral input must reach the native simulator.
        recorder = self._episode_recorder
        if recorder is None:
            raise RobotProtocolError("LIBERO harness recorder is unavailable; start an episode")
        environment = self.native_env()
        assert environment is not None
        obs, reward, done, info = environment.step(list(values))
        # Keep the pinned recorder's 180-degree render orientation. Apollo's
        # planner/video orientation is a different projection and is not used.
        import numpy as np

        frame = obs.get("agentview_image") if isinstance(obs, dict) else None
        recorder.record_video(None if frame is None else np.ascontiguousarray(frame[::-1, ::-1]))
        recorder.record_step(reward=float(reward), done=bool(done), success=bool(done))
        return StepResult(obs=obs, reward=reward, done=done, info=info)

    def initial_states_available(self, task_id: int) -> int:
        try:
            return len(self._scoped_suite.get_task_init_states(task_id))
        except Exception as exc:
            raise ValueError(
                f"cannot load initial states for LIBERO task {task_id}: {exc}"
            ) from exc

    def configure_horizon(self, expected: int) -> None:
        """Apply the ceiling omitted from upstream's OffScreenRenderEnv call."""

        simulator = getattr(self.native_env(), "env", None)
        current = getattr(simulator, "horizon", None)
        if type(current) is not int or current < 1:
            raise RuntimeError("LIBERO native simulator exposes no positive integer horizon")
        simulator.horizon = expected
        if getattr(simulator, "horizon", None) != expected:
            raise RuntimeError("LIBERO native simulator rejected the harness safety horizon")


class Benchmark(_HarnessBenchmark):
    """LIBERO with contiguous, task-scoped initial-state consumption.

    AlphaApollo's Profile/evaluator owns the ten settling actions, so the
    harness reset is configured with zero internal wait steps. All other task,
    reset, observation and action semantics stay in the upstream adapter.
    """

    def __init__(
        self,
        *,
        benchmark: str,
        suite: str,
        seed: int = 7,
        max_steps: int | None = None,
    ) -> None:
        suites = runtime.LIBERO_SUITES if benchmark == "libero" else runtime.LIBEROPRO_SUITES
        if benchmark not in {"libero", "liberopro"} or suite not in suites:
            raise ValueError(f"unsupported {benchmark} suite {suite!r}")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("LIBERO seed must be an integer in [0, 2**32)")
        if max_steps is not None and (
            type(max_steps) is not int or max_steps < runtime.horizon(suite)
        ):
            raise ValueError("LIBERO max_steps must not undercut the official suite horizon")
        super().__init__(
            suite=suite,
            seed=seed,
            env_seed=seed,
            num_steps_wait=0,
            send_wrist_image=True,
            send_state=True,
            max_steps=max_steps or runtime.horizon(suite),
        )
        self._ceiling = max_steps or runtime.horizon(suite)
        self._active_task_id: int | None = None
        self._result: StepResult | None = None
        self._policy_steps = 0
        self._next_episode = 0
        self._finished_task_ids: set[int] = set()
        self._initial_state_counts: dict[int, int] = {}
        self._broken = False
        self._success = False

    def reset(self, task: dict[str, Any]) -> Any:
        task_id = task.get("task_id")
        episode = task.get("episode_idx", 0)
        if type(task_id) is not int or task_id < 0:
            raise ValueError("LIBERO task_id must be a nonnegative integer")
        if type(episode) is not int or episode < 0:
            raise ValueError("LIBERO episode_idx must be a nonnegative integer")
        if self._broken or (self._active_task_id is not None and self.native_env() is None):
            raise RuntimeError("LIBERO stream failed or closed; restart the task from rollout 0")
        expected = self._next_episode if task_id == self._active_task_id else 0
        if task_id in self._finished_task_ids or episode != expected:
            raise ValueError(
                "LIBERO OpenPI requires contiguous task rollouts from zero; "
                f"expected {expected}, got {episode}"
            )
        available = self.initial_states_available(task_id)
        if episode >= available:
            raise ValueError(
                f"LIBERO episode_idx {episode} is unavailable; task {task_id} has "
                f"{available} initial states"
            )
        previous = self._active_task_id
        try:
            observation = super().reset(task)
            self.configure_horizon(self.horizon())
            if previous is not None and previous != task_id:
                self._finished_task_ids.add(previous)
            self._policy_steps = 0
            self._active_task_id = task_id
            self._next_episode = episode + 1
            self._success = False
            self._result = StepResult(obs=observation, reward=0.0, done=False, info={})
            return observation
        except BaseException:
            self._broken = True
            self.cleanup()
            raise

    def step(self, action: dict[str, Any]) -> StepResult:
        if self._broken or self.native_env() is None:
            raise RuntimeError("LIBERO stream is unavailable; restart the task")
        if self._success or self._policy_steps >= self.horizon():
            raise RuntimeError("cannot step a terminal LIBERO episode")
        try:
            upstream = super().step(action)
            self._policy_steps += 1
            self._success = bool(upstream.done)
            done = self._success or self._policy_steps >= self.horizon()
            result = StepResult(
                obs=upstream.obs,
                reward=upstream.reward,
                done=done,
                info={**upstream.info, "success": self._success},
            )
            self._result = result
            return result
        except BaseException:
            self._broken = True
            self.cleanup()
            raise

    # Apollo owns these values, independently of the upstream async runner.

    def result(self) -> StepResult:
        if self._result is None or self._result.obs is None:
            raise RuntimeError("harness stored no LIBERO episode result")
        return self._result

    def execute_action(self, action: dict[str, Any]) -> StepResult:
        return self.step(action)

    def horizon(self) -> int:
        return self._ceiling

    def steps(self) -> int:
        return self._policy_steps

    def current_task_id(self) -> int | None:
        return self._active_task_id

    def initial_states_available(self, task_id: int) -> int:
        cached = self._initial_state_counts.get(task_id)
        if cached is not None:
            return cached
        count = super().initial_states_available(task_id)
        self._initial_state_counts[task_id] = count
        return count

    def task_identity(self, task_id: int) -> dict[str, Any]:
        matches = [item for item in self.get_tasks() if item.get("task_id") == task_id]
        if len(matches) != 1:
            raise ValueError(f"LIBERO task index {task_id} is absent or ambiguous")
        item = matches[0]
        task = item.get("task_obj")
        identity: dict[str, Any] = {
            "suite": item.get("suite"),
            "task_index": item.get("task_id"),
            "instruction": item.get("name"),
        }
        for field in ("name", "language", "problem_folder", "bddl_file", "init_states_file"):
            identity[field] = getattr(task, field, None)
        if self.suite in runtime.LIBEROPRO_SUITES:
            from libero.libero import get_libero_path

            # Pro's registry derives language from filenames, which include
            # perturbation labels. The published BDDL owns the policy instruction.
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            instruction = runtime.published_instruction(bddl)
            identity["registry_language"] = identity["language"]
            identity["language"] = identity["instruction"] = instruction
        return identity


__all__ = ["Benchmark"]
