"""Official OpenPI episode semantics on the pinned harness RoboCasa adapter.

The upstream benchmark supplies tasks, action decoding, observations and the
async runner interface. This adapter changes only environment seeding, sequential
reset and first-success termination; the submodule remains unchanged.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from alphaapollo.common.execution.robotics.backends import harness

RoboCasa365Benchmark = harness.resolve(
    "vla_eval.benchmarks.robocasa365.benchmark", "RoboCasa365Benchmark"
)

# resolve() verifies the checkout before vla_eval is imported; hoisting the
# imports below would execute upstream module code unverified.
from vla_eval.benchmarks.base import StepResult  # noqa: E402
from vla_eval.benchmarks.robocasa365 import benchmark as upstream  # noqa: E402


class Benchmark(RoboCasa365Benchmark):
    """RoboCasa365 using the official OpenPI task-scoped random stream.

    Internal to the RoboCasa adapter: ``backends.robocasa.load()`` is the
    sanctioned constructor (invoked inside the harness container), and the
    adapter fixes its keyword set, so removed constructor options and
    overrides are not observable through any supported path.
    """

    def __init__(
        self,
        tasks: list[str] | None = None,
        camera_size: int = 256,
        split: str = "pretrain",
        seed: int = 7,
        enable_depth: bool = False,
    ) -> None:
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("RoboCasa seed must be an integer in [0, 2**32)")
        if type(camera_size) is not int or camera_size < 1:
            raise ValueError("RoboCasa camera_size must be a positive integer")
        if type(enable_depth) is not bool:
            raise ValueError("RoboCasa enable_depth must be a bool")
        super().__init__(
            tasks=tasks,
            camera_size=camera_size,
            split=split,
            seed=seed,
            success_check_interval=1,
        )
        self._enable_depth = enable_depth
        self._next_episode = 0
        self._finished_tasks: set[str] = set()
        self._broken = False
        # Matches official OpenPI's process seed before its task loop.
        np.random.seed(seed)

    def _make_env(self, task_name: str) -> Any:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import gymnasium as gym
        import robocasa.wrappers.gym_wrapper  # noqa: F401

        return gym.make(
            f"robocasa/{task_name}",
            split=self._split,
            seed=self._seed,
            enable_render=True,
            camera_widths=self._camera_size,
            camera_heights=self._camera_size,
            camera_depths=self._enable_depth,
            disable_env_checker=True,
        )

    def reset(self, task: dict[str, Any]) -> Any:
        name = task["name"]
        episode = task.get("episode_idx", 0)
        extra = task.get("extra_episode_steps", 0)
        if type(extra) is not int or extra < 0:
            raise ValueError("RoboCasa extra_episode_steps must be a nonnegative integer")
        if type(episode) is not int or episode < 0:
            raise ValueError("RoboCasa episode_idx must be a nonnegative integer")
        if self._broken or (self._current_task is not None and self._env is None):
            raise RuntimeError("RoboCasa stream failed or closed; restart the task from episode 0")
        expected = self._next_episode if name == self._current_task else 0
        if name in self._finished_tasks:
            raise ValueError(
                f"RoboCasa task {name!r} already completed in this stream; "
                "restart the benchmark for a fresh pass"
            )
        if episode != expected:
            raise ValueError(
                f"RoboCasa OpenPI requires contiguous task episodes from 0; "
                f"expected {expected}, got {episode}. Use task-level parallelism."
            )
        if name not in {item["name"] for item in self.get_tasks()}:
            raise ValueError(f"unknown RoboCasa task: {name}")
        try:
            if self._env is None or self._current_task != name:
                previous = self._current_task
                self.cleanup()
                self._env = self._make_env(name)
                if previous is not None:
                    self._finished_tasks.add(previous)
                self._current_task = name
                self._next_episode = 0
            # Construction seeds the environment once. Reseeding here would
            # sample a different sequence from the official OpenPI evaluator.
            obs, _ = self._env.reset()
            self._steps = 0
            self._success = False
            self._horizon = upstream._task_horizon(name) + extra
            self._next_episode += 1
            self._recorder.record_video(self._extract_frame(obs))
            return obs
        except BaseException:
            self._broken = True
            self.cleanup()
            raise

    def step(self, action: dict[str, Any]) -> StepResult:
        if self._broken or self._env is None:
            raise RuntimeError("RoboCasa stream is unavailable; restart the task")
        if self._success or self._steps >= self._horizon:
            raise RuntimeError("cannot step a terminal RoboCasa episode")
        named = upstream.decode_action(action)
        if any(not np.isfinite(value).all() for value in named.values()):
            raise ValueError("RoboCasa actions must be finite")
        try:
            obs, _, _, _, info = self._env.step(named)
            self._steps += 1
            self._success = bool(info["success"])
            done = self._success or self._steps >= self._horizon
            reward = float(self._success)
            self._recorder.record_video(self._extract_frame(obs))
            self._recorder.record_step(reward=reward, done=done, success=self._success)
            return StepResult(obs=obs, reward=reward, done=done, info=info)
        except BaseException:
            self._broken = True
            self.cleanup()
            raise

    # --- Apollo-side access boundary -------------------------------------
    # The upstream async runner stores episode state and per-step results in
    # private attributes without public getters. These accessors are the only
    # sanctioned reads, so a harness upgrade surfaces in this single seam
    # instead of scattered adapter references.

    def result(self) -> StepResult:
        """The latest start/step result recorded by the upstream runner."""
        if self._last_result is None or self._last_result.obs is None:
            raise RuntimeError(
                f"pinned vla-evaluation-harness runner stored no episode result at "
                f"{harness.REVISION}; the protocol seam changed"
            )
        return self._last_result

    def execute_action(self, action: dict[str, Any]) -> StepResult:
        """Step synchronously and return the result explicitly.

        The upstream async runner's ``apply_action`` body is exactly this
        store-plus-nothing wrapper; the synchronous simulator needs no event
        loop per step. ``start_episode`` keeps its one-shot async call so the
        upstream recorder lifecycle stays intact.
        """
        self._last_result = self.step(action)
        return self._last_result

    def horizon(self) -> int:
        return self._horizon

    def steps(self) -> int:
        return self._steps

    def current_task(self) -> str | None:
        return self._current_task

    def native_env(self) -> Any:
        # unwrapped strips the Gym order-enforcers to the robocasa wrapper;
        # .env is the robosuite Environment that owns the sim handle.
        env = self._env
        if env is None:
            return None
        return env.unwrapped.env
