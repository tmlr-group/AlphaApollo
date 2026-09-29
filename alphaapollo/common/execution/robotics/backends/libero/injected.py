# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Explicit diagnostic environment injection implementing the benchmark contract.

The production path is protocol.Benchmark; this seam preserves the public
suite_loader/env_factory constructor options without mixing an alternative
environment implementation into the RobotBackend adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from alphaapollo.common.execution.robotics.backends.libero import runtime


class InjectedBenchmark:
    """Diagnostic harness-shaped seam for tests with an injected native env."""

    def __init__(
        self,
        *,
        benchmark: str,
        suite: str,
        seed: int,
        suite_loader: Callable[..., Any],
        env_factory: Callable[..., Any],
        camera_height: int,
        camera_width: int,
        max_steps: int | None = None,
    ) -> None:
        self.suite = suite
        self._suite = suite_loader(suite, 0)
        self._factory = env_factory
        self._seed = seed
        self._height, self._width = camera_height, camera_width
        self._horizon = max_steps or runtime.horizon(suite)
        self._env = None
        self._current = None
        self._selected = None
        self._steps = 0
        self._result = None

    def task_identity(self, task_id: int) -> dict[str, Any]:
        task = self._suite.get_task(task_id)
        self._selected = task_id
        return {
            "suite": self.suite,
            "task_index": task_id,
            "name": getattr(task, "name", None),
            "language": getattr(task, "language", None),
            "instruction": getattr(task, "language", None),
            "problem_folder": getattr(task, "problem_folder", None),
            "bddl_file": getattr(task, "bddl_file", None),
            "init_states_file": getattr(task, "init_states_file", None),
        }

    def get_tasks(self) -> list[dict[str, Any]]:
        if self._selected is None:
            return []
        task = self._suite.get_task(self._selected)
        return [
            {
                "name": task.language,
                "suite": self.suite,
                "task_id": self._selected,
                "task_obj": task,
            }
        ]

    def initial_states_available(self, task_id: int) -> int:
        return len(self._suite.get_task_init_states(task_id))

    def current_task_id(self) -> int | None:
        return self._current

    async def start_episode(self, task: dict[str, Any]) -> None:
        task_id = task["task_id"]
        task_obj = task["task_obj"]
        if self._env is None or self._current != task_id:
            self.cleanup()
            options: dict[str, Any] = {
                "camera_height": self._height,
                "camera_width": self._width,
            }
            if self._horizon:
                options["horizon"] = self._horizon
            self._env = self._factory(
                task_obj.problem_folder,
                task_obj.bddl_file,
                **options,
            )
            seed = getattr(self._env, "seed", None)
            if callable(seed):
                seed(self._seed)
            self._current = task_id
        self._env.reset()
        states = self._suite.get_task_init_states(task_id)
        raw = self._env.set_init_state(states[task.get("episode_idx", 0)])
        self._steps = 0
        self._result = type("StepResult", (), {})()
        self._result.obs, self._result.reward = raw, 0.0
        self._result.done, self._result.info = False, {}

    def result(self) -> Any:
        if self._result is None:
            raise RuntimeError("injected LIBERO benchmark has not reset")
        return self._result

    def execute_action(self, action: dict[str, Any]) -> Any:
        raw, reward, done, info = self._env.step(list(action["actions"]))
        self._steps += 1
        oracle = getattr(self._env, "check_success", None)
        success = bool(oracle()) if callable(oracle) else bool(done)
        terminal = success or self._steps >= self._horizon
        self._result = type("StepResult", (), {})()
        self._result.obs, self._result.reward = raw, reward
        self._result.done = terminal
        self._result.info = {**dict(info), "success": success}
        return self._result

    def horizon(self) -> int:
        return self._horizon

    def steps(self) -> int:
        return self._steps

    def native_env(self) -> Any:
        return self._env

    def cleanup(self) -> None:
        environment, self._env = self._env, None
        if environment is not None:
            close = getattr(environment, "close", None)
            if callable(close):
                close()


__all__ = ["InjectedBenchmark"]
