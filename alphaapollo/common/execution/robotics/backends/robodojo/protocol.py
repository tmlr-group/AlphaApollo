"""Frozen-panel semantics over the pinned RoboDojo harness benchmark.

The RPC session owns native reward registration, support-arm initialization and
recording. Reset must therefore load exactly one layout and propagate failures;
the harness default skips layouts and would change the evaluation population.
"""

from __future__ import annotations

import numpy as np

from alphaapollo.common.execution.robotics.backends import harness

RoboDojoBenchmark = harness.resolve("vla_eval.benchmarks.robodojo.benchmark", "RoboDojoBenchmark")
from vla_eval.benchmarks.base import StepResult  # noqa: E402


class Benchmark(RoboDojoBenchmark):
    """One native environment, one frozen layout, one serialized RPC session."""

    def __init__(self, *, env, task, seed):
        super().__init__(tasks=[task], seed=seed)
        self._env = env
        self._current_task_name = task
        self._reset_attempted = False
        self._done = False

    def reset(self, task):
        if self._reset_attempted:
            raise RuntimeError("RoboDojo requires a fresh worker; a layout cannot be retried")
        if task["name"] != self._current_task_name:
            raise ValueError("RoboDojo task differs from the native worker")
        layout = task["layout_id"]
        if type(layout) is not int or layout < 0:
            raise ValueError("RoboDojo layout_id must be a nonnegative integer")
        self._reset_attempted = True
        # Reward registration follows in the pinned RPC session, exactly once.
        try:
            self._env.reset(seed=[layout])
            self._current_layout_id = layout
            return self._env.get_obs()
        except BaseException:
            self._done = True
            raise

    def step(self, action):
        if not self._reset_attempted or self._done:
            raise RuntimeError("RoboDojo episode is unavailable or terminal")
        values = np.asarray(action["actions"], dtype=np.float32)
        if values.shape != (14,) or not np.isfinite(values).all():
            raise ValueError("RoboDojo requires one finite 14D action")
        try:
            self._env.take_action(self._unflatten_action(values))
            # The pinned native take_action already evaluates termination.
            # Reuse its flags rather than repeating reward/final-frame queries.
            self._done = bool(self._env.end_flag[0])
            success = bool(self._done and self._env.success[0])
            return StepResult(
                obs=self._env.get_obs(),
                reward=float(success),
                done=self._done,
                info={"success": success},
            )
        except BaseException:
            self._done = True
            raise


class NativeEnvironment:
    """Expose harness reset/step to the pinned RPC evidence and IK session.

    Non-motion operations are delegated to the native environment. The worker
    RPC server serializes requests on its main thread; Isaac stays in a separate
    process instead of the MuJoCo backends' in-process harness owner thread.
    """

    def __init__(self, benchmark):
        self._benchmark = benchmark
        self._observation = None

    def __getattr__(self, name):
        return getattr(self._benchmark._env, name)

    @property
    def _stream_vision(self):
        return self._benchmark._env._stream_vision

    @_stream_vision.setter
    def _stream_vision(self, value):
        self._benchmark._env._stream_vision = value

    def reset(self, *, seed):
        if not isinstance(seed, list) or len(seed) != 1:
            raise ValueError("RoboDojo reset requires exactly one frozen layout")
        self._observation = None
        self._observation = self._benchmark.reset(
            {"name": self._benchmark._current_task_name, "layout_id": seed[0]}
        )
        return self._observation

    def take_action(self, action):
        result = self._benchmark.step({"actions": self._benchmark._pack_state(action)})
        self._observation = result.obs
        return result

    def get_obs(self):
        # Reset and step already sample the native cameras. The RPC recorder
        # reuses that sample; rendering again changes temporal image history.
        if self._observation is not None:
            return self._observation
        return self._benchmark._env.get_obs()
