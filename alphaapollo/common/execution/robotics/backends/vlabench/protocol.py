# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Official OpenPI semantics on the pinned harness's public StepBenchmark API.

The upstream VLABench default is a delta-action demo. This subclass supplies
track configurations, absolute EE actions and native terminal scoring. It calls
no harness private methods and reads none of its private environment/state fields.
"""

from __future__ import annotations

import inspect
import math
import threading
from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import numpy as np

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.vlabench.contracts import (
    ROBOT_FRAME_OFFSET,
    action_values,
)
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotAction

VLABenchBenchmark = harness.resolve("vla_eval.benchmarks.vlabench.benchmark", "VLABenchBenchmark")
from vla_eval.benchmarks.base import StepResult  # noqa: E402
from vla_eval.recording import NullEpisodeRecorder  # noqa: E402

_ENVIRONMENT_LOCK = threading.Lock()


def load_environment(name: str, **options: Any) -> Any:
    """Scope the harness's headless PCD workaround to environment construction.

    RGB-only evaluation never requests point clouds. Restore the class method even
    when reset fails, so another consumer cannot silently receive a fake PCD API.
    load_env resets once; the reference evaluator explicitly resets a second time.
    """
    import VLABench.robots  # noqa: F401
    import VLABench.tasks  # noqa: F401
    from VLABench.envs import load_env
    from VLABench.envs.dm_env import LM4ManipDMEnv

    with _ENVIRONMENT_LOCK:
        original = LM4ManipDMEnv.register_pcd_generator
        LM4ManipDMEnv.register_pcd_generator = lambda env: setattr(
            env, "pcd_generator", SimpleNamespace(physics=None)
        )
        env = None
        try:
            env = load_env(name, **options)
            env.reset()
            return env
        except BaseException:
            if env is not None:
                env.close()
            raise
        finally:
            LM4ManipDMEnv.register_pcd_generator = original


class Benchmark(VLABenchBenchmark):
    def __init__(self, *, environment_factory=load_environment) -> None:
        for method, args, kwargs in (
            (VLABenchBenchmark.start_episode, (None, {}), {"recorder": None}),
            (VLABenchBenchmark.step, (None, {}), {}),
            (VLABenchBenchmark.cleanup, (None,), {}),
        ):
            inspect.signature(method).bind(*args, **kwargs)
        super().__init__()
        self.environment_factory = environment_factory
        self.environment = None
        self.latest: StepResult | None = None
        self.episode_task: dict[str, Any] = {}
        self.steps = 0
        self.recorder = NullEpisodeRecorder()

    async def start_episode(self, task, recorder=None):
        self.recorder = recorder if recorder is not None else NullEpisodeRecorder()
        await super().start_episode(task, recorder=self.recorder)

    def reset(self, task):
        self.cleanup()
        self.episode_task = deepcopy(task)
        self.steps = 0
        self.environment = self.environment_factory(
            task["name"],
            robot="franka",
            episode_config=deepcopy(task["episode_config"]),
            random_init=False,
            eval=False,
            run_mode="eval",
            time_limit=math.inf,
            reset_wait_step=10,
        )
        try:
            raw = self.observation()
            self.latest = StepResult(raw, 0.0, False, {"success": False, "steps": 0})
            self.recorder.record_video(raw["rgb"][2])
            return raw
        except BaseException:
            self.cleanup()
            raise

    def observation(self, *, instruction: str | None = None) -> dict[str, Any]:
        raw = dict(self.environment.get_observation(require_pcd=False))
        raw["instruction"] = (
            self.environment.task.get_instruction() if instruction is None else instruction
        )
        return raw

    def step(self, action):
        if self.latest is None or self.latest.done or self.environment is None:
            raise RobotProtocolError("VLABench step requires an active episode")
        values = action_values(RobotAction("continuous", {"values": action.get("actions")}))
        from scipy.spatial.transform import Rotation

        xyzw = Rotation.from_euler("xyz", values[3:6]).as_quat()
        _, qpos = self.environment.robot.get_qpos_from_ee_pos(
            physics=self.environment.physics,
            # The model-card main client adds its fixed training origin, even
            # when the environment reports a different robot frame.
            pos=np.asarray(values[:3]) + ROBOT_FRAME_OFFSET,
            quat=xyzw[[3, 0, 1, 2]],
        )
        qpos = np.asarray(qpos, dtype=np.float64)
        if qpos.shape != (7,) or not np.isfinite(qpos).all():
            raise RobotEvidenceError("VLABench IK returned invalid joint positions")
        grip = 0.04 if values[6] >= 0.1 else 0.0
        timestep = self.environment.step(np.concatenate((qpos, [grip, grip])))
        self.steps += 1
        last = bool(timestep.last())
        # Evaluator.evaluate_single_episode scores native last() as success.
        # Do not substitute an independently queried condition or reset check.
        success = last
        done = last or self.steps >= self.episode_task["horizon"]
        reason = "task_success" if success else "native_horizon" if done else None
        metrics = {}
        if done:
            # The official evaluator calls both even when only SR is requested.
            # Exceptions invalidate that episode there; preserve that boundary.
            metrics = {
                "intention_score": float(self.environment.get_intention_score(threshold=0.1)),
                "progress_score": float(self.environment.get_task_progress()),
            }
        self.latest = StepResult(
            # The reference exits without sampling another instruction. Keep
            # terminal image/state evidence without advancing the next episode's RNG.
            self.observation(instruction=self.latest.obs["instruction"] if done else None),
            float(success),
            done,
            {
                "success": success,
                "official_last": last,
                "steps": self.steps,
                "termination_reason": reason,
                "official_metrics": metrics,
            },
        )
        self.recorder.record_video(self.latest.obs["rgb"][2])
        self.recorder.record_step(reward=float(success), done=done, success=success)
        return self.latest

    def result(self):
        if self.latest is None:
            raise RobotProtocolError("VLABench has no reset result")
        return self.latest

    def steps_used(self) -> int:
        return self.steps

    # Sync AlphaApollo calls and async harness queries observe the same result.
    async def get_observation(self):
        return self.make_obs(self.result().obs, self.episode_task)

    async def is_done(self):
        return self.result().done

    async def get_result(self):
        return self.get_step_result(self.result())

    def make_obs(self, raw_obs, task):
        return {
            "images": {
                "primary": raw_obs["rgb"][2],
                "secondary": raw_obs["rgb"][0],
                "wrist": raw_obs["rgb"][3],
            },
            "state": raw_obs["ee_state"],
            "task_description": raw_obs["instruction"],
        }

    def get_metadata(self):
        return {
            "max_steps": self.episode_task.get("horizon"),
            "action_format": "absolute_ee_training_origin",
        }

    def get_action_spec(self):
        from vla_eval.specs import GRIPPER_RAW, POSITION_ABSOLUTE, ROTATION_EULER

        return {"position": POSITION_ABSOLUTE, "rotation": ROTATION_EULER, "gripper": GRIPPER_RAW}

    def get_observation_spec(self):
        from vla_eval.specs import IMAGE_RGB, LANGUAGE, STATE_EEF_POS_QUAT_GRIP

        return {
            "primary": IMAGE_RGB,
            "secondary": IMAGE_RGB,
            "wrist": IMAGE_RGB,
            "language": LANGUAGE,
            "state": STATE_EEF_POS_QUAT_GRIP,
        }

    def cleanup(self):
        env, self.environment = self.environment, None
        self.latest = None
        if env is not None:
            env.close()
