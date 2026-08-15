# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""RoboCasa environment implementations.

The worker wraps one RoboCasa kitchen task created through
``robocasa.utils.env_utils.create_env`` (robosuite ``make`` underneath, with
``layout_ids``/``style_ids``/``seed`` scene configuration). Scene identity is
the ``(task_name, layout_id, style_id)`` signature carried by the task
payload: identical signatures reuse the built scene and only refresh the
placement RNG (robosuite exposes seeding as plain ``env.seed``/``env.rng``
attributes), which keeps the per-episode reset cheap. Low-level control
inside one skill primitive runs against an internal step budget so a
misbehaving primitive cannot monopolize a Ray actor. The primitive runtime
itself lands with the on-GPU milestone; ``_create_env`` / ``_execute_skill``
are the seams the CPU tests fake.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.robocasa.projection import (
    SKILL_SIGNATURES,
    SkillCommand,
    robocasa_projection,
)

_RENDER_BACKENDS = {"egl", "glfw", "osmesa"}
_DEFAULT_MAX_INTERNAL_STEPS = 2000


def configure_render_backend(backend: str) -> None:
    """Pin ``MUJOCO_GL`` before MuJoCo loads; no-op once it already has."""

    if backend not in _RENDER_BACKENDS:
        allowed = ", ".join(sorted(_RENDER_BACKENDS))
        raise ValueError(f"render backend must be one of {allowed}; got {backend!r}")
    if "mujoco" in sys.modules:
        return
    os.environ["MUJOCO_GL"] = backend


def _won(env: Any, info: Mapping[str, Any]) -> bool:
    for key in ("won", "success"):
        if key in info:
            return bool(info[key])
    target = getattr(env, "unwrapped", env)
    check = getattr(target, "_check_success", None)
    return bool(check()) if callable(check) else False


@dataclass(frozen=True)
class SkillOutcome:
    """What one executed primitive did to the underlying scene.

    ``observation`` is the raw post-skill gymnasium observation; ``info`` is
    the primitive's low-level info dict (success flags live there when the
    runtime provides them).
    """

    steps_used: int = 0
    state_changed: bool = False
    failure_reason: str | None = None
    observation: Any = None
    info: Mapping[str, Any] = field(default_factory=dict)


class RoboCasaWorker:
    """One optional RoboCasa gymnasium instance hosted by a Ray actor."""

    def __init__(self, mode: str, env_kwargs: Mapping[str, Any]):
        if mode not in {"text", "rgb_array"}:
            raise ValueError(f"Unsupported RoboCasa mode: {mode!r}")
        try:
            import robocasa  # noqa: F401  (registers the kitchen envs)
        except ImportError as exc:
            raise ImportError("RoboCasa support requires: pip install -e '.[robocasa]'") from exc
        options = dict(env_kwargs)
        backend = options.pop("render_backend", None)
        if backend is not None:
            configure_render_backend(str(backend))
        self.mode = mode
        # RoboCasa365's reset logic assumes the mobile PandaOmron rig (its
        # base-repositioning step and default cameras are Omron-only); the
        # verified default triple is left/right agentview + eye-in-hand.
        self.robots = str(options.pop("robots", "PandaOmron"))
        self.camera_names = list(
            options.pop(
                "camera_names",
                ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
            )
        )
        self.max_internal_steps = int(
            options.pop("max_internal_steps", _DEFAULT_MAX_INTERNAL_STEPS)
        )
        self._create_options = options
        self.env: Any = None
        self._signature: tuple[str, int | None, int | None] | None = None
        self._internal_steps = 0
        self._last_obs: Any = None

    def _create_env(self, task_config: Mapping[str, Any], seed: int) -> Any:
        from robocasa.utils.env_utils import create_env

        return create_env(
            env_name=str(task_config["task_name"]),
            robots=self.robots,
            seed=int(seed),
            layout_ids=task_config.get("layout_id"),
            style_ids=task_config.get("style_id"),
            render_onscreen=False,
            camera_names=list(self.camera_names),
            **dict(self._create_options),
        )

    def reset(
        self,
        seed: int,
        task_config: Mapping[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        config = dict(task_config or {})
        if "task_name" not in config:
            raise ValueError("RoboCasa reset requires task_name in the task payload")
        signature = (
            str(config["task_name"]),
            config.get("layout_id"),
            config.get("style_id"),
        )
        normalized = int(seed) % 2**31
        if self.env is None or signature != self._signature:
            self.env = self._create_env(config, normalized)
            self._signature = signature
        # robosuite carries placement seeding as plain attributes; refreshing
        # both makes the episode reproducible without rebuilding the scene.
        self.env.seed = normalized
        self.env.rng = np.random.default_rng(normalized)
        observation = self.env.reset()
        self._internal_steps = 0
        rendered = self._observe(observation)
        self._last_obs = rendered
        info = {
            "won": False,
            "data_source": "robocasa",
            "task_name": signature[0],
        }
        return rendered, info

    def _observe(self, observation: Mapping[str, Any] | Any) -> Any:
        if self.mode == "rgb_array":
            frames = []
            if isinstance(observation, Mapping):
                for camera in self.camera_names:
                    key = f"{camera}_image"
                    if key in observation:
                        frames.append(np.asarray(observation[key]))
            if not frames:
                frames.append(np.asarray(self.env.render()))
            return np.stack(frames)
        parts = [f"task={self._signature[0] if self._signature else 'unknown'}"]
        if isinstance(observation, Mapping):
            eef = observation.get("robot0_eef_pos")
            if eef is not None:
                coordinates = ", ".join(f"{value:.2f}" for value in np.asarray(eef))
                parts.append(f"end-effector at ({coordinates})")
            gripper = observation.get("robot0_gripper_qpos")
            if gripper is not None:
                parts.append(f"gripper={np.asarray(gripper).tolist()}")
        return " | ".join(parts)

    def _execute_skill(self, skill: SkillCommand) -> SkillOutcome:
        from alphaapollo.common.environment.robocasa.skills import execute_skill

        steps_used, state_changed, failure, observation, info = execute_skill(self.env, skill)
        return SkillOutcome(
            steps_used=steps_used,
            state_changed=state_changed,
            failure_reason=failure,
            observation=observation,
            info=info,
        )

    def step(self, skill: SkillCommand | None):
        if skill is not None and skill.name not in SKILL_SIGNATURES:
            raise ValueError(f"Unknown RoboCasa skill: {skill.name!r}")
        if skill is None:
            info = {
                "won": False,
                "data_source": "robocasa",
                "action_is_effective": False,
            }
            return self._last_obs, 0.0, False, info
        outcome = self._execute_skill(skill)
        self._internal_steps += int(outcome.steps_used)
        truncated = self._internal_steps >= self.max_internal_steps
        info: dict[str, Any] = {
            "data_source": "robocasa",
            "action_is_effective": bool(outcome.state_changed),
        }
        if outcome.failure_reason is not None:
            info["skill_failure_reason"] = outcome.failure_reason
        won = _won(self.env, outcome.info)
        info["won"] = won
        done = bool(won or truncated)
        if done:
            info["termination_reason"] = "success" if won else "truncated"
        reward = float(won) if done else 0.0
        rendered = self._observe(outcome.observation)
        self._last_obs = rendered
        return rendered, reward, done, info

    def render(self, mode: str = "rgb_array"):
        return self._last_obs

    def close(self):
        close = getattr(self.env, "close", None)
        if callable(close):
            close()


def resolve_slot_seed(group_seed: int, kwargs: Mapping[str, Any] | None) -> int:
    """A row's pinned ``scene_seed`` wins over the rollout group seed.

    Matched evaluation replays the exact fixed triplet; training rows carry no
    ``scene_seed`` and keep grouped seeding for GRPO variance reduction.
    """

    if kwargs is not None and "scene_seed" in kwargs:
        return int(kwargs["scene_seed"])
    return int(group_seed)


class RoboCasaVectorEnv:
    """Stable-order grouped RoboCasa facade over Ray actors."""

    def __init__(
        self,
        *,
        seed: int,
        env_num: int,
        group_n: int,
        mode: str,
        resources_per_worker: Mapping[str, Any],
        is_train: bool,
        env_kwargs: Mapping[str, Any],
    ):
        try:
            import ray
        except ImportError as exc:
            raise ImportError("RoboCasa vectorization requires Ray") from exc
        if mode not in {"text", "rgb_array"}:
            raise ValueError(f"Unsupported RoboCasa mode: {mode!r}")
        if not ray.is_initialized():
            ray.init()
        self._ray = ray
        self.seed = seed
        self.env_num = env_num
        self.group_n = group_n
        self.batch_size = env_num * group_n
        self.mode = mode
        self.is_train = is_train
        self._reset_count = 0
        actor_type = ray.remote(**dict(resources_per_worker))(RoboCasaWorker)
        self.workers = [actor_type.remote(mode, dict(env_kwargs)) for _ in range(self.batch_size)]
        self._done = np.zeros(self.batch_size, dtype=bool)
        self._last_obs: list[Any] = [None] * self.batch_size
        self._last_infos: list[dict[str, Any]] = [{} for _ in range(self.batch_size)]
        self._active_size = self.batch_size
        self._closed = False

    def _group_seeds(self, active_size: int) -> list[int]:
        offset = 0 if self.is_train else 2**16
        rng = np.random.RandomState(self.seed + self._reset_count)
        high = 2**16 if self.is_train else 2**32 - 1
        logical_count = (active_size + self.group_n - 1) // self.group_n
        logical = rng.randint(offset, high, size=logical_count, dtype=np.uint32)
        return np.repeat(logical, self.group_n).astype(np.uint64).tolist()[:active_size]

    def reset(self, kwargs: Sequence[Mapping[str, Any]] | None = None):
        if kwargs is not None and len(kwargs) > self.batch_size:
            raise ValueError(f"Expected at most {self.batch_size} reset kwargs, got {len(kwargs)}")
        self._active_size = len(kwargs) if kwargs is not None else self.batch_size
        group_seeds = self._group_seeds(self._active_size)
        seeds = [
            resolve_slot_seed(
                group_seed,
                kwargs[index] if kwargs is not None else None,
            )
            for index, group_seed in enumerate(group_seeds)
        ]
        results = self._ray.get(
            [
                self.workers[index].reset.remote(
                    seeds[index],
                    kwargs[index] if kwargs is not None else None,
                )
                for index in range(self._active_size)
            ]
        )
        observations, infos = map(list, zip(*results, strict=False))
        self._done[:] = False
        self._last_obs[: self._active_size] = observations
        self._last_infos[: self._active_size] = infos
        self._reset_count += 1
        return observations, infos

    def step(self, actions: Sequence[SkillCommand | None]):
        if len(actions) != self._active_size:
            raise ValueError(f"Expected {self._active_size} actions, got {len(actions)}")
        active = [index for index in range(self._active_size) if not self._done[index]]
        results = self._ray.get(
            [self.workers[index].step.remote(actions[index]) for index in active]
        )
        by_index = dict(zip(active, results, strict=False))
        observations, rewards, dones, infos = [], [], [], []
        for index in range(self._active_size):
            if index not in by_index:
                info = dict(self._last_infos[index], already_done=True)
                observations.append(self._last_obs[index])
                rewards.append(0.0)
                dones.append(True)
                infos.append(info)
                continue
            observation, reward, done, info = by_index[index]
            self._done[index] = done
            self._last_obs[index] = observation
            self._last_infos[index] = info
            observations.append(observation)
            rewards.append(reward)
            dones.append(done)
            infos.append(info)
        return observations, rewards, dones, infos

    def render(self, mode: str = "rgb_array", env_idx: int | None = None):
        if env_idx is not None:
            return self._ray.get(self.workers[env_idx].render.remote(mode))
        return self._ray.get(
            [self.workers[index].render.remote(mode) for index in range(self._active_size)]
        )

    def close(self):
        if self._closed:
            return
        self._ray.get([worker.close.remote() for worker in self.workers])
        for worker in self.workers:
            self._ray.kill(worker)
        self._closed = True


def build_robocasa_envs(
    *,
    seed: int = 0,
    env_num: int = 1,
    group_n: int = 1,
    mode: str = "text",
    resources_per_worker: Mapping[str, Any],
    is_train: bool = True,
    env_kwargs: Mapping[str, Any] | None = None,
):
    return RoboCasaVectorEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        mode=mode,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs or {},
    )


class RoboCasaEnvironment(BaseEnvironment[Any, str]):
    """Adapt one RoboCasa worker to the common environment contract."""

    def __init__(self, worker: Any) -> None:
        self._worker = worker
        self._active = False
        self._closed = False

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        if self._active or self._closed:
            raise RuntimeError("RoboCasa environment cannot be initialized in its current state")
        task_config = dict(context.task_payload or {})
        observation, info = self._worker.reset(context.seed or 0, task_config)
        self._active = True
        return EnvironmentInitResult(observation=observation, metadata=info)

    def step(self, action: str) -> EnvironmentTransition:
        if not self._active or self._closed:
            raise RuntimeError("RoboCasa environment must be active before step")
        commands, _, format_valid, env_valid = robocasa_projection(
            [action], return_validity_details=True
        )
        observation, reward, done, info = self._worker.step(commands[0])
        metadata = dict(info or {})
        success = bool(metadata.get("won", False)) if done else None
        reason = metadata.get("termination_reason") or ("success" if success else "task_terminated")
        if done:
            self._active = False
        return EnvironmentTransition(
            observation=observation,
            reward=reward,
            done=bool(done),
            success=success,
            response_format_valid=bool(format_valid[0]),
            env_action_valid=bool(env_valid[0]),
            termination_reason=str(reason) if done else None,
            metadata=metadata,
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        super().terminate(reason)
        self._active = False

    def close(self) -> None:
        if not self._closed:
            self._worker.close()
            self._active = False
            self._closed = True
