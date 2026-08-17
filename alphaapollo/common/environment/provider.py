"""Per-episode Environment factories backed by reusable worker pools.

The provider owns expensive benchmark resources.  Reasoning receives only an
``environment_factory(task)`` callback and creates one fresh ``BaseEnvironment``
wrapper per trajectory; it never depends on a vector reset/step API.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from numbers import Integral
from typing import Any

from omegaconf import OmegaConf

from alphaapollo.common.environment.alfworld import (
    AlfWorldEnvironment,
    build_alfworld_envs,
)
from alphaapollo.common.environment.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.common.environment.registry import (
    boolean,
    finite_float,
    integer,
    string_choice,
    value_or_default,
)
from alphaapollo.common.environment.search import SearchEnvironment, build_search_envs
from alphaapollo.common.environment.sokoban import (
    SokobanEnvironment,
    build_sokoban_envs,
    sokoban_action_text,
)
from alphaapollo.common.environment.webshop import (
    WebShopEnvironment,
    adapt_webshop_outcome,
    build_webshop_envs,
)
from alphaapollo.common.environment.webshop.projection import available_action_strings
from alphaapollo.common.prompts import resolve_prompt

_PROMPTS = {
    name: resolve_prompt(f"environments.{name}")
    for name in ("alfworld", "search", "sokoban", "webshop")
}


class EnvironmentProvider:
    """Own reusable resources and vend fresh single-episode Environments."""

    def __init__(
        self,
        pool: Any,
        builder: Callable[[int, Mapping[str, Any]], BaseEnvironment[Any, str]],
        *,
        prepare_batch: Callable[[int], Sequence[int | None]] | None = None,
    ) -> None:
        self._pool = pool
        self._builder = builder
        self._prepare_batch = prepare_batch
        self._closed = False

    def episode_seeds(
        self,
        payloads: Sequence[Mapping[str, Any]],
    ) -> tuple[int | None, ...]:
        """Advance the Environment seed stream, preserving explicit task seeds."""

        if self._closed:
            raise RuntimeError("cannot prepare a batch from a closed provider")
        active_size = len(payloads)
        if active_size < 0 or active_size > int(self._pool.batch_size):
            raise ValueError(
                f"active_size must be in [0, {self._pool.batch_size}], got {active_size}"
            )
        defaults = (
            tuple(self._prepare_batch(active_size))
            if self._prepare_batch is not None
            else (None,) * active_size
        )
        if len(defaults) != active_size:
            raise RuntimeError(
                "Environment batch preparation returned "
                f"{len(defaults)} seeds for {active_size} episodes"
            )
        seeds: list[int | None] = []
        for payload, default in zip(payloads, defaults, strict=True):
            seed = payload.get("task_seed", payload.get("seed", default))
            if seed is not None and (isinstance(seed, bool) or not isinstance(seed, Integral)):
                raise TypeError("Environment task seed must be an integer when provided")
            seeds.append(None if seed is None else int(seed))
        return tuple(seeds)

    def environment_factory(self, task: Any) -> BaseEnvironment[Any, str]:
        if self._closed:
            raise RuntimeError("cannot create an Environment from a closed provider")
        slot = int(getattr(task, "environment_slot", -1))
        if slot < 0 or slot >= int(self._pool.batch_size):
            raise ValueError(f"invalid environment_slot {slot}")
        payload = getattr(task, "environment_payload", {})
        if not isinstance(payload, Mapping):
            raise TypeError("task_payload must be a mapping")
        return self._builder(slot, payload)

    def close(self) -> None:
        if not self._closed:
            self._pool.close()
            self._closed = True


class _RayWorkerProxy:
    """Present a Ray actor handle as a synchronous non-owning worker."""

    def __init__(self, actor: Any, ray_module: Any) -> None:
        self._actor = actor
        self._ray = ray_module

    def __getattr__(self, name: str):
        remote_method = getattr(self._actor, name)

        def call(*args: Any, **kwargs: Any):
            return self._ray.get(remote_method.remote(*args, **kwargs))

        return call

    def close(self) -> None:
        """The provider owns and closes the actor pool."""


class _NonOwningProxy:
    """Forward calls without letting an episode close a pooled resource."""

    def __init__(self, resource: Any) -> None:
        self._resource = resource

    def __getattr__(self, name: str):
        return getattr(self._resource, name)

    def close(self) -> None:
        """The provider owns and closes the underlying resource."""


class _AlfWorldWorkerProxy(_RayWorkerProxy):
    def __init__(self, actor: Any, ray_module: Any, *, reward_scale: float) -> None:
        super().__init__(actor, ray_module)
        self._reward_scale = reward_scale

    def step(self, action: str):
        observation, _raw_reward, done, info = super().__getattr__("step")(action)
        metadata = dict(info or {})
        won = bool(metadata.get("won", False))
        metadata["won"] = won
        metadata.setdefault("data_source", "alfworld")
        return observation, self._reward_scale * float(won), done, metadata


class _WebShopClientProxy:
    def __init__(
        self,
        resource: Any,
        *,
        local: bool,
        default_goal: int,
        max_steps: int,
        reward_scale: float,
        success_threshold: float,
        binary_reward: bool,
    ) -> None:
        self._resource = resource
        self._local = local
        self._default_goal = default_goal
        self._max_steps = max_steps
        self._reward_scale = reward_scale
        self._success_threshold = success_threshold
        self._binary_reward = binary_reward
        self._steps = 0

    def reset(self, *, goal_idx: int | None, seed: int, split: str):
        self._steps = 0
        resolved_goal = self._default_goal if goal_idx is None else int(goal_idx)
        if self._local:
            return self._resource.reset(resolved_goal)
        return self._resource.reset(goal_idx=resolved_goal, seed=seed, split=split)

    def step(self, action: str):
        observation, raw_reward, done, info = self._resource.step(action)
        self._steps += 1
        metadata = dict(info or {})
        if self._steps >= self._max_steps and not done:
            done = True
            metadata["termination_reason"] = "max_steps"
        reward, metadata = adapt_webshop_outcome(
            raw_reward=raw_reward,
            done=done,
            info=metadata,
            success_threshold=self._success_threshold,
            reward_scale=self._reward_scale,
            binary_reward=self._binary_reward,
        )
        metadata.setdefault("data_source", "webshop")
        metadata.setdefault("available_actions", {})
        return observation, reward, done, metadata

    def close(self) -> None:
        """The provider owns and closes the underlying resource."""


class _PresentedEnvironment(BaseEnvironment[str, str]):
    """Add benchmark prompts/history around one canonical task Environment."""

    def __init__(self, inner: BaseEnvironment[Any, str], *, name: str, config: Any) -> None:
        self._inner = inner
        self._name = name
        self._config = config
        self._task = ""
        self._observation = ""
        self._history: list[tuple[str, str]] = []

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        result = self._inner.init(context)
        self._observation = str(result.observation)
        self._task = _task_description(self._name, self._observation, result.metadata)
        if self._name == "webshop":
            self._observation = _strip_webshop_task(self._observation, self._task)
        self._history = []
        return EnvironmentInitResult(
            observation=self._prompt(result.metadata, init=True),
            metadata=result.metadata,
            raw_observation=self._observation,
        )

    def step(self, action: str) -> EnvironmentTransition:
        previous = self._observation
        transition = self._inner.step(action)
        executed_action = transition.executed_action
        self._history.append((previous, self._history_action(executed_action)))
        self._observation = str(transition.observation)
        if self._name == "webshop":
            self._observation = _strip_webshop_task(self._observation, self._task)
        return EnvironmentTransition(
            observation=self._prompt(transition.metadata, init=False),
            reward=transition.reward,
            done=transition.done,
            success=transition.success,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason=transition.termination_reason,
            metadata=transition.metadata,
            previous_observation=previous,
            raw_observation=self._observation,
            executed_action=executed_action,
        )

    def _history_action(self, executed_action: Any) -> str:
        """Render an executed action without changing its canonical type."""

        if self._name == "sokoban":
            if isinstance(executed_action, bool) or not isinstance(executed_action, int):
                raise TypeError("Sokoban Environment must report an integer executed_action")
            return sokoban_action_text(executed_action)
        if not isinstance(executed_action, str):
            raise TypeError("task Environment must report a string executed_action")
        return executed_action

    def project_response(self, response: Any) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be text")
        return content

    def continuation_messages(self, response: Any, transition: Any):
        return (
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": str(transition.observation)},
        )

    def terminate(self, reason: str = "runtime_requested") -> None:
        self._inner.terminate(reason)

    def close(self) -> None:
        self._inner.close()

    def _prompt(self, metadata: Mapping[str, Any], *, init: bool) -> str:
        prompt = _PROMPTS[self._name]
        history_length = int(getattr(self._config.env, "history_length", 0))
        history = self._history[-history_length:] if history_length > 0 else []
        context = "\n".join(
            f"Observation: {observation}\nAction: {action}" for observation, action in history
        )
        if self._name == "search":
            if init or not history:
                return prompt.render_user(task_description=self._task)
            return prompt.render_continuation(
                task_description=self._task,
                memory_context=context,
                step_count=len(self._history),
            )
        if self._name == "sokoban":
            if init or not history:
                return prompt.render_user(current_observation=self._observation)
            return prompt.render_continuation(
                step_count=len(self._history),
                history_length=len(history),
                action_history=context,
                current_step=len(self._history) + 1,
                current_observation=self._observation,
            )
        if self._name == "alfworld":
            actions = "\n".join(
                f"- {action}"
                for action in metadata.get("admissible_commands", [])
                if action != "help"
            )
            if init or not history:
                return prompt.render_user(
                    current_observation=self._observation,
                    admissible_actions=actions,
                )
            return prompt.render_continuation(
                task_description=self._task,
                step_count=len(self._history),
                history_length=len(history),
                action_history=context,
                current_observation=self._observation,
                admissible_actions=actions,
            )
        available = "\n".join(
            f"- {action}"
            for action in available_action_strings(metadata.get("available_actions", {}))
        )
        observation_limit = integer(
            value_or_default(
                OmegaConf.select(self._config, "env.webshop.max_observation_chars"),
                12000,
            ),
            name="env.webshop.max_observation_chars",
            minimum=0,
        )
        observation = self._observation[:observation_limit]
        if init or not history:
            return prompt.render_user(
                task_description=self._task,
                current_observation=observation,
                available_actions=available,
            )
        history_limit = integer(
            value_or_default(OmegaConf.select(self._config, "env.webshop.max_history_chars"), 8000),
            name="env.webshop.max_history_chars",
            minimum=0,
        )
        return prompt.render_continuation(
            task_description=self._task,
            step_count=len(self._history),
            history_length=len(history),
            action_history="" if history_limit == 0 else context[-history_limit:],
            current_observation=observation,
            available_actions=available,
        )


def make_environment_providers(
    config: Any,
) -> tuple[EnvironmentProvider, EnvironmentProvider]:
    """Create train/validation providers without exposing vector APIs to callers."""

    group_n = integer(config.env.rollout.n, name="env.rollout.n", minimum=1)
    validation_repeats = integer(
        value_or_default(OmegaConf.select(config, "actor_rollout_ref.rollout.val_kwargs.n"), 1),
        name="actor_rollout_ref.rollout.val_kwargs.n",
        minimum=1,
    )
    return (
        _make_provider(
            config,
            is_train=True,
            env_num=int(config.data.train_batch_size),
            group_n=group_n,
        ),
        _make_provider(
            config,
            is_train=False,
            env_num=int(config.data.val_batch_size) * validation_repeats,
            group_n=1,
        ),
    )


def _make_provider(
    config: Any,
    *,
    is_train: bool,
    env_num: int,
    group_n: int,
) -> EnvironmentProvider:
    name = str(config.env.env_name).casefold()
    seed = int(config.env.seed) + (0 if is_train else 1000)
    resources = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
    if "search" in name:
        pool = build_search_envs(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            is_train=is_train,
            env_config=config.env,
        )

        def build(slot: int, payload: Mapping[str, Any]):
            del payload
            inner = SearchEnvironment(_NonOwningProxy(pool.sessions[slot]))
            return _PresentedEnvironment(inner, name="search", config=config)

        return EnvironmentProvider(pool, build)
    if "sokoban" in name:
        raw_dimensions = value_or_default(OmegaConf.select(config, "env.sokoban.dim_room"), [6, 6])
        if (
            not isinstance(raw_dimensions, Sequence)
            or isinstance(raw_dimensions, (str, bytes))
            or len(raw_dimensions) != 2
        ):
            raise ValueError("env.sokoban.dim_room must contain two positive integers")
        dimensions = tuple(
            integer(value, name="env.sokoban.dim_room", minimum=1) for value in raw_dimensions
        )
        mode = string_choice(
            value_or_default(OmegaConf.select(config, "env.sokoban.mode"), "tiny_rgb_array"),
            name="env.sokoban.mode",
            choices={"tiny_rgb_array", "list", "state", "rgb_array"},
        )
        pool = build_sokoban_envs(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            mode=mode,
            resources_per_worker=resources,
            is_train=is_train,
            env_kwargs={
                "dim_room": dimensions,
                "num_boxes": integer(
                    value_or_default(OmegaConf.select(config, "env.sokoban.num_boxes"), 1),
                    name="env.sokoban.num_boxes",
                    minimum=1,
                ),
                "max_steps": integer(config.env.max_steps, name="env.max_steps", minimum=1),
                "search_depth": integer(
                    value_or_default(OmegaConf.select(config, "env.sokoban.search_depth"), 30),
                    name="env.sokoban.search_depth",
                    minimum=1,
                ),
            },
        )

        def build(slot: int, payload: Mapping[str, Any]):
            del payload
            worker = _RayWorkerProxy(pool.workers[slot], pool._ray)
            inner = SokobanEnvironment(
                worker,
                require_think=_require_think(config, "sokoban"),
            )
            return _PresentedEnvironment(inner, name="sokoban", config=config)

        return EnvironmentProvider(
            pool,
            build,
            prepare_batch=lambda active_size: pool.next_group_seeds(active_size),
        )
    if "alfworld" in name:
        string_choice(
            value_or_default(OmegaConf.select(config, "env.alfworld.backend"), "textworld"),
            name="env.alfworld.backend",
            choices={"textworld", "tw", "alfredtwenv"},
        )
        config_path = OmegaConf.select(config, "env.alfworld.config_path")
        if not config_path:
            raise ValueError("ALFWorld requires env.alfworld.config_path")
        split = string_choice(
            value_or_default(
                OmegaConf.select(config, "env.alfworld.eval_dataset"),
                "eval_in_distribution",
            ),
            name="env.alfworld.eval_dataset",
            choices={"eval_in_distribution", "eval_out_of_distribution"},
        )
        reward_scale = finite_float(
            value_or_default(OmegaConf.select(config, "env.alfworld.reward_scale"), 1.0),
            name="env.alfworld.reward_scale",
            minimum=0.0,
        )
        pool = build_alfworld_envs(
            str(config_path),
            seed,
            env_num,
            group_n,
            resources,
            is_train=is_train,
            eval_dataset=split,
            max_steps=int(config.env.max_steps),
            reward_scale=reward_scale,
        )

        def build(slot: int, payload: Mapping[str, Any]):
            del payload
            worker = _AlfWorldWorkerProxy(pool.workers[slot], pool._ray, reward_scale=reward_scale)
            inner = AlfWorldEnvironment(
                worker,
                max_steps=int(config.env.max_steps),
                require_think=_require_think(config, "alfworld"),
            )
            return _PresentedEnvironment(inner, name="alfworld", config=config)

        return EnvironmentProvider(pool, build)
    if "webshop" in name:
        pool = build_webshop_envs(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            is_train=is_train,
            env_config=config.env,
            resources_per_worker=resources,
        )
        goals: list[int] = []
        local = hasattr(pool, "workers")
        resources_by_slot = pool.workers if local else pool.clients

        def prepare_batch(active_size: int) -> Sequence[int | None]:
            goals[:] = pool._sample_group_goals(active_size)
            next_group_seeds = getattr(pool, "next_group_seeds", None)
            if callable(next_group_seeds):
                return next_group_seeds(active_size)
            return (None,) * active_size

        def build(slot: int, payload: Mapping[str, Any]):
            del payload
            resource = resources_by_slot[slot]
            if local:
                resource = _RayWorkerProxy(resource, pool._ray)
            client = _WebShopClientProxy(
                resource,
                local=local,
                default_goal=int(goals[slot]),
                max_steps=int(pool.max_steps),
                reward_scale=float(pool.reward_scale),
                success_threshold=float(pool.success_threshold),
                binary_reward=bool(pool.binary_reward),
            )
            inner = WebShopEnvironment(
                client,
                require_think=_require_think(config, "webshop"),
                default_split=("train" if is_train else str(pool.eval_split)),
            )
            return _PresentedEnvironment(inner, name="webshop", config=config)

        return EnvironmentProvider(pool, build, prepare_batch=prepare_batch)
    raise ValueError(f"Environment {config.env.env_name} not supported")


def _task_description(name: str, observation: str, metadata: Mapping[str, Any]) -> str:
    if metadata.get("task"):
        return str(metadata["task"])
    if name == "alfworld" and "Your task is to:" in observation:
        return observation.split("Your task is to:", 1)[1].strip()
    if name == "webshop":
        parts = observation.split(" [SEP] ")
        if len(parts) >= 3 and parts[1].strip() == "Instruction:":
            return parts[2].strip()
    return observation.strip()


def _require_think(config: Any, name: str) -> bool:
    return boolean(
        value_or_default(OmegaConf.select(config, f"env.{name}.require_think"), True),
        name=f"env.{name}.require_think",
    )


def _strip_webshop_task(observation: str, task: str) -> str:
    parts = observation.split(" [SEP] ")
    try:
        task_index = parts.index(task)
    except ValueError:
        return observation
    return " [SEP] ".join(parts[task_index + 1 :]).strip()


__all__ = ["EnvironmentProvider", "make_environment_providers"]
