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

from alphaapollo.prompts import resolve_prompt
from alphaapollo.tool_execution.environments.alfworld import (
    AlfWorldEnvironment,
    build_alfworld_envs,
)
from alphaapollo.tool_execution.environments.base import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)
from alphaapollo.tool_execution.environments.registry import (
    _WEBSHOP_RETIRED,
    boolean,
    finite_float,
    integer,
    string_choice,
    value_or_default,
)
from alphaapollo.tool_execution.environments.search import SearchEnvironment, build_search_envs
from alphaapollo.tool_execution.environments.sokoban import (
    SokobanEnvironment,
    build_sokoban_envs,
    sokoban_action_text,
)

_PROMPTS = {
    name: resolve_prompt(f"environments.{name}") for name in ("alfworld", "search", "sokoban")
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
        payload = getattr(task, "task_payload", {})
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


class _PresentedEnvironment(BaseEnvironment[str, str]):
    """Add benchmark prompts/history around one canonical task Environment."""

    def __init__(self, inner: BaseEnvironment[Any, str], *, name: str, env_config: Any) -> None:
        self._inner = inner
        self._name = name
        self._env_config = env_config
        self._task = ""
        self._observation = ""
        self._history: list[tuple[str, str]] = []

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        result = self._inner.init(context)
        metadata = dict(result.metadata)
        metadata["environment_name"] = self._name
        self._observation = str(result.observation)
        self._task = _task_description(self._name, self._observation, metadata)
        self._history = []
        return EnvironmentInitResult(
            observation=self._prompt(metadata, init=True),
            metadata=metadata,
            raw_observation=self._observation,
        )

    def step(self, action: str) -> EnvironmentTransition:
        previous = self._observation
        transition = self._inner.step(action)
        metadata = dict(transition.metadata)
        metadata["environment_name"] = self._name
        executed_action = transition.executed_action
        self._history.append((previous, self._history_action(executed_action)))
        self._observation = str(transition.observation)
        return EnvironmentTransition(
            observation=self._prompt(metadata, init=False),
            reward=transition.reward,
            done=transition.done,
            success=transition.success,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason=transition.termination_reason,
            metadata=metadata,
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
        history_length = int(getattr(self._env_config, "history_length", 0))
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
        actions = "\n".join(
            f"- {action}" for action in metadata.get("admissible_commands", []) if action != "help"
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


def make_environment_provider(
    env_config: Any,
    *,
    is_train: bool,
    env_num: int,
    group_n: int,
) -> EnvironmentProvider:
    """Create one benchmark provider from explicit Common Environment settings."""

    name = str(env_config.env_name).casefold()
    seed = int(env_config.seed) + (0 if is_train else 1000)
    resources = OmegaConf.to_container(env_config.resources_per_worker, resolve=True)
    if "search" in name:
        pool = build_search_envs(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            is_train=is_train,
            env_config=env_config,
        )

        def build(slot: int, payload: Mapping[str, Any]):
            del payload
            inner = SearchEnvironment(_NonOwningProxy(pool.sessions[slot]))
            return _PresentedEnvironment(inner, name="search", env_config=env_config)

        return EnvironmentProvider(pool, build)
    if "sokoban" in name:
        raw_dimensions = value_or_default(OmegaConf.select(env_config, "sokoban.dim_room"), [6, 6])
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
            value_or_default(OmegaConf.select(env_config, "sokoban.mode"), "tiny_rgb_array"),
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
                    value_or_default(OmegaConf.select(env_config, "sokoban.num_boxes"), 1),
                    name="env.sokoban.num_boxes",
                    minimum=1,
                ),
                "max_steps": integer(env_config.max_steps, name="env.max_steps", minimum=1),
                "search_depth": integer(
                    value_or_default(OmegaConf.select(env_config, "sokoban.search_depth"), 30),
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
                require_think=_require_think(env_config, "sokoban"),
            )
            return _PresentedEnvironment(inner, name="sokoban", env_config=env_config)

        return EnvironmentProvider(
            pool,
            build,
            prepare_batch=lambda active_size: pool.next_group_seeds(active_size),
        )
    if "alfworld" in name:
        string_choice(
            value_or_default(OmegaConf.select(env_config, "alfworld.backend"), "textworld"),
            name="env.alfworld.backend",
            choices={"textworld", "tw", "alfredtwenv"},
        )
        config_path = OmegaConf.select(env_config, "alfworld.config_path")
        if not config_path:
            raise ValueError("ALFWorld requires env.alfworld.config_path")
        split = string_choice(
            value_or_default(
                OmegaConf.select(env_config, "alfworld.eval_dataset"),
                "eval_in_distribution",
            ),
            name="env.alfworld.eval_dataset",
            choices={"eval_in_distribution", "eval_out_of_distribution"},
        )
        reward_scale = finite_float(
            value_or_default(OmegaConf.select(env_config, "alfworld.reward_scale"), 1.0),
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
            max_steps=int(env_config.max_steps),
            reward_scale=reward_scale,
        )

        def build(slot: int, payload: Mapping[str, Any]):
            del payload
            worker = _AlfWorldWorkerProxy(pool.workers[slot], pool._ray, reward_scale=reward_scale)
            inner = AlfWorldEnvironment(
                worker,
                max_steps=int(env_config.max_steps),
                require_think=_require_think(env_config, "alfworld"),
            )
            return _PresentedEnvironment(inner, name="alfworld", env_config=env_config)

        return EnvironmentProvider(pool, build)
    if "webshop" in name:
        raise ValueError(_WEBSHOP_RETIRED)
    raise ValueError(f"Environment {env_config.env_name} not supported")


def _task_description(name: str, observation: str, metadata: Mapping[str, Any]) -> str:
    if metadata.get("task"):
        return str(metadata["task"])
    if name == "alfworld" and "Your task is to:" in observation:
        return observation.split("Your task is to:", 1)[1].strip()
    return observation.strip()


def _require_think(env_config: Any, name: str) -> bool:
    return boolean(
        value_or_default(OmegaConf.select(env_config, f"{name}.require_think"), True),
        name=f"env.{name}.require_think",
    )


__all__ = ["EnvironmentProvider", "make_environment_provider"]
