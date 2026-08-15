# Copyright 2026 TMLR Group

"""TEMPORARY COMPATIBILITY registry for Learning vector managers.

TODO(#174): remove when Learning consumes RolloutBatch and no longer calls
envs.reset()/envs.step(). This module is deliberately not a public API.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

from omegaconf import OmegaConf

from alphaapollo.common.environment.registry import (
    finite_float,
    integer,
    string_choice,
    value_or_default,
)


def make_envs(config):  # noqa: ANN001, ANN201
    """Build train/validation managers for a registered Learning environment."""

    if not isinstance(config.env.rollout.n, int):
        raise ValueError("config.env.rollout.n should be an integer")
    group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
    resources = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
    name = str(config.env.env_name).lower()

    if "search" in name:
        from alphaapollo.common.environment.search import build_search_envs, search_projection
        from alphaapollo.learning.temporary_environment.managers.search import (
            TemporarySearchEnvironmentManager,
        )

        train_raw = build_search_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
            env_config=config.env,
        )
        val_raw = build_search_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            is_train=False,
            env_config=config.env,
        )
        projection = partial(search_projection)
        return (
            TemporarySearchEnvironmentManager(train_raw, projection, config),
            TemporarySearchEnvironmentManager(val_raw, projection, config),
        )

    if "sokoban" in name:
        from alphaapollo.common.environment.sokoban import build_sokoban_envs, sokoban_projection
        from alphaapollo.learning.temporary_environment.managers.sokoban import (
            TemporarySokobanEnvironmentManager,
        )

        mode = string_choice(
            value_or_default(OmegaConf.select(config, "env.sokoban.mode"), "tiny_rgb_array"),
            name="env.sokoban.mode",
            choices={"tiny_rgb_array", "list", "state", "rgb_array"},
        )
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
        env_kwargs = {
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
        }
        train_raw = build_sokoban_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            mode=mode,
            resources_per_worker=resources,
            is_train=True,
            env_kwargs=env_kwargs,
        )
        val_raw = build_sokoban_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            mode=mode,
            resources_per_worker=resources,
            is_train=False,
            env_kwargs=env_kwargs,
        )
        projection = partial(sokoban_projection)
        return (
            TemporarySokobanEnvironmentManager(train_raw, projection, config),
            TemporarySokobanEnvironmentManager(val_raw, projection, config),
        )

    if "robocasa" in name:
        from alphaapollo.common.environment.robocasa import build_robocasa_envs, robocasa_projection
        from alphaapollo.learning.temporary_environment.managers.robocasa import (
            TemporaryRoboCasaEnvironmentManager,
        )

        mode = string_choice(
            value_or_default(OmegaConf.select(config, "env.robocasa.mode"), "text"),
            name="env.robocasa.mode",
            choices={"text", "rgb_array"},
        )
        render_backend = string_choice(
            value_or_default(OmegaConf.select(config, "env.robocasa.render_backend"), "egl"),
            name="env.robocasa.render_backend",
            choices={"egl", "glfw", "osmesa"},
        )
        env_kwargs = {
            "render_backend": render_backend,
            "max_internal_steps": integer(
                value_or_default(OmegaConf.select(config, "env.robocasa.max_internal_steps"), 2000),
                name="env.robocasa.max_internal_steps",
                minimum=1,
            ),
        }
        train_raw = build_robocasa_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            mode=mode,
            resources_per_worker=resources,
            is_train=True,
            env_kwargs=env_kwargs,
        )
        val_raw = build_robocasa_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            mode=mode,
            resources_per_worker=resources,
            is_train=False,
            env_kwargs=env_kwargs,
        )
        projection = partial(robocasa_projection)
        return (
            TemporaryRoboCasaEnvironmentManager(train_raw, projection, config),
            TemporaryRoboCasaEnvironmentManager(val_raw, projection, config),
        )

    if "alfworld" in name:
        from alphaapollo.common.environment.alfworld import alfworld_projection, build_alfworld_envs
        from alphaapollo.learning.temporary_environment.managers.alfworld import (
            TemporaryAlfWorldEnvironmentManager,
        )

        string_choice(
            value_or_default(OmegaConf.select(config, "env.alfworld.backend"), "textworld"),
            name="env.alfworld.backend",
            choices={"textworld", "tw", "alfredtwenv"},
        )
        config_path = OmegaConf.select(config, "env.alfworld.config_path")
        if not config_path:
            raise ValueError("ALFWorld requires env.alfworld.config_path")
        eval_dataset = string_choice(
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
        train_raw = build_alfworld_envs(
            str(config_path),
            config.env.seed,
            config.data.train_batch_size,
            group_n,
            resources,
            is_train=True,
            eval_dataset=eval_dataset,
            max_steps=config.env.max_steps,
            reward_scale=reward_scale,
        )
        val_raw = build_alfworld_envs(
            str(config_path),
            config.env.seed + 1000,
            config.data.val_batch_size,
            1,
            resources,
            is_train=False,
            eval_dataset=eval_dataset,
            max_steps=config.env.max_steps,
            reward_scale=reward_scale,
        )
        projection = partial(alfworld_projection)
        return (
            TemporaryAlfWorldEnvironmentManager(train_raw, projection, config),
            TemporaryAlfWorldEnvironmentManager(val_raw, projection, config),
        )

    if "webshop" in name:
        from alphaapollo.common.environment.webshop import build_webshop_envs, webshop_projection
        from alphaapollo.learning.temporary_environment.managers.webshop import (
            TemporaryWebShopEnvironmentManager,
        )

        train_raw = build_webshop_envs(
            seed=config.env.seed,
            env_num=config.data.train_batch_size,
            group_n=group_n,
            is_train=True,
            env_config=config.env,
            resources_per_worker=resources,
        )
        val_raw = build_webshop_envs(
            seed=config.env.seed + 1000,
            env_num=config.data.val_batch_size,
            group_n=1,
            is_train=False,
            env_config=config.env,
            resources_per_worker=resources,
        )
        projection = partial(webshop_projection)
        return (
            TemporaryWebShopEnvironmentManager(train_raw, projection, config),
            TemporaryWebShopEnvironmentManager(val_raw, projection, config),
        )

    raise ValueError(f"Environment {config.env.env_name} not supported")


# Intentionally no __all__: temporary compatibility code is not public API.
