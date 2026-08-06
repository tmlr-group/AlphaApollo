# Copyright 2026 TMLR Group

"""Learning-owned benchmark registry and vector-manager composition."""

from __future__ import annotations

from functools import partial

from omegaconf import OmegaConf

from alphaapollo.learning.environments.config_utils import (
    finite_float,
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

    if "alfworld" in name:
        from alphaapollo.learning.environments.alfworld import (
            AlfWorldEnvironmentManager,
            alfworld_projection,
            build_alfworld_envs,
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
            AlfWorldEnvironmentManager(train_raw, projection, config),
            AlfWorldEnvironmentManager(val_raw, projection, config),
        )

    if "webshop" in name:
        from alphaapollo.learning.environments.webshop import (
            WebShopEnvironmentManager,
            build_webshop_envs,
            webshop_projection,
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
            WebShopEnvironmentManager(train_raw, projection, config),
            WebShopEnvironmentManager(val_raw, projection, config),
        )

    raise ValueError(f"Environment {config.env.env_name} not supported")


__all__ = ["make_envs"]
