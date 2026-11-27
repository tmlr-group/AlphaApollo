"""Contracts for per-episode Environment providers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import alphaapollo.tool_execution.environments.provider as provider_module
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.provider import EnvironmentProvider
from alphaapollo.tool_execution.environments.sokoban import SokobanEnvironment


class _Pool:
    batch_size = 2

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_provider_vends_distinct_environments_by_explicit_slot() -> None:
    pool = _Pool()
    provider = EnvironmentProvider(
        pool,
        lambda slot, payload: SimpleNamespace(slot=slot, payload=dict(payload)),
    )

    first = provider.environment_factory(
        SimpleNamespace(environment_slot=0, task_payload={"case": 1})
    )
    second = provider.environment_factory(
        SimpleNamespace(environment_slot=1, task_payload={"case": 2})
    )

    assert first is not second
    assert (first.slot, first.payload) == (0, {"case": 1})
    assert (second.slot, second.payload) == (1, {"case": 2})


def test_provider_prepares_one_environment_seed_stream_per_batch() -> None:
    reset_count = 0

    def prepare(active_size: int):
        nonlocal reset_count
        reset_count += 1
        return [100 + reset_count] * active_size

    provider = EnvironmentProvider(_Pool(), lambda slot, payload: object(), prepare_batch=prepare)

    assert provider.episode_seeds([{}, {}]) == (101, 101)
    assert provider.episode_seeds([{"task_seed": 7}, {"seed": 8}]) == (7, 8)

    with pytest.raises(ValueError, match="active_size"):
        provider.episode_seeds([{}, {}, {}])


def test_provider_owns_pool_lifecycle() -> None:
    pool = _Pool()
    provider = EnvironmentProvider(pool, lambda slot, payload: object())

    provider.close()
    provider.close()

    assert pool.closed is True
    with pytest.raises(RuntimeError, match="closed provider"):
        provider.environment_factory(SimpleNamespace(environment_slot=0, task_payload={}))


@pytest.mark.parametrize("slot", [-1, 2])
def test_provider_rejects_slots_outside_the_pool(slot: int) -> None:
    provider = EnvironmentProvider(_Pool(), lambda index, payload: object())

    with pytest.raises(ValueError, match="environment_slot"):
        provider.environment_factory(SimpleNamespace(environment_slot=slot, task_payload={}))


@pytest.mark.parametrize("name", ["webshop", "WebShop", "webshop_local"])
def test_provider_refuses_retired_webshop_configs(name: str) -> None:
    config = OmegaConf.create({"env_name": name, "seed": 7, "resources_per_worker": {}})

    with pytest.raises(ValueError, match="WebShop has been retired"):
        provider_module.make_environment_provider(config, is_train=True, env_num=1, group_n=1)


def test_presented_sokoban_keeps_integer_action_and_renders_direction_history() -> None:
    class Worker:
        def __init__(self) -> None:
            self.actions = []

        def reset(self, seed):
            assert seed == 7
            return "initial board", {"data_source": "sokoban", "won": False}

        def step(self, action):
            self.actions.append(action)
            return "next board", 0.0, False, {"data_source": "sokoban", "won": False}

        def close(self):
            pass

    worker = Worker()
    environment = provider_module._PresentedEnvironment(
        SokobanEnvironment(worker),
        name="sokoban",
        env_config=OmegaConf.create({"history_length": 1}),
    )
    environment.init(
        EnvironmentContext(
            session_id="episode",
            actor="policy",
            seed=7,
            user_prompt="Solve the puzzle",
        )
    )
    raw_action = "<think>move toward the box</think><action>up</action>"
    transition = environment.step(raw_action)

    assert worker.actions == [1]
    assert transition.executed_action == 1
    assert transition.metadata["environment_name"] == "sokoban"
    assert "Action: Up\n" in transition.observation
    assert raw_action not in transition.observation


def _provider_config(name: str):
    return OmegaConf.create(
        {
            "data": {"train_batch_size": 1, "val_batch_size": 1},
            "env": {
                "env_name": name,
                "seed": 0,
                "max_steps": 3,
                "history_length": 1,
                "rollout": {"n": 1},
                "resources_per_worker": {"num_cpus": 0.1},
                "sokoban": {"dim_room": [6, 6]},
                "alfworld": {
                    "backend": "textworld",
                    "config_path": "/tmp/alfworld.yaml",
                },
            },
        }
    )


@pytest.mark.parametrize("dimensions", ["66", [6], [6, 6, 6]])
def test_sokoban_provider_rejects_invalid_room_shape(dimensions) -> None:
    config = _provider_config("sokoban")
    config.env.sokoban.dim_room = dimensions

    with pytest.raises(ValueError, match="dim_room"):
        provider_module.make_environment_provider(
            config.env,
            is_train=True,
            env_num=1,
            group_n=1,
        )
