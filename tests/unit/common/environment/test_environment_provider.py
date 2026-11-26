"""Contracts for per-episode Environment providers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import alphaapollo.tool_execution.environments.provider as provider_module
from alphaapollo.tool_execution.environments import EnvironmentContext
from alphaapollo.tool_execution.environments.provider import EnvironmentProvider
from alphaapollo.tool_execution.environments.search import SearchEnvironment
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


def test_search_provider_vends_single_episode_environment(monkeypatch) -> None:
    pools = []

    class Session:
        def reset(self, payload):
            return payload["question"], {"data_source": "search", "won": False}

        def step(self, action):
            assert action == "<answer>Paris</answer>"
            return "", 1.0, True, {"data_source": "search", "won": True}

        def close(self):
            pass

    class Pool:
        def __init__(self, batch_size):
            self.batch_size = batch_size
            self.sessions = [Session() for _ in range(batch_size)]
            self.closed = False

        def close(self):
            self.closed = True

    def build_search_envs(**kwargs):
        pool = Pool(kwargs["env_num"] * kwargs["group_n"])
        pools.append(pool)
        return pool

    monkeypatch.setattr(provider_module, "build_search_envs", build_search_envs)
    config = OmegaConf.create(
        {
            "env": {
                "env_name": "search",
                "seed": 7,
                "max_steps": 3,
                "history_length": 1,
                "rollout": {"n": 2},
                "resources_per_worker": {"num_cpus": 0.1},
                "search": {"search_url": "http://unused"},
            },
        }
    )
    train = provider_module.make_environment_provider(
        config.env,
        is_train=True,
        env_num=1,
        group_n=2,
    )
    assert [pool.batch_size for pool in pools] == [2]

    environment = train.environment_factory(
        SimpleNamespace(
            environment_slot=0,
            task_payload={"question": "Capital?", "ground_truth": "Paris"},
        )
    )
    initial = environment.init(
        EnvironmentContext(
            session_id="episode",
            actor="policy",
            user_prompt="Capital?",
            task_payload={"question": "Capital?", "ground_truth": "Paris"},
        )
    )
    transition = environment.step("<think>done</think><answer>Paris</answer>")

    assert "Capital?" in initial.observation
    assert transition.done is True
    assert transition.success is True
    train.close()
    assert all(pool.closed for pool in pools)


@pytest.mark.parametrize(
    ("raw_action", "executed_action"),
    [
        ("<think>find it</think><search>place</search>", "<search>place</search>"),
        ("<search>first</search><search>second</search>", "<search>first</search>"),
        ("this is not a search action", ""),
    ],
)
def test_presented_environment_preserves_raw_observations_and_executed_action(
    raw_action: str,
    executed_action: str,
) -> None:
    class Session:
        def __init__(self) -> None:
            self.actions = []

        def reset(self, payload):
            return payload["question"], {"data_source": "search", "won": False}

        def step(self, action):
            self.actions.append(action)
            return (
                "retrieved evidence",
                0.0,
                False,
                {
                    "data_source": "search",
                    "won": False,
                },
            )

        def close(self):
            pass

    session = Session()
    environment = provider_module._PresentedEnvironment(
        SearchEnvironment(session),
        name="search",
        env_config=OmegaConf.create({"history_length": 1}),
    )
    initial = environment.init(
        EnvironmentContext(
            session_id="episode",
            actor="policy",
            user_prompt="Find the place",
            task_payload={"question": "Find the place"},
        )
    )
    transition = environment.step(raw_action)

    assert initial.raw_observation == "Find the place"
    assert session.actions == [executed_action]
    assert transition.executed_action == executed_action
    assert transition.previous_observation == "Find the place"
    assert transition.raw_observation == "retrieved evidence"
    assert transition.metadata["environment_name"] == "search"
    assert f"Action: {executed_action}\n" in transition.observation
    if raw_action != executed_action:
        assert raw_action not in transition.observation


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


def test_alfworld_provider_rejects_invalid_backend() -> None:
    config = _provider_config("alfworld")
    config.env.alfworld.backend = ""

    with pytest.raises(ValueError, match="backend"):
        provider_module.make_environment_provider(
            config.env,
            is_train=True,
            env_num=1,
            group_n=1,
        )
