"""Contracts for per-episode Environment providers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from alphaapollo.common.environment import EnvironmentContext
import alphaapollo.common.environment.provider as provider_module
from alphaapollo.common.environment.provider import EnvironmentProvider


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
        SimpleNamespace(metadata={"environment_slot": 0, "task_payload": {"case": 1}})
    )
    second = provider.environment_factory(
        SimpleNamespace(metadata={"environment_slot": 1, "task_payload": {"case": 2}})
    )

    assert first is not second
    assert (first.slot, first.payload) == (0, {"case": 1})
    assert (second.slot, second.payload) == (1, {"case": 2})


def test_provider_owns_pool_lifecycle() -> None:
    pool = _Pool()
    provider = EnvironmentProvider(pool, lambda slot, payload: object())

    provider.close()
    provider.close()

    assert pool.closed is True
    with pytest.raises(RuntimeError, match="closed provider"):
        provider.environment_factory(
            SimpleNamespace(metadata={"environment_slot": 0, "task_payload": {}})
        )


@pytest.mark.parametrize("slot", [-1, 2])
def test_provider_rejects_slots_outside_the_pool(slot: int) -> None:
    provider = EnvironmentProvider(_Pool(), lambda index, payload: object())

    with pytest.raises(ValueError, match="environment_slot"):
        provider.environment_factory(
            SimpleNamespace(metadata={"environment_slot": slot, "task_payload": {}})
        )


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
            "data": {"train_batch_size": 1, "val_batch_size": 1},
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
    train, validation = provider_module.make_environment_providers(config)
    assert [pool.batch_size for pool in pools] == [2, 1]

    environment = train.environment_factory(
        SimpleNamespace(
            metadata={
                "environment_slot": 0,
                "task_payload": {"question": "Capital?", "ground_truth": "Paris"},
            }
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
    validation.close()
    assert all(pool.closed for pool in pools)
