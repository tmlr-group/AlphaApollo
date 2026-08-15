"""GPU-free contract tests for the ALFWorld and WebShop registrations."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

from alphaapollo.common.environment.alfworld import alfworld_projection
from alphaapollo.common.environment.webshop import (
    WebShopClient,
    WebShopLocalVectorEnv,
    WebShopVectorEnv,
    adapt_webshop_outcome,
    build_webshop_envs,
    resolve_success_threshold,
    webshop_projection,
)
from alphaapollo.learning.temporary_environment.managers.alfworld import (
    TemporaryAlfWorldEnvironmentManager,
)
from alphaapollo.learning.temporary_environment.managers.webshop import (
    TemporaryWebShopEnvironmentManager,
)


def test_alfworld_example_config_uses_portable_data_root():
    config_path = (
        Path(__file__).resolve().parents[2]
        / "examples/_unowned/configs/environments/alfworld_textworld.yaml"
    )
    config_text = config_path.read_text(encoding="utf-8")

    assert "/home/" not in config_text
    assert config_text.count("$ALFWORLD_DATA/") == 5


def _config(env_name: str):
    return OmegaConf.create(
        {
            "data": {"train_batch_size": 2, "val_batch_size": 1},
            "env": {
                "env_name": env_name,
                "seed": 7,
                "max_steps": 3,
                "history_length": 2,
                "rollout": {"n": 2},
                "resources_per_worker": {"num_cpus": 1},
                "alfworld": {
                    "backend": "textworld",
                    "config_path": "/tmp/alfworld.yaml",
                    "require_think": True,
                },
                "webshop": {
                    "endpoint": "http://webshop.test",
                    "require_think": True,
                    "num_goals": 2000,
                },
            },
        }
    )


def test_alfworld_projection_validates_admissible_actions_without_mutating_input():
    responses = ["<think>open it</think><action>OPEN FRIDGE 1</action>"]
    original = list(responses)

    actions, valids = alfworld_projection(
        responses,
        action_pools=[["look", "open fridge 1"]],
    )

    assert responses == original
    assert actions == ["open fridge 1"]
    assert valids == [1]
    assert alfworld_projection(
        ["<think>guess</think><action>open oven 1</action>"],
        action_pools=[["look"]],
    )[1] == [0]
    assert alfworld_projection(
        ["<action>look</action>"],
        action_pools=[["look"]],
    )[1] == [0]

    actions, combined, format_valid, env_valid = alfworld_projection(
        ["<action>look</action>", "<think>guess</think><action>open oven 1</action>"],
        action_pools=[["look"], ["look"]],
        return_validity_details=True,
    )
    assert actions == ["look", "open oven 1"]
    assert combined == [0, 0]
    assert format_valid == [0, 1]
    assert env_valid == [1, 0]


def test_webshop_projection_preserves_search_text_and_canonicalizes_clicks():
    available = {"has_search_bar": True, "clickables": ["Red Cotton Shirt"]}

    actions, valids = webshop_projection(
        [
            "<think>search</think><action>Search[USB-C Hub]</action>",
            "<think>select</think><action>Click[red cotton shirt]</action>",
        ],
        available_actions=[available, available],
    )

    assert actions == ["search[USB-C Hub]", "click[Red Cotton Shirt]"]
    assert valids == [1, 1]
    assert webshop_projection(
        ["<think>bad</think><action>click[missing]</action>"],
        available_actions=[available],
    )[1] == [0]

    actions, combined, format_valid, env_valid = webshop_projection(
        [
            "<action>Search[USB-C Hub]</action>",
            "<think>bad</think><action>click[missing]</action>",
        ],
        available_actions=[available, available],
        return_validity_details=True,
    )
    assert actions == ["search[USB-C Hub]", "click[missing]"]
    assert combined == [0, 0]
    assert format_valid == [0, 1]
    assert env_valid == [1, 0]


class _FakeAlfWorldEnv:
    admissible_commands = [["look", "open fridge 1"]]

    def reset(self, kwargs=None):
        del kwargs
        return ["Kitchen. Your task is to: put an apple in the fridge"], [
            {
                "admissible_commands": list(self.admissible_commands[0]),
                "extra.gamefile": "pick_and_place/game.z8",
                "won": False,
            }
        ]

    def step(self, actions):
        assert actions == ["open fridge 1"]
        self.admissible_commands = [["look", "take apple 1 from table 1"]]
        return (
            ["The fridge is open."],
            [0.0],
            [False],
            [{"admissible_commands": list(self.admissible_commands[0]), "won": False}],
        )


def test_alfworld_manager_builds_prompt_and_tracks_action_validity():
    manager = TemporaryAlfWorldEnvironmentManager(
        _FakeAlfWorldEnv(),
        alfworld_projection,
        _config("alfworld"),
    )

    observations, _ = manager.reset()
    assert "open fridge 1" in observations["text"][0]
    next_observations, rewards, dones, infos = manager.step(
        ["<think>open it</think><action>open fridge 1</action>"]
    )

    assert "The fridge is open." in next_observations["anchor"][0]
    np.testing.assert_array_equal(rewards, [0.0])
    np.testing.assert_array_equal(dones, [False])
    assert infos[0]["is_action_valid"] == 1
    assert infos[0]["is_response_format_valid"] == 1
    assert infos[0]["is_env_action_valid"] == 1
    assert infos[0]["extra.gamefile"] == "pick_and_place/game.z8"


def test_alfworld_manager_requires_boolean_require_think():
    config = _config("alfworld")
    config.env.alfworld.require_think = "false"
    manager = TemporaryAlfWorldEnvironmentManager(_FakeAlfWorldEnv(), alfworld_projection, config)
    manager.reset()

    with pytest.raises(ValueError, match="require_think"):
        manager.step(["<action>open fridge 1</action>"])

    config.env.alfworld.require_think = False
    manager = TemporaryAlfWorldEnvironmentManager(_FakeAlfWorldEnv(), alfworld_projection, config)
    manager.reset()
    _, _, _, infos = manager.step(["<action>open fridge 1</action>"])
    assert infos[0]["is_response_format_valid"] == 1


class _FakeWebShopEnv:
    def reset(self, kwargs=None):
        del kwargs
        return ["WebShop [SEP] Instruction: [SEP] buy a red shirt [SEP] Search"], [
            {
                "available_actions": {
                    "has_search_bar": True,
                    "clickables": ["Red Cotton Shirt"],
                },
                "won": False,
            }
        ]

    def step(self, actions):
        assert actions == ["click[Red Cotton Shirt]"]
        return (
            ["Item page"],
            [1.0],
            [True],
            [
                {
                    "available_actions": {"has_search_bar": False, "clickables": ["Buy Now"]},
                    "task_score": 1.0,
                    "won": True,
                }
            ],
        )


def test_webshop_manager_builds_prompt_and_tracks_action_validity():
    manager = TemporaryWebShopEnvironmentManager(
        _FakeWebShopEnv(),
        webshop_projection,
        _config("webshop"),
    )

    observations, _ = manager.reset()
    assert "buy a red shirt" in observations["text"][0]
    assert "search[<query>]" in observations["text"][0]
    _, rewards, dones, infos = manager.step(
        ["<think>select it</think><action>click[red cotton shirt]</action>"]
    )

    np.testing.assert_array_equal(rewards, [1.0])
    np.testing.assert_array_equal(dones, [True])
    assert infos[0]["is_action_valid"] == 1
    assert infos[0]["is_response_format_valid"] == 1
    assert infos[0]["is_env_action_valid"] == 1


def test_webshop_manager_requires_boolean_require_think():
    config = _config("webshop")
    config.env.webshop.require_think = "false"
    manager = TemporaryWebShopEnvironmentManager(_FakeWebShopEnv(), webshop_projection, config)
    manager.reset()

    with pytest.raises(ValueError, match="require_think"):
        manager.step(["<action>click[red cotton shirt]</action>"])

    config.env.webshop.require_think = False
    manager = TemporaryWebShopEnvironmentManager(_FakeWebShopEnv(), webshop_projection, config)
    manager.reset()
    _, _, _, infos = manager.step(["<action>click[red cotton shirt]</action>"])
    assert infos[0]["is_response_format_valid"] == 1


def test_webshop_manager_honors_zero_prompt_limits():
    config = _config("webshop")
    config.env.history_length = 1
    config.env.webshop.max_observation_chars = 0
    config.env.webshop.max_history_chars = 0
    manager = TemporaryWebShopEnvironmentManager(
        _FakeWebShopEnv(),
        webshop_projection,
        config,
    )

    observations, _ = manager.reset()
    assert "Current page observation:\n\n\nAvailable actions:" in observations["text"][0]

    next_observations, _, _, _ = manager.step(
        ["<think>select it</think><action>click[red cotton shirt]</action>"]
    )
    assert (
        "interaction(s) are:\n\n\nCurrent page observation:\n\n\nAvailable actions:"
        in next_observations["text"][0]
    )


def test_webshop_client_implements_session_protocol():
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def transport(method, path, payload):
        calls.append((method, path, payload))
        if path == "/sessions":
            return {
                "session_id": "session/1",
                "observation": "Search",
                "available_actions": {"has_search_bar": True, "clickables": []},
            }
        if path.endswith("/step"):
            return {
                "observation": "Results",
                "reward": 0.5,
                "done": False,
                "task_score": 0.5,
            }
        return {}

    client = WebShopClient("http://webshop.test/", transport=transport)
    observation, info = client.reset(goal_idx=10, seed=3, split="test")
    assert observation == "Search"
    assert info["available_actions"]["has_search_bar"] is True
    assert client.step("search[USB-C Hub]")[:3] == ("Results", 0.5, False)
    client.close()

    assert calls == [
        ("POST", "/sessions", {"seed": 3, "split": "test", "goal_idx": 10}),
        ("POST", "/sessions/session%2F1/step", {"action": "search[USB-C Hub]"}),
        ("DELETE", "/sessions/session%2F1", None),
    ]


def test_webshop_client_retains_session_when_close_fails_for_retry():
    delete_attempts = 0

    def transport(method, path, payload):
        nonlocal delete_attempts
        if method == "POST":
            return {"session_id": "session-1", "observation": "Search"}
        delete_attempts += 1
        if delete_attempts == 1:
            raise RuntimeError("temporary delete failure")
        return {}

    client = WebShopClient("http://webshop.test/", transport=transport)
    client.reset(goal_idx=None, seed=0, split="test")

    with pytest.raises(RuntimeError, match="temporary delete failure"):
        client.close()
    assert client.session_id == "session-1"

    client.close()
    assert client.session_id is None
    assert delete_attempts == 2


def test_webshop_http_transport_accepts_empty_delete_response(monkeypatch):
    client_module = importlib.import_module("alphaapollo.common.environment.webshop.client")

    class EmptyResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b""

    monkeypatch.setattr(client_module, "urlopen", lambda request, timeout: EmptyResponse())
    client = WebShopClient("http://webshop.test")
    assert client._http_request("DELETE", "/sessions/1", None) == {}


class _FakeWebShopClient:
    def __init__(self, endpoint, *, timeout):
        self.endpoint = endpoint
        self.timeout = timeout
        self.step_calls = 0

    def reset(self, *, goal_idx, seed, split):
        return f"goal {goal_idx}", {
            "goal_idx": goal_idx,
            "seed": seed,
            "split": split,
            "available_actions": {"has_search_bar": True, "clickables": []},
        }

    def step(self, action):
        self.step_calls += 1
        return action, 1.0, True, {"task_score": 1.0, "won": True}

    def close(self):
        return None


# Deliberately differs from the verl-agent/default full-score threshold (1.0)
# so the contract tests catch either backend hard-coding its own success rule.
_NONDEFAULT_SUCCESS_THRESHOLD = 0.8


class _ThresholdWebShopClient(_FakeWebShopClient):
    def step(self, action):
        self.step_calls += 1
        if self.endpoint.endswith("passing"):
            return action, 0.8, True, {"task_score": 0.8, "won": False}
        return action, 0.7, True, {"task_score": 0.7, "won": True}


class _ImmediateRemoteMethod:
    def __init__(self, result):
        self.result = result

    def remote(self, _action):
        return self.result


class _LocalWorkerStub:
    def __init__(self, result):
        self.step = _ImmediateRemoteMethod(result)


class _ImmediateRay:
    @staticmethod
    def get(values):
        return values


def test_webshop_success_contract_ignores_backend_won_and_honors_threshold():
    assert resolve_success_threshold(0.0) == 0.0
    with pytest.raises(ValueError, match="success_threshold"):
        resolve_success_threshold(1.1)

    reward, info = adapt_webshop_outcome(
        raw_reward=0.8,
        done=True,
        info={"task_score": 0.8, "won": False},
        success_threshold=_NONDEFAULT_SUCCESS_THRESHOLD,
        reward_scale=1.0,
        binary_reward=True,
    )
    assert reward == 1.0
    assert info["won"] is True

    reward, info = adapt_webshop_outcome(
        raw_reward=0.7,
        done=True,
        info={"task_score": 0.7, "won": True},
        success_threshold=_NONDEFAULT_SUCCESS_THRESHOLD,
        reward_scale=1.0,
        binary_reward=True,
    )
    assert reward == 0.0
    assert info["won"] is False

    reward, info = adapt_webshop_outcome(
        raw_reward=0.7,
        done=True,
        info={"task_score": 0.7, "won": True},
        success_threshold=_NONDEFAULT_SUCCESS_THRESHOLD,
        reward_scale=10.0,
        binary_reward=False,
    )
    assert reward == 0.7
    assert info["won"] is False


def test_webshop_service_uses_backend_agnostic_success_contract():
    config = _config("webshop").env
    config.webshop.endpoints = [
        "http://webshop.test/passing",
        "http://webshop.test/failing",
    ]
    config.webshop.success_threshold = _NONDEFAULT_SUCCESS_THRESHOLD
    env = WebShopVectorEnv(
        seed=11,
        env_num=2,
        group_n=1,
        is_train=True,
        env_config=config,
        client_factory=_ThresholdWebShopClient,
    )
    try:
        env.reset()
        _, rewards, dones, infos = env.step(["search[x]", "search[y]"])
        assert rewards == [1.0, 0.0]
        assert dones == [True, True]
        assert [info["won"] for info in infos] == [True, False]
    finally:
        env.close()


def test_webshop_service_honors_zero_reward_scale():
    config = _config("webshop").env
    config.webshop.endpoints = "http://webshop.test/passing"
    config.webshop.reward_scale = 0.0
    config.webshop.success_threshold = _NONDEFAULT_SUCCESS_THRESHOLD
    config.webshop.timeout = 0.25
    config.webshop.max_workers = 1
    env = WebShopVectorEnv(
        seed=11,
        env_num=1,
        group_n=1,
        is_train=True,
        env_config=config,
        client_factory=_ThresholdWebShopClient,
    )
    try:
        env.reset()
        _, rewards, dones, infos = env.step(["search[x]"])
        assert env.clients[0].timeout == 0.25
        assert rewards == [0.0]
        assert dones == [True]
        assert infos[0]["won"] is True
    finally:
        env.close()


def test_webshop_service_raw_reward_does_not_imply_success():
    config = _config("webshop").env
    config.webshop.endpoints = "http://webshop.test/failing"
    config.webshop.binary_reward = False
    config.webshop.reward_scale = 10.0
    config.webshop.success_threshold = _NONDEFAULT_SUCCESS_THRESHOLD
    env = WebShopVectorEnv(
        seed=11,
        env_num=1,
        group_n=1,
        is_train=True,
        env_config=config,
        client_factory=_ThresholdWebShopClient,
    )
    try:
        env.reset()
        _, rewards, dones, infos = env.step(["search[x]"])
        assert rewards == [0.7]
        assert dones == [True]
        assert infos[0]["won"] is False
    finally:
        env.close()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("timeout", 0),
        ("max_workers", 0),
        ("num_goals", 0),
        ("reward_scale", -1),
        ("eval_split", ""),
        ("binary_reward", "false"),
    ],
)
def test_webshop_service_rejects_invalid_falsy_config(key, value):
    config = _config("webshop").env
    OmegaConf.update(config.webshop, key, value)

    with pytest.raises(ValueError, match=key):
        WebShopVectorEnv(
            seed=11,
            env_num=1,
            group_n=1,
            is_train=True,
            env_config=config,
            client_factory=_FakeWebShopClient,
        )


@pytest.mark.parametrize(
    ("binary_reward", "expected_rewards"),
    [
        (True, [1.0, 0.0]),
        (False, [0.8, 0.7]),
    ],
)
def test_webshop_local_applies_success_contract_after_max_step_termination(
    binary_reward, expected_rewards
):
    env = object.__new__(WebShopLocalVectorEnv)
    env._ray = _ImmediateRay()
    env._active_size = 2
    env._done = np.zeros(2, dtype=bool)
    env._step_counts = np.zeros(2, dtype=np.int32)
    env._last_obs = ["", ""]
    env._last_infos = [{}, {}]
    env.max_steps = 1
    env.reward_scale = 1.0
    env.success_threshold = _NONDEFAULT_SUCCESS_THRESHOLD
    env.binary_reward = binary_reward
    env.workers = [
        _LocalWorkerStub(("passing", 0.8, False, {"task_score": 0.8, "won": False})),
        _LocalWorkerStub(("failing", 0.7, False, {"task_score": 0.7, "won": True})),
    ]

    _, rewards, dones, infos = env.step(["search[x]", "search[y]"])

    assert rewards == expected_rewards
    assert dones == [True, True]
    assert [info["won"] for info in infos] == [True, False]
    assert all(info["termination_reason"] == "max_steps" for info in infos)


def test_webshop_vector_env_groups_goals_and_masks_completed_sessions():
    config = _config("webshop").env
    config.webshop.endpoints = "http://webshop.test"
    env = WebShopVectorEnv(
        seed=11,
        env_num=2,
        group_n=2,
        is_train=True,
        env_config=config,
        client_factory=_FakeWebShopClient,
    )
    try:
        _, infos = env.reset()
        goals = [info["goal_idx"] for info in infos]
        assert all(client.endpoint == "http://webshop.test" for client in env.clients)
        assert goals[0] == goals[1]
        assert goals[2] == goals[3]

        _, rewards, dones, _ = env.step(["search[x]"] * 4)
        assert rewards == [1.0] * 4
        assert dones == [True] * 4
        _, rewards, dones, infos = env.step(["search[y]"] * 4)
        assert rewards == [0.0] * 4
        assert dones == [True] * 4
        assert all(info["already_done"] for info in infos)
        assert all(client.step_calls == 1 for client in env.clients)
    finally:
        env.close()


def test_webshop_builder_preserves_defaults_and_explicit_zero_settings(monkeypatch):
    local_module = importlib.import_module("alphaapollo.common.environment.webshop.environment")
    calls = []
    sentinel = object()

    def fake_local_builder(**kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(local_module, "build_local_webshop_envs", fake_local_builder)
    env_config = _config("webshop").env
    env_config.webshop.success_threshold = _NONDEFAULT_SUCCESS_THRESHOLD
    default_result = build_webshop_envs(
        seed=3,
        env_num=2,
        group_n=2,
        is_train=True,
        env_config=env_config,
        resources_per_worker={"num_cpus": 0.5},
    )
    env_config.webshop.reward_scale = 0.0
    env_config.webshop.train_start = 0
    env_config.webshop.binary_reward = False
    zero_result = build_webshop_envs(
        seed=3,
        env_num=2,
        group_n=2,
        is_train=True,
        env_config=env_config,
        resources_per_worker={"num_cpus": 0.5},
    )

    assert default_result is sentinel
    assert zero_result is sentinel
    assert calls[0]["resources_per_worker"] == {"num_cpus": 0.5}
    assert calls[0]["train_start"] == 1500
    assert calls[0]["env_kwargs"]["num_products"] is None
    assert calls[0]["reward_scale"] == 1.0
    assert calls[0]["success_threshold"] == _NONDEFAULT_SUCCESS_THRESHOLD
    assert calls[0]["binary_reward"] is True
    assert calls[1]["train_start"] == 0
    assert calls[1]["reward_scale"] == 0.0
    assert calls[1]["success_threshold"] == _NONDEFAULT_SUCCESS_THRESHOLD
    assert calls[1]["binary_reward"] is False
    assert calls[1]["env_kwargs"]["observation_mode"] == "text"
    assert calls[1]["env_kwargs"]["file_path"].endswith("items_shuffle_1000.json")
    assert calls[1]["env_kwargs"]["attr_path"].endswith("items_ins_v2_1000.json")


def test_webshop_success_metrics_use_won_not_positive_episode_reward():
    manager = TemporaryWebShopEnvironmentManager(
        _FakeWebShopEnv(),
        webshop_projection,
        _config("webshop"),
    )
    success = manager.success_evaluator(
        total_infos=[[{"won": False, "task_score": 0.7}]],
        total_batch_list=[[{"active_masks": 1}]],
        episode_rewards=np.asarray([0.7]),
        episode_lengths=np.asarray([1]),
    )

    np.testing.assert_array_equal(success["success_rate"], [0.0])
    np.testing.assert_array_equal(success["webshop/task_score"], [0.7])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("backend", ""),
        ("observation_mode", ""),
        ("limit_goals", 0),
        ("train_start", -1),
        ("reward_scale", -1),
        ("eval_split", ""),
        ("binary_reward", "false"),
        ("use_small", "false"),
        ("num_products", 1000.5),
        ("human_goals", "false"),
        ("show_attrs", "false"),
    ],
)
def test_webshop_local_builder_rejects_invalid_falsy_config(monkeypatch, key, value):
    local_module = importlib.import_module("alphaapollo.common.environment.webshop.environment")
    monkeypatch.setattr(local_module, "build_local_webshop_envs", lambda **kwargs: object())
    env_config = _config("webshop").env
    OmegaConf.update(env_config.webshop, key, value)

    with pytest.raises(ValueError, match=key):
        build_webshop_envs(
            seed=3,
            env_num=1,
            group_n=1,
            is_train=True,
            env_config=env_config,
        )


def test_webshop_local_builder_rejects_validation_overlap(monkeypatch):
    local_module = importlib.import_module("alphaapollo.common.environment.webshop.environment")
    monkeypatch.setattr(local_module, "build_local_webshop_envs", lambda **kwargs: object())
    env_config = _config("webshop").env
    env_config.webshop.eval_split = "validation"
    env_config.webshop.train_start = 500

    with pytest.raises(ValueError, match="overlaps evaluation"):
        build_webshop_envs(
            seed=3,
            env_num=1,
            group_n=1,
            is_train=True,
            env_config=env_config,
        )


def test_alfworld_make_envs_honors_zero_reward_scale(monkeypatch):
    from alphaapollo.learning.temporary_environment.registry import make_envs

    package = importlib.import_module("alphaapollo.common.environment.alfworld")
    calls = []

    def fake_builder(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(package, "build_alfworld_envs", fake_builder)
    config = _config("alfworld")
    config.env.alfworld.reward_scale = 0.0
    make_envs(config)

    assert [call[1]["reward_scale"] for call in calls] == [0.0, 0.0]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("backend", ""),
        ("eval_dataset", ""),
        ("reward_scale", -1),
    ],
)
def test_alfworld_make_envs_rejects_invalid_falsy_config(monkeypatch, key, value):
    from alphaapollo.learning.temporary_environment.registry import make_envs

    package = importlib.import_module("alphaapollo.common.environment.alfworld")
    monkeypatch.setattr(package, "build_alfworld_envs", lambda *args, **kwargs: object())
    config = _config("alfworld")
    OmegaConf.update(config.env.alfworld, key, value)

    with pytest.raises(ValueError, match=key):
        make_envs(config)


@pytest.mark.parametrize(
    ("env_name", "package_name", "builder_name", "manager_type"),
    [
        ("alfworld", "alfworld", "build_alfworld_envs", TemporaryAlfWorldEnvironmentManager),
        ("webshop", "webshop", "build_webshop_envs", TemporaryWebShopEnvironmentManager),
    ],
)
def test_make_envs_dispatches_new_registrations(
    monkeypatch,
    env_name,
    package_name,
    builder_name,
    manager_type,
):
    from alphaapollo.learning.temporary_environment.registry import make_envs

    package = importlib.import_module(f"alphaapollo.common.environment.{package_name}")
    calls = []

    def fake_builder(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(package, builder_name, fake_builder)
    train, validation = make_envs(_config(env_name))

    assert isinstance(train, manager_type)
    assert isinstance(validation, manager_type)
    assert len(calls) == 2
    if env_name == "alfworld":
        assert calls[0][1]["reward_scale"] == 1.0
        assert calls[1][1]["reward_scale"] == 1.0
    assert calls[0][1].get("is_train", calls[0][0][5] if len(calls[0][0]) > 5 else None) is True
    assert calls[1][1].get("is_train", calls[1][0][5] if len(calls[1][0]) > 5 else None) is False
