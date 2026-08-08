"""CPU-only contracts for the verl-agent Search and Sokoban ports."""

from __future__ import annotations

import importlib
import random
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from alphaapollo.common.environment.search import SearchSession, search_projection
from alphaapollo.common.environment.search.envs import _exact_match
from alphaapollo.common.environment.sokoban import sokoban_projection
from alphaapollo.common.environment.sokoban.envs import SokobanWorker
from alphaapollo.learning.on_policy.rollout.temporary_environment_managers.search import (
    TemporarySearchEnvironmentManager,
)
from alphaapollo.learning.on_policy.rollout.temporary_environment_managers.sokoban import (
    TemporarySokobanEnvironmentManager,
)


def _config(env_name: str):
    return OmegaConf.create(
        {
            "data": {"train_batch_size": 2, "val_batch_size": 1},
            "env": {
                "env_name": env_name,
                "seed": 7,
                "max_steps": 4,
                "history_length": 2,
                "rollout": {"n": 2},
                "resources_per_worker": {"num_cpus": 0.1},
                "search": {
                    "search_url": "http://retriever.test/retrieve",
                    "topk": 3,
                    "timeout": 5,
                    "log_requests": False,
                },
                "sokoban": {
                    "dim_room": [6, 6],
                    "num_boxes": 1,
                    "search_depth": 30,
                    "mode": "tiny_rgb_array",
                    "require_think": True,
                },
            },
        }
    )


def _recording_builder(calls, backend_type):
    def builder(*args, **kwargs):
        calls.append((args, kwargs))
        return backend_type()

    return builder


def test_search_projection_extracts_one_unambiguous_action():
    responses = [
        "<think>need evidence</think><search>capital of China</search>",
        "<think>done</think><answer>Beijing</answer>",
        "<search>a</search><answer>b</answer>",
    ]
    original = list(responses)

    actions, valids = search_projection(responses)

    assert responses == original
    assert actions == [
        "<search>capital of China</search>",
        "<answer>Beijing</answer>",
        "<search>a</search>",
    ]
    assert valids == [1, 1, 0]

    actions, combined, format_valid, env_valid = search_projection(
        ["<search>capital</search><answer>Beijing</answer>", "<search></search>"],
        return_validity_details=True,
    )
    assert actions == ["<search>capital</search>", "<search></search>"]
    assert combined == [0, 0]
    assert format_valid == [0, 1]
    assert env_valid == [1, 0]


def test_search_scores_parquet_shaped_numpy_targets():
    ground_truth = {"target": np.array(["2,718"], dtype=object)}

    assert _exact_match("<answer>2,718</answer>", ground_truth) == 1.0
    assert _exact_match("<answer>2719</answer>", ground_truth) == 0.0


def test_search_session_calls_retriever_and_scores_exact_answer():
    calls: list[dict[str, Any]] = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"result": [[{"document": {"contents": "China's capital is Beijing."}}]]}

    class Session:
        def post(self, url, **kwargs):
            calls.append({"url": url, **kwargs})
            return Response()

        def close(self):
            return None

    session = SearchSession(
        "http://retriever.test/retrieve",
        topk=3,
        timeout=5,
        log_requests=False,
        session_factory=Session,
    )
    question, _ = session.reset(
        {
            "question": "What is the capital of China?",
            "ground_truth": {"target": ["Beijing"]},
            "max_turns": 3,
            "data_source": "nq",
        }
    )
    observation, reward, done, info = session.step("<search>capital of China</search>")
    assert question == "What is the capital of China?"
    assert "Doc 1: China's capital is Beijing." in observation
    assert (reward, done, info["tool_calling"]) == (0.0, False, True)
    assert calls[0]["json"]["topk"] == 3

    observation, reward, done, info = session.step("<answer>The Beijing</answer>")
    assert observation == ""
    assert (reward, done, info["won"]) == (1.0, True, True)


def test_sokoban_projection_requires_one_exact_move_and_think_block():
    actions, valids = sokoban_projection(
        [
            "<think>move up</think><action>up</action>",
            "<action>left</action>",
            "<think>bad</think><action>up or right</action>",
        ]
    )
    assert actions == [1, 3, 0]
    assert valids == [1, 0, 0]

    actions, combined, format_valid, env_valid = sokoban_projection(
        ["<action>left</action>", "<think>try</think><action>diagonal</action>"],
        return_validity_details=True,
    )
    assert actions == [3, 0]
    assert combined == [0, 0]
    assert format_valid == [0, 1]
    assert env_valid == [1, 0]


def test_sokoban_worker_seeds_legacy_room_generator():
    class FakeEnv:
        def seed(self, seed):
            self.seed_value = seed

        def reset(self):
            value = np.random.randint(0, 1000) + random.randint(0, 1000)
            self.room_state = np.asarray([[value]])
            self.room_fixed = np.asarray([[0]])

    worker = object.__new__(SokobanWorker)
    worker.env = FakeEnv()
    worker.mode = "state"

    first, _ = worker.reset(123)
    second, _ = worker.reset(123)

    np.testing.assert_array_equal(first, second)
    assert worker.env.seed_value == 123


def test_sokoban_worker_reports_state_preserving_move_as_ineffective():
    class FakeEnv:
        num_boxes = 1
        boxes_on_target = 0
        room_fixed = np.asarray([[0, 0], [0, 0]])
        room_state = np.asarray([[5, 0], [0, 0]])

        def step(self, action):
            assert action == 1
            return None, -0.1, False, {}

    worker = object.__new__(SokobanWorker)
    worker.env = FakeEnv()
    worker.mode = "state"

    _, _, _, info = worker.step(1)

    assert info["action_is_effective"] is False


class _FakeSokobanEnv:
    mode = "tiny_rgb_array"
    action_is_effective = True

    def reset(self, kwargs=None):
        del kwargs
        return ["# # #\n# P #"], [{"won": False}]

    def step(self, actions):
        assert actions == [1]
        return (
            ["# # #\n# _ #"],
            [1.0],
            [True],
            [
                {
                    "won": self.action_is_effective,
                    "action_is_effective": self.action_is_effective,
                }
            ],
        )


def test_sokoban_manager_builds_text_prompt_and_tracks_validity():
    manager = TemporarySokobanEnvironmentManager(
        _FakeSokobanEnv(), sokoban_projection, _config("sokoban")
    )
    observations, _ = manager.reset()
    assert "# P #" in observations["text"][0]

    next_observations, rewards, dones, infos = manager.step(
        ["<think>go up</think><action>up</action>"]
    )
    assert "# _ #" in next_observations["anchor"][0]
    np.testing.assert_array_equal(rewards, [1.0])
    np.testing.assert_array_equal(dones, [True])
    assert infos[0]["is_action_valid"] == 1
    assert infos[0]["is_response_format_valid"] == 1
    assert infos[0]["is_env_action_valid"] == 1


def test_sokoban_manager_marks_blocked_move_environment_invalid():
    env = _FakeSokobanEnv()
    env.action_is_effective = False
    manager = TemporarySokobanEnvironmentManager(env, sokoban_projection, _config("sokoban"))
    manager.reset()

    _, _, _, infos = manager.step(["<think>go up</think><action>up</action>"])

    assert infos[0]["is_response_format_valid"] == 1
    assert infos[0]["is_env_action_valid"] == 0
    assert infos[0]["is_action_valid"] == 0


def test_search_manager_builds_history_prompt():
    class FakeSearchEnv:
        def reset(self, kwargs=None):
            assert kwargs[0]["question"] == "Where?"
            return ["Where?"], [{"data_source": "search", "won": False}]

        def step(self, actions):
            assert actions == ["<search>place</search>"]
            return (
                ["<information>Somewhere</information>"],
                [0.0],
                [False],
                [{"data_source": "search", "won": False}],
            )

    manager = TemporarySearchEnvironmentManager(
        FakeSearchEnv(), search_projection, _config("search")
    )
    manager.reset(kwargs=[{"question": "Where?", "ground_truth": {"target": ["Here"]}}])
    observations, _, _, infos = manager.step(["<think>find it</think><search>place</search>"])
    assert "<information>Somewhere</information>" in observations["text"][0]
    assert infos[0]["is_action_valid"] == 1
    assert infos[0]["is_response_format_valid"] == 1
    assert infos[0]["is_env_action_valid"] == 1


def test_make_envs_dispatches_search_and_sokoban(monkeypatch):
    from alphaapollo.learning.on_policy.rollout.temporary_environment_registry import make_envs

    cases = [
        ("search", "build_search_envs", TemporarySearchEnvironmentManager),
        ("sokoban", "build_sokoban_envs", TemporarySokobanEnvironmentManager),
    ]
    for package_name, builder_name, manager_type in cases:
        package = importlib.import_module(f"alphaapollo.common.environment.{package_name}")
        calls = []

        class FakeBackend:
            mode = "tiny_rgb_array"

        with monkeypatch.context() as context:
            context.setattr(
                package,
                builder_name,
                _recording_builder(calls, FakeBackend),
            )
            train, validation = make_envs(_config(package_name))

        assert isinstance(train, manager_type)
        assert isinstance(validation, manager_type)
        assert len(calls) == 2
        assert calls[0][1]["is_train"] is True
        assert calls[1][1]["is_train"] is False
