"""CPU-only contracts for the RoboCasa environment port."""

from __future__ import annotations

import importlib
import importlib.util
from typing import Any

import numpy as np
import pytest
from omegaconf import OmegaConf

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.environment.registry import available_environments, create_environment
from alphaapollo.common.environment.robocasa import (
    RoboCasaEnvironment,
    RoboCasaWorker,
    SkillCommand,
    resolve_slot_seed,
    robocasa_projection,
)
from alphaapollo.common.environment.robocasa.environment import SkillOutcome
from alphaapollo.learning.temporary_environment.managers.robocasa import (
    TemporaryRoboCasaEnvironmentManager,
)

_PICK_PLACE = SkillCommand("pick_place", {"object": "bowl", "location": "counter"})


class _FakeGymEnv:
    def __init__(self) -> None:
        self.reset_seeds: list[int | None] = []

    def reset(self):
        self.reset_seeds.append(getattr(self, "seed", None))
        return {"robot0_eef_pos": np.array([0.1, 0.2, 0.3])}

    def close(self) -> None:
        return None


def _fake_worker(mode: str = "text") -> RoboCasaWorker:
    worker = object.__new__(RoboCasaWorker)
    worker.mode = mode
    worker.robots = "PandaOmron"
    worker.camera_names = [
        "robot0_agentview_left",
        "robot0_agentview_right",
        "robot0_eye_in_hand",
    ]
    worker.max_internal_steps = 100
    worker._create_options = {}
    worker.env = None
    worker._signature = None
    worker._internal_steps = 0
    worker._last_obs = None
    return worker


def _reset_with_fake_env(worker: RoboCasaWorker, task: dict[str, Any]) -> _FakeGymEnv:
    env = _FakeGymEnv()
    worker._create_env = lambda config, seed: env
    worker.reset(7, task)
    return env


def test_robocasa_projection_parses_one_skill_call() -> None:
    responses = [
        '<think>plan</think><action>pick_place(object="bowl", location="counter")</action>',
        "<think>grab</think><action>grasp(object='bowl')</action>",
        "<action>place(location='counter')</action><action>grasp(object='x')</action>",
        "<think>no action</think>",
    ]
    original = list(responses)

    commands, valids = robocasa_projection(responses)

    assert responses == original
    assert commands[:2] == [_PICK_PLACE, SkillCommand("grasp", {"object": "bowl"})]
    assert commands[2] is None and commands[3] is None
    assert valids == [1, 1, 0, 0]


def test_robocasa_projection_separates_format_and_env_validity() -> None:
    _commands, combined, format_valid, env_valid = robocasa_projection(
        [
            "<action>pick_place(object='bowl')</action>",
            "<think>go</think><action>teleport(room='kitchen')</action>",
            "<think>go</think><action>pick_place(object='bowl', location='c', extra=1)</action>",
            "<think>go</think><action>not a call at all</action>",
            "<think>go</think><action>place(location='counter')</action>",
        ],
        return_validity_details=True,
    )

    assert combined == [0, 0, 0, 0, 1]
    assert format_valid == [0, 1, 1, 0, 1]
    assert env_valid == [0, 0, 0, 0, 1]


def test_robocasa_projection_arg_parsing_edge_cases() -> None:
    commands, valids = robocasa_projection(
        [
            "<think>x</think><action>grasp(object=bowl)</action>",
            "<think>x</think><action>grasp(object=)</action>",
            "<think>x</think><action>grasp(object='a', object='b')</action>",
            "<think>x</think><action>grasp(object='a' location='b')</action>",
            "<think>x</think><action>grasp(  )</action>",
        ]
    )

    assert commands[0] == SkillCommand("grasp", {"object": "bowl"})
    assert valids == [1, 0, 0, 0, 0]
    assert all(command is None for command in commands[1:4])
    assert commands[4] == SkillCommand("grasp", {})


def test_robocasa_worker_reuses_scene_for_same_signature_and_reseeds() -> None:
    worker = _fake_worker()
    created: list[_FakeGymEnv] = []

    def make(config, seed):
        del config, seed
        env = _FakeGymEnv()
        created.append(env)
        return env

    worker._create_env = make
    task = {"task_name": "coffee", "layout_id": 1, "style_id": 2}
    worker.reset(11, task)
    worker.reset(22, task)

    assert len(created) == 1
    assert created[0].reset_seeds == [11, 22]

    worker.reset(33, {"task_name": "coffee", "layout_id": 3, "style_id": 2})

    assert len(created) == 2
    assert created[1].reset_seeds == [33]


def test_robocasa_worker_requires_task_name() -> None:
    worker = _fake_worker()
    with pytest.raises(ValueError, match="task_name"):
        worker.reset(1, {})


def test_robocasa_worker_reports_success_and_effectiveness() -> None:
    worker = _fake_worker()
    _reset_with_fake_env(worker, {"task_name": "coffee"})
    executed: list[SkillCommand] = []
    worker._execute_skill = lambda skill: (
        executed.append(skill),
        SkillOutcome(
            steps_used=5,
            state_changed=True,
            observation={"robot0_eef_pos": np.zeros(3)},
            info={"success": True},
        ),
    )[1]

    observation, reward, done, info = worker.step(_PICK_PLACE)

    assert executed == [_PICK_PLACE]
    assert "task=coffee" in observation
    assert (reward, done) == (1.0, True)
    assert info["won"] is True
    assert info["action_is_effective"] is True
    assert info["termination_reason"] == "success"


def test_robocasa_worker_truncates_on_internal_budget() -> None:
    worker = _fake_worker()
    worker.max_internal_steps = 10
    _reset_with_fake_env(worker, {"task_name": "coffee"})
    worker._execute_skill = lambda skill: SkillOutcome(
        steps_used=7, state_changed=True, observation={}, info={}
    )

    _, _, done_first, info_first = worker.step(_PICK_PLACE)
    _, reward_second, done_second, info_second = worker.step(_PICK_PLACE)

    assert done_first is False and "termination_reason" not in info_first
    assert (reward_second, done_second) == (0.0, True)
    assert info_second["won"] is False
    assert info_second["termination_reason"] == "truncated"


def test_robocasa_worker_replays_last_observation_for_invalid_response() -> None:
    worker = _fake_worker()
    _reset_with_fake_env(worker, {"task_name": "coffee"})
    before = worker._last_obs

    def explode(skill):
        raise AssertionError("invalid responses must not execute a skill")

    worker._execute_skill = explode

    observation, reward, done, info = worker.step(None)

    assert observation == before
    assert (reward, done) == (0.0, False)
    assert info["action_is_effective"] is False


def test_robocasa_worker_rejects_unknown_skill() -> None:
    worker = _fake_worker()
    with pytest.raises(ValueError, match="Unknown RoboCasa skill"):
        worker.step(SkillCommand("teleport", {}))


def test_robocasa_worker_stacks_camera_frames_in_rgb_mode() -> None:
    worker = _fake_worker(mode="rgb_array")
    worker._signature = ("coffee", None, None)

    frames = worker._observe(
        {
            "robot0_agentview_left_image": np.zeros((4, 4, 3)),
            "robot0_agentview_right_image": np.ones((4, 4, 3)),
            "robot0_eye_in_hand_image": np.full((4, 4, 3), 2.0),
        }
    )

    assert frames.shape == (3, 4, 4, 3)


def test_robocasa_worker_text_observation_summarizes_state() -> None:
    worker = _fake_worker()
    worker._signature = ("coffee", None, None)

    text = worker._observe({"robot0_eef_pos": np.array([0.1, 0.2, 0.3])})

    assert "task=coffee" in text
    assert "end-effector" in text


def test_scene_seed_pins_the_slot_and_absent_keeps_group_seeding() -> None:
    assert resolve_slot_seed(123, {"scene_seed": 42}) == 42
    assert resolve_slot_seed(123, None) == 123
    assert resolve_slot_seed(123, {}) == 123


def _manager_config() -> Any:
    return OmegaConf.create(
        {
            "data": {"train_batch_size": 1, "val_batch_size": 1},
            "env": {
                "env_name": "robocasa",
                "seed": 7,
                "max_steps": 4,
                "history_length": 2,
                "rollout": {"n": 1},
                "resources_per_worker": {"num_cpus": 0.1},
                "robocasa": {"mode": "text", "require_think": True},
            },
        }
    )


class _FakeRoboCasaVectorEnv:
    mode = "text"

    def reset(self, kwargs=None):
        assert kwargs[0]["task_name"] == "CoffeeSetup"
        return ["task=coffee | end-effector at (0.10, 0.20, 0.30)"], [
            {"won": False, "data_source": "robocasa", "task_name": "CoffeeSetup"}
        ]

    def step(self, commands):
        assert commands[0] is not None and commands[0].name == "pick_place"
        return (
            ["task=coffee | end-effector at (0.00, 0.00, 0.00)"],
            [1.0],
            [True],
            [{"won": True, "data_source": "robocasa", "action_is_effective": True}],
        )


def test_robocasa_manager_builds_text_prompt_and_tracks_validity() -> None:
    manager = TemporaryRoboCasaEnvironmentManager(
        _FakeRoboCasaVectorEnv(), robocasa_projection, _manager_config()
    )
    observations, _ = manager.reset(
        kwargs=[{"task_name": "CoffeeSetup", "question": "set up the coffee machine"}]
    )
    assert "set up the coffee machine" in observations["text"][0]
    assert "task=coffee" in observations["text"][0]
    assert observations["image"] is None

    next_observations, rewards, dones, infos = manager.step(
        ['<think>plan</think><action>pick_place(object="bowl", location="counter")</action>']
    )

    assert "task=coffee" in next_observations["anchor"][0]
    np.testing.assert_array_equal(rewards, [1.0])
    np.testing.assert_array_equal(dones, [True])
    assert infos[0]["is_action_valid"] == 1
    assert infos[0]["is_response_format_valid"] == 1
    assert infos[0]["is_env_action_valid"] == 1


def test_robocasa_manager_marks_ineffective_skill_environment_invalid() -> None:
    class NoOpVectorEnv(_FakeRoboCasaVectorEnv):
        def step(self, commands):
            assert commands[0] is None
            return (
                ["task=coffee | end-effector at (0.10, 0.20, 0.30)"],
                [0.0],
                [False],
                [{"won": False, "data_source": "robocasa", "action_is_effective": False}],
            )

    manager = TemporaryRoboCasaEnvironmentManager(
        NoOpVectorEnv(), robocasa_projection, _manager_config()
    )
    manager.reset(kwargs=[{"task_name": "CoffeeSetup", "question": "brew coffee"}])

    _, _, _, infos = manager.step(["<think>hmm</think>"])

    assert infos[0]["is_response_format_valid"] == 0
    assert infos[0]["is_env_action_valid"] == 0
    assert infos[0]["is_action_valid"] == 0


def test_make_envs_dispatches_robocasa(monkeypatch) -> None:
    from alphaapollo.learning.temporary_environment.registry import make_envs

    package = importlib.import_module("alphaapollo.common.environment.robocasa")
    calls = []

    class FakeBackend:
        mode = "text"

    def builder(**kwargs):
        calls.append(kwargs)
        return FakeBackend()

    with monkeypatch.context() as context:
        context.setattr(package, "build_robocasa_envs", builder)
        train, validation = make_envs(_manager_config())

    assert isinstance(train, TemporaryRoboCasaEnvironmentManager)
    assert isinstance(validation, TemporaryRoboCasaEnvironmentManager)
    assert len(calls) == 2
    assert calls[0]["is_train"] is True
    assert calls[1]["is_train"] is False
    assert calls[0]["mode"] == "text"
    assert calls[0]["env_kwargs"]["render_backend"] == "egl"
    assert calls[0]["env_kwargs"]["max_internal_steps"] == 2000


def test_robocasa_environment_guards_lifecycle() -> None:
    class FakeWorker:
        def reset(self, seed, task_config=None):
            return "scene", {"won": False, "data_source": "robocasa"}

        def step(self, skill):
            return "scene", 0.0, False, {"won": False}

        def close(self) -> None:
            return None

    environment = RoboCasaEnvironment(FakeWorker())
    context = EnvironmentContext(
        session_id="episode-1",
        actor="solver",
        seed=7,
        task_payload={"task_name": "coffee"},
    )
    with pytest.raises(RuntimeError, match="must be active"):
        environment.step("<think>x</think><action>place(location='counter')</action>")

    environment.init(context)
    with pytest.raises(RuntimeError, match="current state"):
        environment.init(context)

    environment.close()
    environment.close()


def test_registry_lists_and_creates_robocasa() -> None:
    class FakeWorker:
        def reset(self, seed, task_config=None):
            return "scene", {"won": False, "data_source": "robocasa"}

        def step(self, skill):
            return "scene", 0.0, False, {"won": False}

        def close(self) -> None:
            return None

    assert "robocasa" in available_environments()

    environment = create_environment("robocasa", worker=FakeWorker())

    assert isinstance(environment, RoboCasaEnvironment)


def test_worker_rejects_unknown_mode_before_any_import() -> None:
    with pytest.raises(ValueError, match="Unsupported RoboCasa mode"):
        RoboCasaWorker("depth", {})


@pytest.mark.skipif(
    importlib.util.find_spec("robocasa") is not None,
    reason="the import guard is only observable without the robocasa runtime",
)
def test_worker_import_error_points_at_the_extra() -> None:
    with pytest.raises(ImportError, match=r"\.\[robocasa\]"):
        RoboCasaWorker("text", {})
