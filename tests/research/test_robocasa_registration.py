"""CPU-only contracts for the RoboCasa environment port."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.environment.registry import available_environments, create_environment
from alphaapollo.common.environment.robocasa import (
    RoboCasaEnvironment,
    RoboCasaWorker,
    SkillCommand,
    robocasa_projection,
)
from alphaapollo.common.environment.robocasa.environment import SkillOutcome

_PICK_PLACE = SkillCommand("pick_place", {"object": "bowl", "location": "counter"})


class _FakeGymEnv:
    def __init__(self) -> None:
        self.reset_seeds: list[int] = []

    def reset(self, seed=None):
        self.reset_seeds.append(int(seed))
        return {"robot0_eef_pos": np.array([0.1, 0.2, 0.3])}, {}

    def close(self) -> None:
        return None


def _fake_worker(mode: str = "text") -> RoboCasaWorker:
    worker = object.__new__(RoboCasaWorker)
    worker.mode = mode
    worker.max_internal_steps = 100
    worker._create_options = {}
    worker.env = None
    worker._signature = None
    worker._internal_steps = 0
    worker._last_obs = None
    return worker


def _reset_with_fake_env(worker: RoboCasaWorker, task: dict[str, Any]) -> _FakeGymEnv:
    env = _FakeGymEnv()
    worker._create_env = lambda config: env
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

    def make(config):
        del config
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
            "agentview_image": np.zeros((4, 4, 3)),
            "robot0_eye_image": np.ones((4, 4, 3)),
        }
    )

    assert frames.shape == (2, 4, 4, 3)


def test_robocasa_worker_text_observation_summarizes_state() -> None:
    worker = _fake_worker()
    worker._signature = ("coffee", None, None)

    text = worker._observe({"robot0_eef_pos": np.array([0.1, 0.2, 0.3])})

    assert "task=coffee" in text
    assert "end-effector" in text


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
