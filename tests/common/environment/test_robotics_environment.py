"""Robotics environment: projection, budgets, authoritative termination, trajectory."""

from __future__ import annotations

import pytest

from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.environment.robotics import (
    RoboticsEnvironment,
    robotics_projection,
)
from alphaapollo.common.execution.robotics.backends.fake import FakeRobotBackend

_SIGNATURES = {"pick_place": ("object", "location"), "grasp": ("object",)}

_PICK_PLACE = '<think>plan</think><action>pick_place(object="bowl", location="cabinet")</action>'


def _context(**payload) -> EnvironmentContext:
    return EnvironmentContext(
        session_id="episode-1",
        actor="solver",
        seed=7,
        user_prompt="question",
        task_payload=payload,
    )


def test_projection_parses_and_validates_skill_calls() -> None:
    actions, valids = robotics_projection(
        [_PICK_PLACE, "<action>grasp(object='bowl')</action>", "no action block"],
        signatures=_SIGNATURES,
    )
    assert actions[0] is not None and actions[0].command == "pick_place"
    assert dict(actions[0].args) == {"object": "bowl", "location": "cabinet"}
    # A missing <think> block invalidates the format, not the parse.
    assert actions[1] is not None and actions[1].command == "grasp"
    assert actions[2] is None
    assert valids == [1, 0, 0]

    actions, combined, fmt, env = robotics_projection(
        [
            "<action>pick_place(object='bowl')</action>",  # no think; missing arg
            "<think>x</think><action>teleport(room='kitchen')</action>",  # unknown command
            "<think>x</think><action>not a call</action>",  # unparseable
        ],
        signatures=_SIGNATURES,
        return_validity_details=True,
    )
    assert combined == [0, 0, 0]
    assert fmt == [0, 1, 0]
    assert env == [0, 0, 0]


def test_environment_runs_an_episode_and_reports_authoritative_success() -> None:
    environment = RoboticsEnvironment(FakeRobotBackend(succeed_with="pick_place"))
    initialized = environment.init(
        _context(task_name="PickPlaceCounterToCabinet", layout_id=3, style_id=4, scene_seed=42)
    )
    assert initialized.observation.text.startswith("task=PickPlaceCounterToCabinet")

    transition = environment.step(_PICK_PLACE)

    assert transition.done is True
    assert transition.success is True
    assert transition.termination_reason == "success"
    assert transition.action_valid is True
    assert environment.primitive_calls == 1
    assert environment.simulator_steps == 10
    trajectory = environment.trajectory()
    assert len(trajectory) == 1
    assert trajectory[0]["command"] == "pick_place"
    environment.close()
    environment.close()  # idempotent


def test_environment_enforces_the_primitive_call_budget() -> None:
    environment = RoboticsEnvironment(FakeRobotBackend(succeed_with="never"), max_primitive_calls=2)
    environment.init(_context(task_name="task"))

    first = environment.step(_PICK_PLACE)
    assert first.done is False

    second = environment.step(_PICK_PLACE)
    assert second.done is True
    assert second.success is False
    assert second.termination_reason == "budget_exhausted"
    assert environment.primitive_calls == 2


def test_environment_enforces_the_simulator_step_budget() -> None:
    environment = RoboticsEnvironment(
        FakeRobotBackend(succeed_with="never", steps_per_action=30),
        max_simulator_steps=50,
    )
    environment.init(_context(task_name="task"))

    environment.step(_PICK_PLACE)
    assert environment.simulator_steps == 30
    assert environment.is_active is True

    second = environment.step(_PICK_PLACE)
    assert second.done is True
    assert second.termination_reason == "budget_exhausted"
    assert environment.simulator_steps == 60


def test_invalid_turn_burns_a_call_without_touching_the_backend() -> None:
    backend = FakeRobotBackend()
    environment = RoboticsEnvironment(backend, max_primitive_calls=1)
    environment.init(_context(task_name="task"))

    transition = environment.step("<think>hmm</think>")

    assert backend.executed == []
    assert transition.done is True  # the single call was burned
    assert transition.success is False
    assert transition.termination_reason == "budget_exhausted"
    assert transition.response_format_valid is False
    assert transition.env_action_valid is False
    assert transition.metadata["invalid_turn"] is True
    record = environment.trajectory()[0]
    assert record["command"] is None and record["steps_used"] == 0


def test_environment_requires_task_name_and_guards_lifecycle() -> None:
    environment = RoboticsEnvironment(FakeRobotBackend())
    with pytest.raises(ValueError, match="task_name"):
        environment.init(_context())
    with pytest.raises(RuntimeError, match="must be active"):
        environment.step(_PICK_PLACE)

    environment.init(_context(task_name="task"))
    with pytest.raises(RuntimeError, match="current state"):
        environment.init(_context(task_name="task"))
    environment.close()


def test_backends_satisfy_the_backend_protocol_structurally() -> None:
    from alphaapollo.common.execution.robotics import RobotBackend

    assert isinstance(FakeRobotBackend(), RobotBackend)


def test_trajectory_records_are_copies() -> None:
    environment = RoboticsEnvironment(FakeRobotBackend())
    environment.init(_context(task_name="task"))
    environment.step(_PICK_PLACE)

    record = environment.trajectory()[0]
    record["reward"] = 999.0  # type: ignore[index]

    assert environment.trajectory()[0]["reward"] != 999.0


def test_registry_creates_robotics_environment() -> None:
    from alphaapollo.common.environment.registry import (
        available_environments,
        create_environment,
    )

    assert "robotics" in available_environments()
    environment = create_environment("robotics", backend=FakeRobotBackend())
    assert isinstance(environment, RoboticsEnvironment)
