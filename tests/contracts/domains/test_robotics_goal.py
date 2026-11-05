"""Optional ordinary task goals use measured state and the existing bounded loop."""

import json
from dataclasses import FrozenInstanceError

import pytest
from alphacore.environments.robotics.mujoco import MujocoEpisode
from alphacore.execution.tools.base import ExecutionContext
from alphacore.generation.base import GenerationResponse, ToolCall

import alphaapollo.domains.robotics.numeric as numeric
import alphaapollo.workflows.setup.domains.robotics as composition
from alphaapollo.domains.robotics import PositionGoal, mujoco_identity
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.domains.robotics import run_mujoco

from ._tools import recipe, runtime
from .test_robotics import Episode, scene


class ScriptedBackend:
    def __init__(self, actions):
        self.actions = actions
        self.requests = []
        self.closed = 0

    def generate_batch(self, requests):
        responses = []
        for request in requests:
            index = len(self.requests)
            self.requests.append(request)
            action = self.actions[index]
            calls = (
                ()
                if action is None
                else (
                    ToolCall(
                        f"control-{index}", "mujoco_control", json.dumps({"controls": action})
                    ),
                )
            )
            responses.append(
                GenerationResponse(
                    request_id=request.request_id,
                    group_id=request.group_id,
                    sample_id=request.sample_id,
                    content="" if calls else '{"x":0.25,"unit":"m"}',
                    tool_calls=calls,
                    finish_reason="tool_calls" if calls else "stop",
                )
            )
        return responses

    def close(self):
        self.closed += 1


def use_script(monkeypatch, actions):
    backend = ScriptedBackend(actions)
    monkeypatch.setattr(runtime, "_build_backend", lambda *a, **kw: backend)
    return backend


@pytest.mark.parametrize("axis", ["", "X", "position_m", 0, None])
def test_position_goal_rejects_unknown_axis(axis):
    with pytest.raises(ValueError, match="axis"):
        PositionGoal(axis, 0.25, 0.001)


@pytest.mark.parametrize(
    "name,value",
    [
        ("target_m", True),
        ("target_m", "0.25"),
        ("target_m", float("nan")),
        ("target_m", float("inf")),
        ("target_m", 10**1000),
        ("tolerance_m", True),
        ("tolerance_m", 0),
        ("tolerance_m", -0.001),
        ("tolerance_m", float("nan")),
        ("tolerance_m", float("inf")),
    ],
)
def test_position_goal_requires_finite_values_and_positive_tolerance(name, value):
    values = {"axis": "x", "target_m": 0.25, "tolerance_m": 0.001, name: value}
    with pytest.raises(ValueError):
        PositionGoal(**values)


@pytest.mark.parametrize("budget", [True, False, 0, -1, 1.5, "3"])
def test_control_budget_is_positive_integer(budget):
    with pytest.raises(ValueError, match="max_tool_calls"):
        mujoco_identity(scene(), max_tool_calls=budget)


def test_goal_identity_is_immutable_explicit_and_default_identity_unchanged():
    selected = scene()
    goal = PositionGoal("x", 0.25, 0.001)
    with pytest.raises(FrozenInstanceError):
        goal.target_m = 0.5
    original = mujoco_identity(selected)
    assert set(original) == {
        "kind",
        "xml_sha256",
        "end_effector_body",
        "initial_qpos",
        "steps_per_action",
        "max_simulator_steps",
    }
    bound = mujoco_identity(selected, goal=goal, max_tool_calls=3)
    assert bound == {
        **original,
        "task_goal": {
            "kind": "position_goal_v1",
            "axis": "x",
            "target_m": 0.25,
            "tolerance_m": 0.001,
        },
        "max_tool_calls": 3,
    }


def test_wrong_goal_identity_refuses_before_reset_or_actuation(tmp_path, monkeypatch):
    selected = scene()
    episode = Episode()
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    use_script(monkeypatch, [[0.25], None])
    configured = PositionGoal("x", 0.25, 0.001)
    with pytest.raises(ConfigError, match="identity"):
        run_mujoco(
            recipe(
                tmp_path,
                mujoco_identity(selected, goal=configured, max_tool_calls=3),
                ("mujoco_control",),
                turns=4,
            ),
            task_id="goal",
            instruction="Reach target",
            scene=selected,
            goal=PositionGoal("x", 0.5, 0.001),
            max_tool_calls=3,
        )
    assert episode.resets == 0 and episode.actions == []


def test_real_goal_rejects_early_final_then_continues_same_owned_episode(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    selected = scene()
    episode = MujocoEpisode(selected)
    counts = {"reset": 0, "close": 0}
    for name in counts:
        original = getattr(episode, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(episode, name, counted)
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    backend = use_script(monkeypatch, [[0.25], None, [0.25], None])
    goal = PositionGoal("x", 0.25, 0.001)
    result = run_mujoco(
        recipe(
            tmp_path,
            mujoco_identity(selected, goal=goal, max_tool_calls=3),
            ("mujoco_control",),
            turns=4,
        ),
        task_id="goal",
        instruction="Reach target",
        scene=selected,
        goal=goal,
        max_tool_calls=3,
    )
    assert counts == {"reset": 1, "close": 1} and backend.closed == 1
    assert len(backend.requests) == 4
    assert [o.episode_steps_used for o in result.observations] == [0, 100, 200]
    assert all(o.success is None for o in result.observations)
    assert [c.within_tolerance for c in result.goal_checks] == [False, False, True]
    assert result.goal_checks[1].residual_m == pytest.approx(0.23989307906310695 - 0.25)
    agent = result.workflows[0].output
    assert agent.termination_reason == "final"
    refused = agent.turns[1].environment_transition
    assert not refused.done and refused.success is None
    assert "goal_not_met" in refused.observation and '"attempted": false' in refused.observation
    assert "goal_not_met" in backend.requests[2].messages[-1]["content"]
    assert "residual_m" in backend.requests[1].messages[-1]["content"]


def test_failed_goal_exhausts_same_turn_budget_without_actuation(tmp_path, monkeypatch):
    selected = scene()
    episode = Episode()
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    backend = use_script(monkeypatch, [None] * 4)
    goal = PositionGoal("x", 0.25, 0.001)
    result = run_mujoco(
        recipe(
            tmp_path,
            mujoco_identity(selected, goal=goal, max_tool_calls=3),
            ("mujoco_control",),
            turns=4,
        ),
        task_id="unmet",
        instruction="Reach target",
        scene=selected,
        goal=goal,
        max_tool_calls=3,
    )
    assert len(backend.requests) == 4 and episode.actions == []
    assert episode.resets == episode.closed == backend.closed == 1
    assert result.workflows[0].output.termination_reason == "max_turns"
    assert len(result.goal_checks) == 1 and not result.goal_checks[0].within_tolerance
    assert all(not t.environment_transition.done for t in result.workflows[0].output.turns)


def test_repeated_budget_refusals_never_actuate_or_fabricate_success():
    pytest.importorskip("mujoco")
    executor = numeric._NumericExecutor(
        MujocoEpisode(scene()), PositionGoal("x", 0.5, 0.001)
    )
    reset = executor.episode.reset()
    executor.retain(reset.observation, reset.status, 0)
    bridge = numeric._NumericBridge(executor, 3)
    context = ExecutionContext(session_id="bounded", actor="solver")
    try:
        outcomes = [
            bridge.dispatch(
                {
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": f"call-{i}",
                            "function": {
                                "name": "mujoco_control",
                                "arguments": json.dumps({"controls": [0.25]}),
                            },
                        }
                    ]
                },
                context,
            )
            for i in range(5)
        ]
        assert all(o.attempted for o in outcomes[:3])
        assert all(
            o.refused and not o.attempted and o.refusal_code == "budget_exhausted"
            for o in outcomes[3:]
        )
        assert executor.observations[-1].episode_steps_used == 300
        final = bridge.dispatch('{"x":0.5,"unit":"m"}', context)
        assert final.refusal_code == "goal_not_met" and not final.attempted
        assert all(o.success is None for o in executor.observations)
    finally:
        bridge.close()


def test_default_still_accepts_caller_judged_final_without_goal(tmp_path, monkeypatch):
    selected = scene()
    episode = Episode()
    monkeypatch.setattr(composition, "MujocoEpisode", lambda s: episode)
    use_script(monkeypatch, [None])
    result = run_mujoco(
        recipe(tmp_path, mujoco_identity(selected), ("mujoco_control",)),
        task_id="ordinary",
        instruction="Observe",
        scene=selected,
    )
    assert result.workflows[0].output.termination_reason == "final"
    assert result.goal_checks == () and episode.closed == 1
