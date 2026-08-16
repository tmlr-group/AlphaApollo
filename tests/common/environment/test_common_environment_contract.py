from __future__ import annotations

from typing import Any

import pytest

from alphaapollo.common.environment import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentTransition,
    ExecutorToolBridge,
    RuntimeEnvironmentAdapter,
    TextOnlyToolBridge,
    available_environments,
)
from alphaapollo.common.environment.alfworld import AlfWorldEnvironment
from alphaapollo.common.environment.robotics import RoboticsEnvironment
from alphaapollo.common.environment.search import SearchEnvironment
from alphaapollo.common.environment.sokoban import SokobanEnvironment
from alphaapollo.common.environment.webshop import WebShopEnvironment
from alphaapollo.common.execution import ExecutionContext, ToolRequest, ToolResponse


def _context(**payload: Any) -> EnvironmentContext:
    return EnvironmentContext(
        session_id="episode-1",
        actor="solver",
        seed=7,
        user_prompt="question",
        task_payload=payload,
    )


class _AlfWorldWorker:
    def reset(self, seed: int | None):
        assert seed == 7
        return "room", {"admissible_commands": ["go north"], "won": False}

    def step(self, action: str):
        assert action == "go north"
        return "goal", 1.0, True, {"won": True, "admissible_commands": []}

    def close(self) -> None:
        pass


class _FakeRobotBackendForContract:
    action_signatures = {"pick_place": ("object", "location")}

    def reset(self, spec):
        assert spec.task_name == "pick_place_counter_to_cabinet"
        from alphaapollo.common.execution.robotics.schemas import (
            RobotObservation,
            RobotResetResult,
        )

        return RobotResetResult(
            observation=RobotObservation(text="scene", task_name=spec.task_name),
            info={"data_source": "fake"},
        )

    def get_observation(self):
        from alphaapollo.common.execution.robotics.schemas import RobotObservation

        return RobotObservation(text="scene", task_name="pick_place_counter_to_cabinet")

    def execute(self, action):
        from alphaapollo.common.execution.robotics.schemas import (
            RobotObservation,
            RobotTransition,
        )

        assert action.command == "pick_place"
        assert dict(action.args) == {"object": "bowl", "location": "counter"}
        return RobotTransition(
            observation=RobotObservation(text="scene-done"),
            reward=1.0,
            done=True,
            success=True,
            termination_reason="success",
            steps_used=5,
            info={"action_is_effective": True},
        )

    def close(self) -> None:
        pass


class _SearchSession:
    def reset(self, extras: dict[str, Any]):
        assert extras["ground_truth"] == "Paris"
        assert extras["question"] == "question"
        return extras["question"], {"won": False}

    def step(self, action: str):
        assert action == "<answer>Paris</answer>"
        return "", 1.0, True, {"won": True}

    def close(self) -> None:
        pass


class _SokobanWorker:
    def reset(self, seed: int):
        assert seed == 7
        return "board", {"won": False}

    def step(self, action: int):
        assert action == 1
        return "solved", 10.0, True, {"won": True}

    def close(self) -> None:
        pass


class _WebShopClient:
    def reset(self, *, goal_idx: int | None, seed: int, split: str):
        assert (goal_idx, seed, split) == (3, 7, "test")
        return "shop", {
            "won": False,
            "available_actions": {"has_search_bar": True, "clickables": []},
        }

    def step(self, action: str):
        assert action == "search[red mug]"
        return (
            "results",
            0.0,
            False,
            {
                "won": False,
                "available_actions": {"has_search_bar": False, "clickables": ["Buy"]},
            },
        )

    def close(self) -> None:
        pass


@pytest.mark.parametrize(
    ("environment", "context", "action", "expected_done"),
    [
        (
            AlfWorldEnvironment(_AlfWorldWorker()),
            _context(),
            "<think>move</think><action>go north</action>",
            True,
        ),
        (
            SearchEnvironment(_SearchSession()),
            _context(ground_truth="Paris"),
            "<answer>Paris</answer>",
            True,
        ),
        (
            SokobanEnvironment(_SokobanWorker()),
            _context(),
            "<think>move</think><action>up</action>",
            True,
        ),
        (
            RoboticsEnvironment(_FakeRobotBackendForContract()),
            _context(task_name="pick_place_counter_to_cabinet"),
            '<think>plan</think><action>pick_place(object="bowl", location="counter")</action>',
            True,
        ),
        (
            WebShopEnvironment(_WebShopClient()),
            _context(goal_idx=3, split="test"),
            "<think>find it</think><action>search[red mug]</action>",
            False,
        ),
    ],
)
def test_task_environments_share_one_transition_contract(
    environment: BaseEnvironment[Any, str],
    context: EnvironmentContext,
    action: str,
    expected_done: bool,
) -> None:
    initialized = environment.init(context)
    assert initialized.observation

    transition = environment.step(action)

    assert isinstance(transition, EnvironmentTransition)
    assert transition.done is expected_done
    assert transition.action_valid is True
    assert (transition.termination_reason is not None) is expected_done
    assert (transition.success is not None) is expected_done
    environment.close()


def test_transition_rejects_inconsistent_terminal_fields() -> None:
    with pytest.raises(ValueError, match="require termination_reason"):
        EnvironmentTransition(observation="", reward=0.0, done=True)
    with pytest.raises(ValueError, match="success is defined only"):
        EnvironmentTransition(observation="", reward=0.0, done=False, success=False)


@pytest.mark.parametrize("reward", [True, "1.0", float("nan"), float("inf")])
def test_transition_rejects_non_numeric_or_non_finite_reward(reward: object) -> None:
    with pytest.raises((TypeError, ValueError), match="reward must"):
        EnvironmentTransition(observation="", reward=reward, done=False)  # type: ignore[arg-type]


def test_runtime_adapter_preserves_task_owned_termination() -> None:
    adapter = RuntimeEnvironmentAdapter(
        SearchEnvironment(_SearchSession()),
        session_id="episode-1",
        actor="solver",
        task_payload={"ground_truth": "Paris"},
    )
    observation, _ = adapter.init("system", "question")
    assert observation == "question"

    result = adapter.step("<answer>Paris</answer>")

    assert result["done"] is True
    assert result["reward"] == 1.0
    assert result["metadata"]["termination_reason"] == "success"


def test_builtin_registry_is_task_agnostic_and_complete() -> None:
    assert available_environments() == (
        "alfworld",
        "default",
        "robotics",
        "search",
        "sokoban",
        "webshop",
    )


class _Executor:
    def execute(self, request: ToolRequest, context: ExecutionContext) -> ToolResponse:
        assert context.session_id == "episode-1"
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout="42\n",
        )


def test_managed_no_tool_and_offline_tool_bridges_use_default_contract() -> None:
    context = ExecutionContext(session_id="episode-1")
    final = TextOnlyToolBridge().dispatch("answer", context)
    bridge = ExecutorToolBridge(
        _Executor(),
        max_tool_calls=1,
        allowed_tool_ids=("python",),
    )
    tool = bridge.dispatch("<python_code>6 * 7</python_code>", context)
    refused = bridge.dispatch("<python_code>7 * 8</python_code>", context)

    assert final.model_output == "answer"
    assert tool.response is not None and tool.response.stdout == "42\n"
    assert tool.record is not None
    assert refused.refusal_code == "budget_exhausted"
