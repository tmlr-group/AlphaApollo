from __future__ import annotations

from typing import Any

import pytest

from alphaapollo.tool_execution import ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentTransition,
    ExecutorToolBridge,
    RuntimeEnvironmentAdapter,
    TextOnlyToolBridge,
    available_environments,
)
from alphaapollo.tool_execution.environments.alfworld import AlfWorldEnvironment
from alphaapollo.tool_execution.environments.search import SearchEnvironment
from alphaapollo.tool_execution.environments.sokoban import SokobanEnvironment
from alphaapollo.tool_execution.environments.webshop import WebShopEnvironment


def _context(**payload: Any) -> EnvironmentContext:
    return EnvironmentContext(
        session_id="episode-1",
        actor="solver",
        seed=7,
        user_prompt="question",
        task_payload=payload,
    )


def test_environment_context_repr_excludes_task_payload() -> None:
    canary = "PRIVATE-ENVIRONMENT-CONTEXT-CANARY"

    context = _context(answer=canary)

    assert context.task_payload == {"answer": canary}
    assert canary not in repr(context)


class _AlfWorldWorker:
    def reset(self, seed: int | None):
        assert seed == 7
        return "room", {"admissible_commands": ["go north"], "won": False}

    def step(self, action: str):
        assert action == "go north"
        return "goal", 1.0, True, {"won": True, "admissible_commands": []}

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


def test_webshop_environment_uses_its_provider_split_unless_task_overrides_it() -> None:
    resets = []

    class Client(_WebShopClient):
        def reset(self, *, goal_idx: int | None, seed: int, split: str):
            resets.append((goal_idx, seed, split))
            return "shop", {
                "won": False,
                "available_actions": {"has_search_bar": True, "clickables": []},
            }

    validation = WebShopEnvironment(Client(), default_split="test")
    validation.init(_context(goal_idx=3))
    explicit = WebShopEnvironment(Client(), default_split="test")
    explicit.init(_context(goal_idx=4, split="train"))

    assert resets == [(3, 7, "test"), (4, 7, "train")]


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
        "appworld",
        "circle_packing",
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
