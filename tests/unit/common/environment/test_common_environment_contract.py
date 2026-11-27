from __future__ import annotations

from importlib import import_module
from typing import Any

import pytest

from alphaapollo.tool_execution import ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.tool_execution.environments import (
    DefaultEnvironment,
    EnvironmentContext,
    EnvironmentTransition,
    ExecutorToolBridge,
    TextOnlyToolBridge,
    available_environments,
    create_environment,
)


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


@pytest.mark.parametrize(
    ("action", "expected_done"),
    [
        ("Final answer: 42", True),
        ("<python_code>6 * 7</python_code>", False),
    ],
)
def test_default_environment_preserves_the_shared_transition_contract(
    action: str,
    expected_done: bool,
) -> None:
    environment = DefaultEnvironment(
        tool_bridge=ExecutorToolBridge(_Executor(), allowed_tool_ids=("python",)),
    )
    initialized = environment.init(_context())
    assert initialized.observation

    transition = environment.step(action)

    assert isinstance(transition, EnvironmentTransition)
    assert transition.done is expected_done
    assert transition.action_valid is True
    assert transition.termination_reason == ("model_output" if expected_done else None)
    assert transition.success is None
    assert transition.reward == 0.0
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


def test_builtin_registry_is_task_agnostic_and_complete() -> None:
    assert available_environments() == (
        "appworld",
        "circle_packing",
        "default",
        "robotics",
    )


@pytest.mark.parametrize("name", ["alfworld", "search", "sokoban"])
def test_registry_refuses_removed_benchmark_environments(name: str) -> None:
    with pytest.raises(KeyError, match="unknown environment"):
        create_environment(name)
    with pytest.raises(KeyError, match="unknown environment"):
        create_environment(name.upper())


@pytest.mark.parametrize("module", ["alfworld", "search", "sokoban", "provider"])
def test_removed_benchmark_modules_are_not_importable(module: str) -> None:
    name = f"alphaapollo.tool_execution.environments.{module}"
    with pytest.raises(ModuleNotFoundError) as caught:
        import_module(name)
    assert caught.value.name == name


def test_registry_refuses_the_retired_webshop_environment() -> None:
    with pytest.raises(KeyError, match="WebShop has been retired"):
        create_environment("WebShop")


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
