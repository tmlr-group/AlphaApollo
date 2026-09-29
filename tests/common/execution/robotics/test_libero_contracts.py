"""Fail early when a LIBERO benchmark loses a consumed public capability."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from alphaapollo.common.execution.robotics.backends.libero.contracts import (
    require_benchmark_contract,
)
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError


def _benchmark():
    async def start_episode(task):
        raise AssertionError("contract validation must not reset a simulator")

    def no_arguments():
        raise AssertionError("contract validation must not invoke benchmark methods")

    def one_argument(value):
        raise AssertionError("contract validation must not invoke benchmark methods")

    return SimpleNamespace(
        task_identity=one_argument,
        get_tasks=no_arguments,
        initial_states_available=one_argument,
        current_task_id=no_arguments,
        start_episode=start_episode,
        result=no_arguments,
        execute_action=one_argument,
        horizon=no_arguments,
        steps=no_arguments,
        native_env=no_arguments,
        cleanup=no_arguments,
    )


def test_public_contract_validation_has_no_simulator_side_effects():
    require_benchmark_contract(_benchmark())


@pytest.mark.parametrize("method", ["native_env", "execute_action", "cleanup"])
def test_missing_capability_names_the_incompatible_method(method):
    benchmark = _benchmark()
    delattr(benchmark, method)
    with pytest.raises(RobotProtocolError, match=f"requires callable {method}"):
        require_benchmark_contract(benchmark)


def test_new_required_parameter_is_rejected_before_reset():
    benchmark = _benchmark()
    benchmark.execute_action = lambda action, required_mode: None
    with pytest.raises(RobotProtocolError, match="incompatible execute_action signature"):
        require_benchmark_contract(benchmark)


def test_sync_start_episode_is_rejected_before_async_bridge():
    benchmark = _benchmark()
    benchmark.start_episode = lambda task: None
    with pytest.raises(RobotProtocolError, match="start_episode must be async"):
        require_benchmark_contract(benchmark)
