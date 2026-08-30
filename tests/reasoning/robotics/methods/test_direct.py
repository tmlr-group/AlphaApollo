from __future__ import annotations

import pytest

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotAction,
)
from alphaapollo.common.execution.tools.robotics import VLAResult
from alphaapollo.reasoning.robotics import DirectEvaluationMethod, DriverRequest


def _observation() -> PublicRobotObservation:
    return PublicRobotObservation(
        proprioception=PublicRobotProprioception(joint_positions_rad=(0.1, 0.2))
    )


def _action(index: int) -> RobotAction:
    return RobotAction(
        kind="continuous",
        arguments={"values": [float(index)] * 7},
        provenance={"provider": "openpi", "chunk_index": index},
    )


def _request(*, prediction_horizon: int = 2) -> DriverRequest:
    return DriverRequest(
        episode_id="run:suite:000:000",
        instruction="pick up the cup",
        suite="libero_spatial",
        task_index=0,
        rollout_index=0,
        initial_state_index=0,
        observation=_observation(),
        prediction_horizon=prediction_horizon,
        remaining_policy_steps=20,
        call_index=0,
    )


class _Adapter:
    def __init__(self, actions: tuple[RobotAction, ...]) -> None:
        self.actions = actions
        self.calls: list[tuple[PublicRobotObservation, str]] = []

    def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
        self.calls.append((observation, prompt))
        return VLAResult(
            actions=self.actions,
            provider="openpi",
            model="pi05",
            metadata={"adapter": {"revision": "test-v1"}, "full": [1, 2, 3]},
        )


def test_direct_method_returns_the_complete_native_chunk_and_evidence() -> None:
    adapter = _Adapter((_action(0), _action(1)))
    method = DirectEvaluationMethod(adapter)

    decision = method.decide(_request())

    assert decision.actions == (_action(0), _action(1))
    assert decision.usage == {"vla_inference_calls": 1}
    assert decision.evidence["driver"] == "direct"
    assert decision.evidence["vla"]["native_action_count"] == 2  # type: ignore[index]
    assert decision.evidence["vla"]["metadata"] == {  # type: ignore[index]
        "adapter": {"revision": "test-v1"},
        "full": (1, 2, 3),
    }
    assert adapter.calls == [(_observation(), "pick up the cup")]


def test_direct_method_rejects_a_non_native_chunk_without_slicing_it() -> None:
    method = DirectEvaluationMethod(_Adapter((_action(0),)))

    with pytest.raises(ValueError, match="prediction_horizon"):
        method.decide(_request(prediction_horizon=2))
