from __future__ import annotations

from dataclasses import replace

import pytest
from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.planning import DirectEvaluationMethod, DriverRequest
from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    PublicRobotProprioception,
    RobotAction,
    RobotActionCapabilities,
)
from alphaapollo.domains.robotics.tools import (
    PRIMITIVE_ACTION_LAYOUT,
    ActionCapabilityError,
)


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
    action_layout = PRIMITIVE_ACTION_LAYOUT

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


def test_run_scoped_quarantine_wrapper_preserves_preflight_contract():
    from alphaapollo.domains.robotics.planning.evaluator import RunScopedVLAAdapter

    adapter = _Adapter((_action(0), _action(1)))
    wrapped = RunScopedVLAAdapter(adapter, close_policy=lambda: None)
    method = DirectEvaluationMethod(wrapped)
    method.validate_action_capabilities(
        RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)
    )
    assert method.decide(_request()).actions == adapter.actions
    assert len(adapter.calls) == 1


def test_direct_method_rejects_a_non_native_chunk_without_slicing_it() -> None:
    method = DirectEvaluationMethod(_Adapter((_action(0),)))

    with pytest.raises(ValueError, match="prediction_horizon"):
        method.decide(_request(prediction_horizon=2))


def test_direct_method_uses_the_shared_action_capability_matcher() -> None:
    method = DirectEvaluationMethod(_Adapter((_action(0), _action(1))))

    method.validate_action_capabilities(
        RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)
    )

    incompatible = RobotActionCapabilities(
        native_layout=replace(PRIMITIVE_ACTION_LAYOUT, control_mode="absolute")
    )
    with pytest.raises(ActionCapabilityError, match="robot_action_capability_mismatch"):
        method.validate_action_capabilities(incompatible)


def test_legacy_adapter_remains_structurally_valid_but_cannot_pass_preflight() -> None:
    class LegacyAdapter:
        def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
            return VLAResult(
                actions=(_action(0), _action(1)),
                provider="legacy",
            )

    method = DirectEvaluationMethod(LegacyAdapter())

    assert len(method.decide(_request()).actions) == 2
    with pytest.raises(ActionCapabilityError, match="action_requirements_unavailable"):
        method.validate_action_capabilities(
            RobotActionCapabilities(native_layout=PRIMITIVE_ACTION_LAYOUT)
        )
