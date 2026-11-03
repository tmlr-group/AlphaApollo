from dataclasses import replace

import numpy as np
import pytest

from alphaapollo.common.execution.robotics.backends.vlabench.observation import convert
from alphaapollo.common.execution.robotics.schemas import (
    PublicRobotProprioception,
    to_public_robot_observation,
)
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation.vla.adapters.vlabench_openpi import (
    VLABENCH_OPENPI_ADAPTER_IDENTITY,
    VLABenchOpenPIAdapter,
    VLABenchOpenPIProtocolError,
)


class Policy:
    def __init__(self):
        identity = VLABENCH_OPENPI_ADAPTER_IDENTITY
        expected = {
            "openpi_source_revision": identity.openpi_source_revision,
            "policy_config": identity.policy_config,
            "checkpoint_identity": "test/pi0",
        }
        self.provenance = {
            "expected": expected,
            "server_reported": {
                "alphaapollo": {
                    **expected,
                    "schema_version": 1,
                    "checkpoint_identity_verified": False,
                }
            },
            "endpoint": "ws://127.0.0.1:8000",
            "client": "constructed-policy",
        }
        self.actions = np.zeros((50, 7), dtype=np.float32)

    def infer(self, inputs):
        self.inputs = inputs
        return {"actions": self.actions}


def test_public_facades_resolve_the_canonical_vlabench_adapter():
    import alphaapollo.common.generation.vla as vla
    import alphaapollo.common.generation.vla.adapters as adapters

    for facade in (vla, adapters):
        assert facade.VLABenchOpenPIAdapter is VLABenchOpenPIAdapter
        assert facade.VLABENCH_OPENPI_ADAPTER_IDENTITY is VLABENCH_OPENPI_ADAPTER_IDENTITY


@pytest.fixture(params=[0.0, 1.0], ids=["open", "closed"])
def inputs(tmp_path, request):
    store = ArtifactStore(tmp_path)
    raw = {
        "rgb": np.stack([np.full((480, 480, 3), index, np.uint8) for index in range(4)]),
        "ee_state": np.array([0.1, -0.4, 1.0, 1.0, 0.0, 0.0, 0.0, request.param]),
        "instruction": "pick the apple",
    }
    obs = to_public_robot_observation(convert(raw, store=store, steps=0))
    policy = Policy()
    return VLABenchOpenPIAdapter(policy=policy, load_artifact=store.get), policy, obs


def test_policy_receives_reference_views_state_and_unchanged_absolute_actions(inputs):
    adapter, policy, obs = inputs
    # Import the real client image tools when installed; no simulator import.
    pytest.importorskip("openpi_client.image_tools")
    policy.actions[:, :3] = 2.5
    result = adapter.infer(observation=obs, prompt="pick the apple")
    assert len(result.actions) == 50
    assert result.actions[0].arguments["values"][:3] == (2.5, 2.5, 2.5)
    assert policy.inputs["observation/image"][0, 0, 0] == 2
    assert policy.inputs["observation/second_image"][0, 0, 0] == 0
    assert policy.inputs["observation/wrist_image"][0, 0, 0] == 3
    assert policy.inputs["observation/image"].shape == (480, 480, 3)
    assert obs.proprioception.gripper_joint_positions_m is None
    expected_flag = float(obs.proprioception.gripper_closed)
    np.testing.assert_allclose(
        policy.inputs["observation/state"], [0.1, 0, 0.22, 0, 0, 0, expected_flag]
    )


def test_adapter_rejects_missing_closed_signal_without_guessing_from_joint_positions(inputs):
    adapter, policy, obs = inputs
    unknown = replace(
        obs,
        proprioception=PublicRobotProprioception(
            end_effector_position_m=obs.proprioception.end_effector_position_m,
            end_effector_quaternion_xyzw=obs.proprioception.end_effector_quaternion_xyzw,
            gripper_joint_positions_m=(0.04, 0.04),
        ),
    )
    with pytest.raises(VLABenchOpenPIProtocolError, match="gripper_closed"):
        adapter.infer(observation=unknown, prompt="pick")
    assert not hasattr(policy, "inputs")


def test_adapter_rejects_missing_camera_and_invalid_chunk(inputs):
    adapter, _, obs = inputs
    with pytest.raises(VLABenchOpenPIProtocolError, match="missing"):
        adapter.infer(observation=replace(obs, rgb_views=obs.rgb_views[:-1]), prompt="pick")
    with pytest.raises(VLABenchOpenPIProtocolError, match="exactly 50"):
        adapter._validated_actions({"actions": np.zeros((49, 7))})
    with pytest.raises(VLABenchOpenPIProtocolError, match="NaN"):
        adapter._validated_actions({"actions": np.full((50, 7), float("nan"))})
