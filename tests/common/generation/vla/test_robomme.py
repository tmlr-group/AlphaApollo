"""CPU contracts for complete ordered RoboMME public history."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    PublicRobotProprioception,
    PublicRobotRGBView,
    RobotProtocolError,
)
from alphaapollo.common.execution.workspace import ArtifactStore
from alphaapollo.common.generation.vla.adapters.robomme import (
    HISTORY_CONFIG,
    POLICY_REVISION,
    RoboMMEAdapter,
)


class Policy:
    def __init__(self):
        identity = {
            "openpi_source_revision": POLICY_REVISION,
            "policy_config": "mme_vla_suite",
            "model_type": "mme_vla_suite",
        }
        self.provenance = {
            "expected": identity,
            "server_reported": {
                "alphaapollo": {
                    **identity,
                    "policy_seed": 7,
                    "history_config": HISTORY_CONFIG,
                    "exclusive_session": True,
                    "reset_ack": True,
                }
            },
        }
        self.calls = []
        self.error = None
        self.ack = True
        self.actions = np.arange(160, dtype=np.float32).reshape(20, 8)

    def infer(self, inputs):
        self.calls.append(inputs)
        if self.error:
            raise self.error
        if inputs.get("reset"):
            return {"reset_finished": self.ack}
        if inputs.get("add_buffer"):
            return {"add_buffer_finished": self.ack}
        return {"actions": self.actions}


@pytest.fixture
def frames(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    frames = []
    for index in range(5):
        views = []
        for camera, offset in (("fixed", 0), ("wrist", 20)):
            image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3) + index + offset
            stream = BytesIO()
            Image.fromarray(image).save(stream, format="PNG")
            ref = store.ref(store.put(stream.getvalue(), type_="image/png", created_by="test"))
            views.append(
                PublicRobotRGBView(
                    name=camera, role=camera + "_camera", artifact_ref=ref, orientation="raw"
                )
            )
        frames.append(
            PublicRobotObservation(
                rgb_views=views,
                proprioception=PublicRobotProprioception(
                    joint_positions_rad=[float(index)] * 7,
                    gripper_joint_positions_m=[index + 0.25, 99.0],
                ),
            )
        )
    return frames, store.get


def observation(frames, episode="one", start=2):
    return replace(frames[-1], history=tuple(frames), episode_id=episode, exec_start_idx=start)


def test_full_history_then_delta_and_reobserve_do_not_duplicate_buffers(frames):
    history, loader = frames
    policy = Policy()
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    result = adapter.infer(observation=observation(history[:3]), prompt="Keep Case")
    assert len(result.actions) == 20
    assert result.actions[-1].arguments["values"] == tuple(range(152, 160))
    assert policy.calls[0] == {"reset": True}
    buffer, current = policy.calls[1:]
    assert buffer["images"].shape == (3, 1, 2, 3, 3)
    np.testing.assert_array_equal(buffer["state"], [[i] * 7 + [i + 0.25] for i in range(3)])
    assert buffer["state"].dtype == np.float32
    assert buffer["exec_start_idx"] == 2
    np.testing.assert_array_equal(current["observation/image"], np.arange(18).reshape(2, 3, 3) + 2)
    assert current["prompt"] == "Keep Case"
    adapter.infer(observation=observation(history), prompt="Keep Case")
    assert len(policy.calls) == 5
    assert policy.calls[3]["exec_start_idx"] == 0
    np.testing.assert_array_equal(policy.calls[3]["state"][:, 0], [3, 4])
    adapter.infer(observation=observation(history), prompt="Keep Case")
    assert len(policy.calls) == 6
    assert not policy.calls[-1].get("add_buffer")


def test_each_episode_resets_and_forbids_old_episode_resumption(frames):
    history, loader = frames
    policy = Policy()
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    for name in ("one", "two"):
        adapter.infer(observation=observation(history[:3], episode=name), prompt="task")
    assert [call for call in policy.calls if call.get("reset")] == [{"reset": True}] * 2
    assert [len(call["state"]) for call in policy.calls if call.get("add_buffer")] == [3, 3]
    with pytest.raises(RobotProtocolError, match="resume"):
        adapter.infer(observation=observation(history[:3]), prompt="task")
    assert len(policy.calls) == 6


@pytest.mark.parametrize("change", ["rewrite", "reorder", "truncate", "start"])
def test_history_corruption_is_rejected_before_remote_mutation(frames, change):
    history, loader = frames
    policy = Policy()
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    adapter.infer(observation=observation(history), prompt="task")
    updated = list(history)
    start = 2
    if change == "rewrite":
        updated[0] = replace(updated[0], proprioception=updated[1].proprioception)
    elif change == "reorder":
        updated[0], updated[1] = updated[1], updated[0]
    elif change == "truncate":
        updated = updated[:3]
    else:
        start = 1
    with pytest.raises(RobotProtocolError, match="history"):
        adapter.infer(observation=observation(updated, start=start), prompt="task")
    assert len(policy.calls) == 3


@pytest.mark.parametrize("failure", ["ack", "timeout"])
def test_uncertain_reset_quarantines_without_retry(frames, failure):
    history, loader = frames
    policy = Policy()
    if failure == "ack":
        policy.ack = False
    else:
        policy.error = TimeoutError("late reset")
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    with pytest.raises((RobotProtocolError, TimeoutError)):
        adapter.infer(observation=observation(history), prompt="task")
    with pytest.raises(RuntimeError, match="quarantined"):
        adapter.infer(observation=observation(history), prompt="task")
    assert len(policy.calls) == 1


@pytest.mark.parametrize(
    "actions",
    [np.zeros((16, 8)), np.zeros((20, 7)), np.zeros((20, 8), dtype=int), np.full((20, 8), np.nan)],
)
def test_native_action_contract_rejects_invalid_policy_output(frames, actions):
    history, loader = frames
    policy = Policy()
    policy.actions = actions
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    with pytest.raises(RobotProtocolError):
        adapter.infer(observation=observation(history), prompt="task")


@pytest.mark.parametrize(
    "field,value",
    [
        ("exclusive_session", False),
        ("reset_ack", False),
        ("policy_seed", True),
        ("history_config", "wrong"),
    ],
)
def test_server_capabilities_are_mandatory(frames, field, value):
    _, loader = frames
    policy = Policy()
    policy.provenance["server_reported"]["alphaapollo"][field] = value
    with pytest.raises(ValueError, match=field):
        RoboMMEAdapter(policy=policy, load_artifact=loader)
    assert policy.calls == []


def test_claimed_digest_does_not_hide_rewritten_plain_tuple_history(frames):
    history, loader = frames
    policy = Policy()
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    result = adapter.infer(observation=observation(history), prompt="task")
    rewritten = list(history)
    rewritten[0] = replace(rewritten[0], proprioception=history[1].proprioception)
    with pytest.raises((RobotProtocolError, ValueError)):
        value = replace(
            observation(rewritten), history_digest=result.metadata["input"]["history_sha256"]
        )
        adapter.infer(observation=value, prompt="task")
    assert len(policy.calls) == 3


def test_plain_tuple_prefix_binds_early_artifact_content(frames):
    history, loader = frames
    policy = Policy()
    adapter = RoboMMEAdapter(policy=policy, load_artifact=loader)
    result = adapter.infer(observation=observation(history), prompt="task")
    changed = list(history)
    view = changed[0].rgb_views[0]
    ref = view.artifact_ref.model_copy(
        update={"location": view.artifact_ref.location + ".tampered"}
    )
    changed[0] = replace(
        changed[0], rgb_views=(replace(view, artifact_ref=ref), changed[0].rgb_views[1])
    )
    with pytest.raises((RobotProtocolError, ValueError)):
        value = replace(
            observation(changed), history_digest=result.metadata["input"]["history_sha256"]
        )
        adapter.infer(observation=value, prompt="task")
    assert len(policy.calls) == 3
