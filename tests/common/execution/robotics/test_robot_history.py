"""Shared-prefix immutability, integrity and bounded-memory contracts."""

import copy
import hashlib
import tracemalloc

import pytest

from alphaapollo.common.artifacts import ArtifactRef
from alphaapollo.common.execution.robotics.history import History, Prefix
from alphaapollo.common.execution.robotics.schemas import (
    RobotObservation,
    to_public_robot_observation,
)


def reference(name):
    digest = hashlib.sha256(name.encode()).hexdigest()
    return ArtifactRef(id=digest, hash=digest, type="image/png", created_by="test")


def frame(front, wrist, value=0):
    return {"front": front.id, "wrist": wrist.id, "state": [float(value)] * 8}


def history():
    front, wrist = reference("front"), reference("wrist")
    return History("episode", 0, [frame(front, wrist)], [front, wrist])


def test_history_snapshot_is_deeply_immutable_after_append_and_mutating_handles():
    initial = history()
    digest = initial.digest
    handles = initial.refs
    handles[0].hash = "changed"
    current = initial.append([frame(*initial.refs, value=1)], initial.refs)
    assert initial.count == 1 and len(initial.frames) == 1
    assert current.count == 2 and current.prefix(1).digest == digest
    assert initial.digest == digest and initial.refs[0].hash != "changed"
    with pytest.raises(TypeError):
        initial.frames[0]["front"] = "changed"
    with pytest.raises(TypeError):
        initial.frames[0]["state"][0] = 99
    with pytest.raises(ValueError, match="stale"):
        initial.append([frame(*initial.refs)], initial.refs)
    assert copy.deepcopy(initial) is initial


@pytest.mark.parametrize("field", ["hash", "location"])
def test_digest_binds_artifact_records_as_well_as_frame_identifiers(field):
    first = history()
    refs = list(first.refs)
    setattr(refs[0], field, "tampered")
    second = History(first.episode_id, first.exec_start_idx, first.to_dict()["frames"], refs)
    assert second.digest != first.digest


def test_public_frame_mutation_cannot_rewrite_shared_history():
    source = history()
    view = Prefix(source, public=True)
    before = view[0].rgb_views[0].artifact_ref.hash
    view[0].rgb_views[0].artifact_ref.hash = "changed"
    assert view[0].rgb_views[0].artifact_ref.hash == before
    assert view.prefix(0).digest == source.prefix(0).digest


def test_only_validated_channel_bypasses_json_copy():
    source = history()
    with pytest.raises(ValueError, match="non-JSON"):
        RobotObservation(state={"public_history": source, "private": object()})
    with pytest.raises(TypeError, match="validated"):
        Prefix(object(), public=True)
    with pytest.raises(ValueError, match="eight finite"):
        History(
            "episode",
            0,
            [{"front": source.refs[0].id, "wrist": source.refs[1].id, "state": [float("nan")] * 8}],
            source.refs,
        )


def test_explicit_legacy_serialization_is_self_contained():
    source = history()
    current = source.append(
        [frame(reference("later-front"), reference("later-wrist"), 1)],
        [reference("later-front"), reference("later-wrist")],
    )
    observation = RobotObservation(
        state={
            "public_history": current,
            "proprio": {"joint_pos": [1.0] * 7, "gripper_qpos": [1.0]},
        },
        artifact_refs=(
            current.ref(current.frames[-1]["front"]),
            current.ref(current.frames[-1]["wrist"]),
        ),
        backend_metadata={
            "artifact_roles": {
                "fixed_camera": current.frames[-1]["front"],
                "wrist_camera": current.frames[-1]["wrist"],
            },
            "environment": {"image_orientation": "raw"},
        },
    )
    encoded = observation.to_dict()
    assert len(observation.artifact_refs) == 2 and len(encoded["artifact_refs"]) == 4
    decoded = RobotObservation(**encoded)
    assert decoded.to_dict() == encoded
    public = to_public_robot_observation(observation)
    assert type(public.history) is Prefix
    assert public.history_digest == current.digest


def test_full_horizon_retained_snapshots_have_linear_memory():
    front, wrist = reference("front"), reference("wrist")
    tracemalloc.start()
    try:
        value = History("episode", 0, [frame(front, wrist)], [front, wrist])
        snapshots = [RobotObservation(state={"public_history": value})]
        for index in range(1301):
            value = value.append([frame(front, wrist, index + 1)], [front, wrist])
            snapshots.append(RobotObservation(state={"public_history": value}))
        _, peak = tracemalloc.get_traced_memory()
        assert len(snapshots[0].state["public_history"].frames) == 1
        assert snapshots[-1].state["public_history"].count == 1302
        assert peak < 32 * 1024 * 1024
    finally:
        tracemalloc.stop()
