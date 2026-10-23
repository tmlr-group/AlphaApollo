"""Copy/update contracts for records with frozen JSON payloads."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pytest

from alphaapollo.common.execution.robotics import (
    RobotAction,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)


def _payload() -> dict:
    return {"nested": [{"values": [0.1, 0.2]}]}


def _observation() -> RobotObservation:
    return RobotObservation(state=_payload(), backend_metadata=_payload(), timestamp="before")


@pytest.mark.parametrize(
    ("record", "changes"),
    [
        pytest.param(
            RobotTask("task", "fake", "before", "v1", backend_metadata=_payload()),
            {"instruction": "after"},
            id="task",
        ),
        pytest.param(_observation(), {"timestamp": "after"}, id="observation"),
        pytest.param(
            RobotAction("before", arguments=_payload(), provenance=_payload()),
            {"kind": "after"},
            id="action",
        ),
        pytest.param(
            RobotResetResult(_observation(), info=_payload()),
            {"info": {"seed": 7}},
            id="reset",
        ),
        pytest.param(
            RobotTransition(_observation(), 1, False, False, None, info=_payload()),
            {"steps_used": 2},
            id="transition",
        ),
    ],
)
def test_copy_preserves_nested_json_and_applies_updates(record, changes) -> None:
    before = record.to_dict()

    copied = record.copy()
    updated = record.copy(**changes)

    assert type(copied) is type(record)
    assert copied is not record
    assert copied == record
    assert copied.to_dict() == before
    assert json.loads(json.dumps(copied.to_dict(), allow_nan=False)) == before
    assert updated.to_dict() == {**before, **changes}
    assert record.to_dict() == before
    with pytest.raises(TypeError, match="unexpected"):
        record.copy(unknown_field=True)


def test_copy_replaces_whole_fields_and_isolates_mutable_json() -> None:
    original_input = _payload()
    action = RobotAction("continuous", arguments=original_input, provenance=_payload())
    replacement = {"targets": [{"values": [1.0]}]}

    copied = action.copy(arguments=replacement)
    original_input["nested"][0]["values"].append(99.0)
    replacement["targets"][0]["values"].append(99.0)
    exported = copied.to_dict()
    exported["arguments"]["targets"][0]["values"].append(99.0)
    exported["provenance"]["nested"][0]["values"].append(99.0)

    assert action.to_dict()["arguments"] == _payload()
    assert copied.to_dict() == {
        "kind": "continuous",
        "arguments": {"targets": [{"values": [1.0]}]},
        "provenance": _payload(),
    }
    with pytest.raises(TypeError):
        copied.arguments["targets"][0]["extra"] = True
    with pytest.raises(TypeError):
        copied.arguments["targets"][0]["values"][0] = 2.0
    with pytest.raises(TypeError):
        copied.provenance["nested"][0]["values"][0] = 2.0


@pytest.mark.parametrize(
    ("record", "field"),
    [
        (RobotTask("task", "fake", "instruction", "v1"), "backend_metadata"),
        (_observation(), "state"),
        (_observation(), "backend_metadata"),
        (RobotAction("continuous"), "arguments"),
        (RobotAction("continuous"), "provenance"),
        (RobotResetResult(_observation()), "info"),
        (RobotTransition(_observation(), 1, False, False, None), "info"),
    ],
)
def test_copy_isolates_and_freezes_each_json_field(record, field) -> None:
    replacement = _payload()
    updated = record.copy(**{field: replacement})
    copied = updated.copy()

    replacement["nested"][0]["values"].append(9)
    exported = copied.to_dict()
    exported[field]["nested"][0]["values"].append(9)

    assert updated.to_dict()[field] == _payload()
    assert copied.to_dict()[field] == _payload()
    frozen = getattr(copied, field)
    assert frozen is not getattr(updated, field)
    with pytest.raises(TypeError):
        frozen["nested"][0]["new"] = True
    with pytest.raises(TypeError):
        frozen["nested"][0]["values"][0] = 9


@pytest.mark.parametrize("state", [None, True, "text", 1, 1.25, [], [None, {"x": [1]}]])
def test_observation_copy_preserves_json_state_shapes(state) -> None:
    observation = RobotObservation(state=state)

    assert observation.copy(timestamp="after").to_dict() == {
        **observation.to_dict(),
        "timestamp": "after",
    }


def test_copy_preserves_dataclass_subclass_fields() -> None:
    @dataclass(frozen=True)
    class TaggedTask(RobotTask):
        tag: str = "original"

    task = TaggedTask("task", "fake", "instruction", "v1", backend_metadata=_payload())

    copied = task.copy(instruction="after", tag="updated")

    assert type(copied) is TaggedTask
    assert copied.tag == "updated"
    assert copied.instruction == "after"
    assert copied.to_dict()["backend_metadata"] == _payload()
    assert task.tag == "original"


@pytest.mark.parametrize(
    ("record", "changes", "message"),
    [
        pytest.param(
            RobotTask("task", "fake", "instruction", "v1"),
            {"backend_metadata": {"values": (1, 2)}},
            "non-JSON",
            id="task-tuple",
        ),
        pytest.param(_observation(), {"state": b"image"}, "non-JSON", id="state-bytes"),
        pytest.param(_observation(), {"state": (1, 2)}, "non-JSON", id="state-tuple"),
        pytest.param(
            RobotAction("continuous"),
            {"arguments": {1: "invalid-key"}},
            "string object keys",
            id="action-key",
        ),
        pytest.param(
            RobotResetResult(_observation()),
            {"info": {"reward": float("nan")}},
            "finite",
            id="reset-nan",
        ),
        pytest.param(
            RobotTransition(_observation(), 1, False, False, None),
            {"info": {"reward": float("inf")}},
            "finite",
            id="transition-infinity",
        ),
    ],
)
def test_copy_rejects_non_json_replacements(record, changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        record.copy(**changes)


def test_copy_does_not_normalize_explicitly_supplied_frozen_payloads() -> None:
    action = RobotAction("continuous", arguments=_payload())

    # Existing fields are thawed automatically; supplied updates retain the
    # constructor's plain-JSON contract, including nested mapping values.
    with pytest.raises(TypeError):
        action.copy(arguments=action.arguments)


@pytest.mark.parametrize(
    ("record", "changes", "error", "message"),
    [
        pytest.param(
            RobotTask("task", "fake", "instruction", "v1"),
            {"instruction": ""},
            ValueError,
            "instruction",
            id="task",
        ),
        pytest.param(_observation(), {"timestamp": 1}, TypeError, "timestamp", id="observation"),
        pytest.param(RobotAction("continuous"), {"kind": ""}, ValueError, "kind", id="action"),
        pytest.param(
            RobotResetResult(_observation()),
            {"observation": _observation().to_dict()},
            TypeError,
            "observation must be a RobotObservation",
            id="reset",
        ),
        pytest.param(
            RobotTransition(_observation(), 1, False, False, None),
            {"success": True},
            ValueError,
            "success requires a terminal transition",
            id="transition",
        ),
    ],
)
def test_copy_preserves_domain_validation(record, changes, error, message) -> None:
    with pytest.raises(error, match=message):
        record.copy(**changes)


@pytest.mark.parametrize(
    "record",
    [
        RobotResetResult(_observation(), info=_payload()),
        RobotTransition(_observation(), 1, False, False, None, info=_payload()),
    ],
    ids=["reset", "transition"],
)
def test_composite_copy_preserves_typed_observation_identity(record) -> None:
    # Composite constructors retain the typed observation rather than parsing
    # its serialized form or promising an independent deep copy of the record.
    assert record.copy().observation is record.observation

    replacement = _observation().copy(timestamp="after")
    assert record.copy(observation=replacement).observation is replacement
    assert record.observation.timestamp == "before"


def test_observation_copy_isolates_artifact_references() -> None:
    observation = RobotObservation(
        state=_payload(),
        artifact_refs=({"id": "frame", "contamination_flags": ["original"]},),
    )

    copied = observation.copy(timestamp="after")
    copied.artifact_refs[0].contamination_flags.append("copy-only")

    assert copied.artifact_refs[0] is not observation.artifact_refs[0]
    assert observation.artifact_refs[0].contamination_flags == ["original"]
