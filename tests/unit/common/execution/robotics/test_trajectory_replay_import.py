"""Standalone replay imports must not silently discard Pi tool evidence."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
REPLAY = ROOT / "docs/domains/robotics/replay"


@pytest.fixture
def importer(monkeypatch):
    modules = []
    for name in ("prepare", "prepare_selected"):
        spec = importlib.util.spec_from_file_location(name, REPLAY / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[1]


def receipt(end, *, ok=True):
    return {
        "episode_steps_used": end,
        "tool": {"ok": ok, "error": None if ok else "invalid gripper argument", "result": {}},
    }


def legacy(end, *, ok=True):
    return {
        "type": "tool_result",
        "toolName": "execute_vla" if ok else "move_to",
        "input": {"instruction": "move the bottle"},
        "content": [
            {"type": "text", "text": json.dumps({"content": json.dumps(receipt(end, ok=ok))})}
        ],
    }


def native(end, *, wrapped=False):
    payload = receipt(end)
    if wrapped:
        payload = {"content": json.dumps(payload)}
    return [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "toolCall",
                        "id": "call-1",
                        "name": "execute_vla",
                        "arguments": {"instruction": "move the bottle"},
                    }
                ],
            },
        },
        {
            "type": "message_end",
            "message": {
                "role": "toolResult",
                "toolCallId": "call-1",
                "toolName": "execute_vla",
                "content": [{"type": "text", "text": json.dumps(payload)}],
            },
        },
    ]


def audit(directory, events, name="audit-0/events.jsonl"):
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def test_legacy_preserves_zero_step_failures(importer, tmp_path):
    audit(tmp_path, [legacy(1), legacy(1, ok=False), legacy(1, ok=False), legacy(2)])
    segments = importer.tool_segments(tmp_path, 2)
    assert [(s["start"], s["end"]) for s in segments] == [(1, 1), (2, 1), (2, 1), (2, 2)]
    assert segments[1]["ok"] is False
    assert segments[1]["error"] == "invalid gripper argument"
    assert segments[0]["instruction"] == "move the bottle"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("name", ["audit-0/events.jsonl", "audit/pi-session/events.jsonl"])
def test_native_associates_arguments_with_receipts(importer, tmp_path, wrapped, name):
    audit(tmp_path, native(3, wrapped=wrapped), name)
    (segment,) = importer.tool_segments(tmp_path, 3)
    assert (segment["start"], segment["end"]) == (1, 3)
    assert segment["args"] == {"instruction": "move the bottle"}
    assert segment["instruction"] == "move the bottle"


def test_recorded_pi_event_sequence_is_not_double_counted(importer, tmp_path):
    # Retain the captured Pi event ordering, including repeated start/end and
    # turn_end announcements; substitute only the task-specific call and output.
    fixture = ROOT / "tests/unit/reasoning/runtime/fixtures/pi_bash_stream.jsonl"
    events = [json.loads(line) for line in fixture.read_text().splitlines()]
    for event in events:
        message = event.get("message", {})
        if message.get("role") == "toolResult":
            message["content"] = [{"type": "text", "text": json.dumps(receipt(3))}]
    audit(tmp_path, events)
    (segment,) = importer.tool_segments(tmp_path, 3)
    assert segment["tool"] == "bash"
    assert "command" in segment["args"]
    assert segment["end"] == 3


@pytest.mark.parametrize(
    ("events", "steps", "match"),
    [
        ([], 1, "cover 0 of 1"),
        ([{"type": "unrecognized"}], 1, "cover 0 of 1"),
        ([legacy(1)], 2, "cover 1 of 2"),
        ([legacy(2), legacy(1)], 2, "inconsistent tool step"),
        ([legacy(3)], 2, "inconsistent tool step"),
        ([legacy(True)], 1, "inconsistent tool step"),
        ([native(1)[1]], 1, "no matching assistant call"),
        ([native(1)[0]], 1, "missing tool results"),
        ([{"type": "tool_result", "content": []}], 1, "malformed robotics tool receipt"),
        (
            [{"type": "tool_result", "content": [{"type": "text", "text": "null"}]}],
            1,
            "expected receipt and tool arguments objects",
        ),
    ],
)
def test_incomplete_or_invalid_audits_fail(importer, tmp_path, events, steps, match):
    audit(tmp_path, events)
    with pytest.raises(ValueError, match=match):
        importer.tool_segments(tmp_path, steps)


def test_missing_audit_fails(importer, tmp_path):
    with pytest.raises(ValueError, match="missing Pi audit"):
        importer.tool_segments(tmp_path, 1)


def test_truncated_json_identifies_source_line(importer, tmp_path):
    path = audit(tmp_path, [legacy(1)])
    with path.open("a") as stream:
        stream.write('{"type":')
    with pytest.raises(ValueError, match=r"events.jsonl:2: invalid audit JSON"):
        importer.tool_segments(tmp_path, 1)


def test_zero_step_episode_keeps_recorded_failure(importer, tmp_path):
    audit(tmp_path, [legacy(0, ok=False)])
    (segment,) = importer.tool_segments(tmp_path, 0)
    assert (segment["start"], segment["end"]) == (1, 0)


@pytest.mark.parametrize("events", [None, [legacy(0)]])
def test_invalid_audit_stops_export_before_encoding(importer, tmp_path, monkeypatch, events):
    source = tmp_path / "selected"
    (source / "episode").mkdir(parents=True)
    observation = {"state": {"arms": {}, "instruction": "move the bottle"}}
    evidence = {
        "episode": {"episode_id": "review-regression"},
        "reset": {"observation": observation},
        "actions": [
            {
                "steps_before": 0,
                "transition": {"steps_used": 1, "observation": observation},
                "action": {"kind": "joint_position", "arguments": {"values": [0] * 14}},
            }
        ],
    }
    raw = json.dumps(evidence).encode()
    (source / "episode/episode.json").write_bytes(raw)
    (source / "selection.json").write_text(
        json.dumps(
            {
                "episode_id": "review-regression",
                "episode_sha256": hashlib.sha256(raw).hexdigest(),
                "policy_steps": 1,
            }
        )
    )
    if events is not None:
        audit(source, events)

    def unexpected_encoding(*args, **kwargs):
        pytest.fail("invalid audit reached video encoding")

    monkeypatch.setattr(importer, "encode", unexpected_encoding)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="missing Pi audit|cover 0 of 1"):
        importer.export(source, output, "unused")
    assert not output.exists()
