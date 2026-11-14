"""Agent run imports must link each planner call to the steps it executed."""

import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[5]
REPLAY = ROOT / "docs/domains/robotics/replay"
CAMERAS = ("fixed_camera", "left_wrist_camera", "right_wrist_camera")


@pytest.fixture
def importer(monkeypatch):
    for name in ("prepare", "prepare_run"):
        spec = importlib.util.spec_from_file_location(name, REPLAY / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def ffmpeg(tmp_path):
    """Stand in for FFmpeg: consume the input and create the output file."""
    path = tmp_path / "ffmpeg"
    path.write_text('#!/bin/sh\ncat >/dev/null\nfor a; do last=$a; done\n: > "$last"\n')
    path.chmod(0o755)
    return str(path)


def blob(step, camera, still=False):
    # A still scene renders the same PNG again: step 2 repeats step 1.
    if still and step == 2 and camera == "fixed_camera":
        step = 1
    return f"png-{step}-{camera}".encode()


def digest(step, camera, still=False):
    return hashlib.sha256(blob(step, camera, still)).hexdigest()


def observation(step, still=False):
    arms = {side: {"end_effector_position_m": [0, 0, step]} for side in ("left", "right")}
    return {
        "state": {"arms": arms, "instruction": "Sort the objects."},
        "backend_metadata": {"artifact_roles": {c: digest(step, c, still) for c in CAMERAS}},
    }


def planner_turn(messages, content, *calls):
    tool_calls = [
        {"id": i, "function": {"name": f"mcp__alphaapollo__{n}", "arguments": json.dumps(a)}}
        for i, n, a in calls
    ]
    return {
        "generation_request": {"messages": messages},
        "generation_response": {"content": content, "tool_calls": tool_calls},
    }


def environment_turn(tool, steps, args=None, **extra):
    turn = {
        "request": {"call_id": "c-" + tool, "tool_id": tool, "arguments": args or {}},
        "episode_steps_before": steps[0],
        "episode_steps_after": steps[1],
        "disposition": "dispatch_returned",
        "tool_response": {"exit_code": 0, "stdout": "{}"},
    }
    turn.update(extra)
    return turn


def run_directory(tmp_path, name="run-a", *, tool="move_to", still=False, edit=None):
    run = tmp_path / name
    for step in range(3):
        for camera in CAMERAS:
            path = run / "artifacts" / digest(step, camera, still)[:2] / digest(step, camera, still)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob(step, camera, still))
    image = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(blob(2, "fixed_camera", still)).decode(),
        },
    }
    system = {"role": "system", "content": "Control the robot."}
    user = {"role": "user", "content": "Sort the objects."}
    call = {"id": "toolu_1", "function": {"name": f"mcp__alphaapollo__{tool}", "arguments": "{}"}}
    reply = {"role": "assistant", "content": "Reach.", "tool_calls": [call]}
    result = {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": json.dumps(image) + '\n{"episode_steps_used": 2}',
    }
    agent = {
        "robotics_execution": {
            "turns": [
                {
                    "request": {"call_id": "c1", "tool_id": "move_to", "arguments": {"x": 0.1}},
                    "episode_steps_before": 0,
                    "episode_steps_after": 2,
                    "tool_response": {
                        "exit_code": 0,
                        "stdout": json.dumps({"reached": False, "stop_reason": "stalled"}),
                    },
                },
                {"normalization": "prose", "episode_steps_before": 2, "episode_steps_after": 2},
            ]
        },
        "trajectory": {
            "final_text": "Done.",
            "metadata": {"external": {"agent": "claude_code", "model": "m"}},
            "turns": [
                {
                    "generation_request": {"messages": [system, user]},
                    "generation_response": {"content": "Reach.", "tool_calls": [call]},
                },
                {
                    "generation_request": {"messages": [system, user, reply, result]},
                    "generation_response": {"content": "Done.", "tool_calls": []},
                },
            ],
        },
    }
    views = [
        {"role": c, "image_handle": {"artifact_id": digest(0, c), "media_type": "image/png"}}
        for c in CAMERAS
    ]
    evidence = {
        "episode": {
            "episode_id": "e1",
            "task_index": 5,
            "task": {
                "backend_metadata": {
                    "case": {"runtime_task": "classify_objects", "eval_seed": 1, "layout_id": 1}
                }
            },
        },
        "reset": {"observation": observation(0, still)},
        "actions": [
            {
                "steps_before": i,
                "action": {"kind": "eef_pose", "arguments": {"x": 0.1}},
                "transition": {"steps_used": i + 1, "observation": observation(i + 1, still)},
            }
            for i in range(2)
        ],
        "result": {"terminal_reason": "task_success"},
        "driver_attempts": [
            {
                "request": {"observation": {"rgb_views": views}},
                "decision": {"evidence": {"agent": agent}},
            }
        ],
    }
    if edit:
        edit(agent)
    (run / "episodes/x").mkdir(parents=True)
    (run / "episodes/x/episode.json").write_text(json.dumps(evidence))
    report = {"coverage": {"episodes": [{"episode_id": "e1", "status": "valid_success"}]}}
    (run / "report.json").write_text(json.dumps(report))
    return run


def export(importer, run, output, ffmpeg):
    raw = (run / "episodes/x/episode.json").read_bytes()
    row = json.loads((run / "report.json").read_text())["coverage"]["episodes"][0]
    importer.export(run, row, raw, json.loads(raw), output, ffmpeg, None)
    (episode,) = (output / "episodes").iterdir()
    return episode


def test_planner_turns_link_calls_steps_and_seen_frames(importer, tmp_path, ffmpeg):
    episode = export(importer, run_directory(tmp_path), tmp_path / "out", ffmpeg)
    actions = json.loads((episode / "actions.json").read_text())
    planner = json.loads((episode / "planner.json").read_text())
    manifest = json.loads((episode / "episode.json").read_text())

    (segment,) = actions["segments"]
    assert (segment["start"], segment["end"], segment["turn"]) == (1, 2, 0)
    assert segment["feedback"] == {"reached": False, "stop_reason": "stalled"}
    assert [len(t["context"]) for t in planner["turns"]] == [2, 4]
    (call,) = planner["turns"][0]["calls"]
    assert call["segment"] == 0 and call["args"] == {}
    result = planner["messages"][call["result"]]
    assert result["text"] == '{"episode_steps_used": 2}'
    (seen,) = result["images"]
    assert planner["images"][seen]["step"] == 2
    assert planner["images"][seen]["camera"] == "fixed_camera"
    assert [planner["images"][i]["step"] for i in planner["initialImages"]] == [0, 0, 0]
    assert (episode / planner["images"][seen]["src"]).exists()
    assert manifest["planner"] is True and manifest["method"] == "claude_code · m"


def test_same_episode_from_two_runs_gets_two_ids(importer, tmp_path, ffmpeg):
    output = tmp_path / "out"
    export(importer, run_directory(tmp_path, "run-a"), output, ffmpeg)
    raw = (run_directory(tmp_path, "run-b") / "episodes/x/episode.json").read_bytes()
    importer.export(
        tmp_path / "run-b", {"status": "invalid"}, raw, json.loads(raw), output, ffmpeg, None
    )
    assert len(list((output / "episodes").iterdir())) == 2


def test_mismatched_planner_call_fails_before_writing(importer, tmp_path, ffmpeg):
    run = run_directory(tmp_path, tool="control_arm")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="no matching environment call"):
        export(importer, run, output, ffmpeg)
    assert not any((output / "episodes").iterdir())


def test_uncovered_steps_fail(importer, tmp_path, ffmpeg):
    run = run_directory(tmp_path)
    path = run / "episodes/x/episode.json"
    evidence = json.loads(path.read_text())
    agent = evidence["driver_attempts"][0]["decision"]["evidence"]["agent"]
    agent["robotics_execution"]["turns"][0]["episode_steps_after"] = 1
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="cover"):
        export(importer, run, tmp_path / "out", ffmpeg)


def test_planner_image_links_the_frame_at_its_call(importer, tmp_path, ffmpeg):
    episode = export(importer, run_directory(tmp_path, still=True), tmp_path / "out", ffmpeg)
    planner = json.loads((episode / "planner.json").read_text())
    (call,) = planner["turns"][0]["calls"]
    (seen,) = planner["messages"][call["result"]]["images"]
    assert planner["images"][seen]["step"] == 2


def test_planner_image_is_never_linked_to_a_future_step(importer, tmp_path, ffmpeg):
    images = importer.Images([observation(i) for i in range(3)], tmp_path / "images", ffmpeg)
    later_frame = blob(2, "fixed_camera")

    early = images.table[images.store("image/png", later_frame, at=1)]
    actual = images.table[images.store("image/png", later_frame, at=2)]

    assert "step" not in early and "camera" not in early
    assert actual["step"] == 2
    assert actual["camera"] == "fixed_camera"
    assert early["src"] == actual["src"]


def test_missing_planner_trajectory_fails(importer, tmp_path, ffmpeg):
    run = run_directory(tmp_path, edit=lambda agent: agent["trajectory"].update(turns=[]))
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="no planner trajectory"):
        export(importer, run, output, ffmpeg)
    assert not any((output / "episodes").iterdir())


def malformed_then_retry(agent):
    error = {"tool_id": "move_to", "code": "invalid_arguments", "message": "x is required"}
    agent["robotics_execution"]["turns"][:1] = [
        {
            "normalization": "malformed",
            "tool_error": error,
            "disposition": "rejected",
            "episode_steps_before": 0,
            "episode_steps_after": 0,
        },
        environment_turn("move_to", (0, 2), {"x": 0.1}),
    ]
    turns = agent["trajectory"]["turns"]
    first = turns[0]["generation_request"]["messages"]
    turns.insert(0, planner_turn(first, "Try.", ("toolu_0", "move_to", {})))


def test_malformed_call_keeps_its_place_and_error(importer, tmp_path, ffmpeg):
    episode = export(
        importer, run_directory(tmp_path, edit=malformed_then_retry), tmp_path / "out", ffmpeg
    )
    segments = json.loads((episode / "actions.json").read_text())["segments"]
    assert [(s["start"], s["end"], s["ok"], s["turn"]) for s in segments] == [
        (1, 0, False, 0),
        (1, 2, True, 1),
    ]
    assert segments[0]["error"] == "invalid_arguments: x is required"


def parallel_out_of_order(agent):
    agent["robotics_execution"]["turns"][:0] = [
        environment_turn(
            "inspect_image",
            (0, 0),
            {"camera": "right"},
            disposition="local_handler",
            local_handler={"outcome": "success"},
        ),
        environment_turn(
            "inspect_image",
            (0, 0),
            {"camera": "left"},
            disposition="local_handler",
            local_handler={"outcome": "failure"},
        ),
    ]
    turns = agent["trajectory"]["turns"]
    first = turns[0]["generation_request"]["messages"]
    turns.insert(
        0,
        planner_turn(
            first,
            "Look.",
            ("toolu_a", "inspect_image", {"camera": "left"}),
            ("toolu_b", "inspect_image", {"camera": "right"}),
        ),
    )


def test_parallel_calls_pair_by_arguments(importer, tmp_path, ffmpeg):
    episode = export(
        importer, run_directory(tmp_path, edit=parallel_out_of_order), tmp_path / "out", ffmpeg
    )
    planner = json.loads((episode / "planner.json").read_text())
    segments = json.loads((episode / "actions.json").read_text())["segments"]
    left, right = planner["turns"][0]["calls"]
    assert segments[left["segment"]]["args"] == {"camera": "left"}
    assert segments[left["segment"]]["ok"] is False
    assert segments[right["segment"]]["args"] == {"camera": "right"}


def test_finish_claim_is_not_an_error(importer, tmp_path, ffmpeg):
    def finish(agent):
        agent["robotics_execution"]["turns"][1] = environment_turn(
            "finish", (2, 2), disposition="finish_claim", tool_response=None
        )
        last = agent["trajectory"]["turns"][-1]["generation_response"]
        last["tool_calls"] = [
            {"id": "toolu_f", "function": {"name": "mcp__alphaapollo__finish", "arguments": "{}"}}
        ]

    episode = export(importer, run_directory(tmp_path, edit=finish), tmp_path / "out", ffmpeg)
    segments = json.loads((episode / "actions.json").read_text())["segments"]
    assert (segments[-1]["tool"], segments[-1]["ok"], segments[-1]["error"]) == (
        "finish",
        None,
        None,
    )
