"""Import selected RoboDojo episodes and their Pi tool boundaries for replay."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from prepare import CAMERAS, FPS, encode, read, write


def tool_segments(directory, steps):
    segments = []
    previous = 0
    paths = sorted(
        set(directory.glob("audit*/events.jsonl")) | set(directory.glob("audit*/pi-*/events.jsonl"))
    )
    if not paths:
        raise ValueError(f"{directory}: missing Pi audit events.jsonl")
    for path in paths:
        pending = {}
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                where = f"{path}:{number}"
                try:
                    event = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{where}: invalid audit JSON") from exc
                if not isinstance(event, dict):
                    raise ValueError(f"{where}: expected an audit event object")
                if event.get("type") == "message_end":
                    message = event.get("message") or {}
                    if message.get("role") == "assistant":
                        for block in message.get("content", []):
                            if block.get("type") == "toolCall":
                                pending[block["id"]] = block
                        continue
                    if message.get("role") != "toolResult":
                        continue
                    call = pending.pop(message.get("toolCallId"), None)
                    if call is None or call.get("name") != message.get("toolName"):
                        raise ValueError(f"{where}: tool result has no matching assistant call")
                    args = call.get("arguments")
                    event = message
                elif event.get("type") == "tool_result":
                    args = event.get("input") or {}
                else:
                    continue
                try:
                    # Historical hook logs wrap the environment JSON in a bridge
                    # response; native Pi messages may contain that JSON directly.
                    texts = [b["text"] for b in event["content"] if b.get("type") == "text"]
                    receipt = json.loads(texts[0])
                    if isinstance(receipt, dict) and "episode_steps_used" not in receipt:
                        receipt = json.loads(receipt["content"])
                except (KeyError, IndexError, TypeError, ValueError):
                    raise ValueError(
                        f"{where}: unsupported or malformed robotics tool receipt"
                    ) from None
                if not isinstance(receipt, dict) or not isinstance(args, dict):
                    raise ValueError(f"{where}: expected receipt and tool arguments objects")
                end = receipt.get("episode_steps_used")
                if type(end) is not int or not previous <= end <= steps:
                    raise ValueError(f"{where}: inconsistent tool step {end}")
                tool = receipt.get("tool") or {}
                result = tool.get("result") or {}
                # Only export compact scalar feedback, never inline observation images.
                feedback = {
                    k: v
                    for k, v in result.items()
                    if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) <= 160)
                }
                segments.append(
                    dict(
                        tool=event["toolName"],
                        args=args,
                        instruction=args.get("instruction"),
                        ok=tool.get("ok"),
                        error=tool.get("error"),
                        feedback=feedback,
                        start=previous + 1,
                        end=end,
                    )
                )
                previous = end
        if pending:
            raise ValueError(f"{path}: missing tool results for {sorted(pending)}")
    if not segments or previous != steps:
        raise ValueError(f"{directory}: Pi tool receipts cover {previous} of {steps} steps")
    return segments


def export(directory, output, ffmpeg):
    selection = read(directory / "selection.json")
    raw = (directory / "episode/episode.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != selection["episode_sha256"]:
        raise ValueError(f"{directory}: selected episode digest mismatch")
    evidence = json.loads(raw)
    spec = evidence["episode"]
    eid = spec["episode_id"]
    uid = hashlib.sha256(eid.encode()).hexdigest()[:20]
    if eid != selection["episode_id"]:
        raise ValueError(f"{directory}: selection identity mismatch")
    actions = evidence["actions"]
    if len(actions) != selection["policy_steps"]:
        raise ValueError(f"{directory}: step count mismatch")
    observations = [evidence["reset"]["observation"]]
    frames = [dict(arms=observations[0]["state"]["arms"], command=None)]
    for i, action in enumerate(actions):
        tr = action["transition"]
        if action["steps_before"] != i or tr["steps_used"] != i + 1:
            raise ValueError(f"{eid}: unexpected recorded step {i}")
        obs = tr["observation"]
        observations.append(obs)
        cmd = action["action"]
        args = cmd["arguments"]
        frames.append(
            dict(
                kind=cmd["kind"],
                arms=obs["state"]["arms"],
                command=args.get("values") if cmd["kind"] == "joint_position" else None,
                arguments=args if cmd["kind"] != "joint_position" else None,
            )
        )
    segments = tool_segments(directory, len(actions))
    case = spec["task"]["backend_metadata"]["case"]
    manifest = dict(
        id=uid,
        episode=eid,
        task=case["runtime_task"],
        taskIndex=spec["task_index"],
        group=case["eval_seed"],
        layout=case["layout_id"],
        method=selection["condition"],
        status={"success": "valid_success", "failure": "valid_failure", "invalid": "invalid"}[
            selection["outcome"]
        ],
        instruction=observations[0]["state"]["instruction"],
        steps=len(actions),
        reason=selection["terminal_reason"],
        fps=FPS,
        cameras=CAMERAS,
        episodeSha256=digest,
        origin=selection["origin"],
    )
    episodes = output / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    dest = episodes / uid
    if dest.exists():
        raise ValueError(f"{eid}: already exists in {output}")
    with tempfile.TemporaryDirectory(dir=episodes) as scratch:
        work = Path(scratch) / uid
        work.mkdir()
        for camera in CAMERAS:
            encode(
                observations,
                camera,
                directory / "artifacts",
                work / (camera + ".mp4"),
                ffmpeg,
                preview=True,
            )
        write(work / "actions.json", dict(segments=segments, frames=frames))
        write(work / "episode.json", manifest)
        work.rename(dest)
    print(eid, len(actions), len(segments), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directories", nargs="+", type=Path, help="selected/<condition>/tXX/layout-N"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    args = parser.parse_args()
    for directory in args.directories:
        export(directory, args.output, args.ffmpeg)
