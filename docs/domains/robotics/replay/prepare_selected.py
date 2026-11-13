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
    for path in sorted(directory.glob("audit*/events.jsonl")):
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event["type"] != "tool_result":
                    continue
                try:
                    wrapper = json.loads(event["content"][0]["text"])
                    receipt = json.loads(wrapper["content"])
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
                end = receipt.get("episode_steps_used")
                if not isinstance(end, int) or not previous <= end <= steps:
                    raise ValueError(f"{path}: inconsistent tool step {end}")
                tool = receipt.get("tool") or {}
                args = event.get("input") or {}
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
