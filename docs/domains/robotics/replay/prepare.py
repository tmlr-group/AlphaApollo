"""Package Direct VLA RoboDojo reports and their recorded observations for replay."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

CAMERAS = ("fixed_camera", "left_wrist_camera", "right_wrist_camera")
FPS = 12


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def encode(observations, camera, artifacts, dest, ffmpeg, preview=False):
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-c:v",
        "png",
        "-i",
        "pipe:0",
        *(["-vf", "scale=480:-2", "-filter_threads", "1"] if preview else []),
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "30" if preview else "21",
        "-g",
        str(FPS),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        try:
            for step, obs in enumerate(observations):
                digest = obs["backend_metadata"]["artifact_roles"].get(camera, "")
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"Step {step}: missing camera {camera}")
                blob = (artifacts / digest[:2] / digest).read_bytes()
                if hashlib.sha256(blob).hexdigest() != digest:
                    raise ValueError(f"Step {step}: {camera} image digest mismatch")
                proc.stdin.write(blob)
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Video encoding failed: {dest}")


def package(report, row, episode, episodes, ffmpeg, artifacts):
    spec = episode["episode"]
    eid = spec["episode_id"]
    print(eid, flush=True)
    case = spec["task"]["backend_metadata"]["case"]
    steps = episode["actions"]
    observations = [episode["reset"]["observation"]]
    commands = [None]
    for index, record in enumerate(steps):
        action = record["action"]
        if (
            record["phase"] != "policy"
            or record["steps_before"] != index
            or action["kind"] != "joint_position"
            or record["transition"]["steps_used"] != index + 1
        ):
            raise ValueError(f"{eid}: unsupported action or step numbering at {index}")
        command = action["arguments"]["values"]
        if len(command) != 14:
            raise ValueError(f"{eid}: expected a dual-arm joint action")
        commands.append(command)
        observations.append(record["transition"]["observation"])
    segments = []
    offset = 0
    for attempt in episode["driver_attempts"]:
        count = attempt["executed_actions"]
        if not count:
            continue
        request = attempt["request"]
        segments.append(
            dict(
                start=offset + 1,
                end=offset + count,
                instruction=request["instruction"],
                call=request["call_index"],
                horizon=request["prediction_horizon"],
            )
        )
        offset += count
    if offset != len(steps):
        raise ValueError(f"{eid}: policy calls cover {offset} of {len(steps)} steps")
    uid = hashlib.sha256(eid.encode()).hexdigest()[:20]
    manifest = dict(
        id=uid,
        episode=eid,
        task=case["runtime_task"],
        taskIndex=spec["task_index"],
        group=case["eval_seed"],
        layout=case["layout_id"],
        status=row["status"],
        instruction=observations[0]["state"]["instruction"],
        steps=len(steps),
        reason=episode["result"]["terminal_reason"],
        fps=FPS,
        cameras=CAMERAS,
        reportSha256=hashlib.sha256(report.read_bytes()).hexdigest(),
    )
    target = episodes / uid
    if target.exists():
        raise ValueError(f"{eid}: already in {episodes.parent}; use a fresh output directory")
    with tempfile.TemporaryDirectory(dir=episodes) as temp:
        dest = Path(temp) / uid
        dest.mkdir()
        for camera in CAMERAS:
            encode(observations, camera, artifacts, dest / (camera + ".mp4"), ffmpeg)
        frames = [
            dict(command=commands[index], arms=obs["state"]["arms"])
            for index, obs in enumerate(observations)
        ]
        write(dest / "actions.json", dict(segments=segments, frames=frames))
        write(dest / "episode.json", manifest)
        dest.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, help="Override the job's artifacts directory")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    parser.add_argument(
        "--index-only", action="store_true", help="Index an existing collection of episode packages"
    )
    args = parser.parse_args()
    if bool(args.reports) == args.index_only:
        parser.error("provide report files or --index-only")
    episodes = args.output / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    for report in args.reports:
        rows = {r["episode_id"]: r for r in read(report)["coverage"]["episodes"]}
        seen = set()
        for path in sorted((report.parent / "episodes").glob("*/episode.json")):
            episode = read(path)
            eid = episode["episode"]["episode_id"]
            if eid in rows:
                if eid in seen:
                    raise ValueError(f"Repeated episode {eid}")
                package(
                    report,
                    rows[eid],
                    episode,
                    episodes,
                    args.ffmpeg,
                    args.artifacts or report.parent.parent / "artifacts",
                )
                seen.add(eid)
        if not seen or seen != rows.keys():
            raise ValueError(f"{report}: missing episode evidence: {sorted(rows.keys() - seen)}")
    manifests = [read(p) for p in episodes.glob("*/episode.json")]
    if not manifests:
        raise ValueError(f"No packaged episodes in {episodes}")
    write(
        args.output / "catalog.json",
        sorted(manifests, key=lambda m: (m["taskIndex"], m["layout"], m["episode"])),
    )
    for name in ("index.html", "viewer.css", "viewer.js"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)


if __name__ == "__main__":
    main()
