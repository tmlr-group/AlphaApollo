"""Package agent-planned RoboDojo runs, including what the planner saw, for replay.

Reads an Apollo run directory (report.json, episodes/*/episode.json and
artifacts/) and exports, per episode, the camera videos, the per-step robot
state, one segment per tool call, and the planner's turns. The planner record
comes from the agent-neutral trajectory Apollo keeps for every external agent,
so no harness-specific log is needed.
"""

import argparse
import base64
import binascii
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from prepare import CAMERAS, FPS, encode, read, write

VALID = ("valid_success", "valid_failure")


def steps_and_frames(evidence, eid):
    observations = [evidence["reset"]["observation"]]
    frames = [dict(arms=observations[0]["state"]["arms"], command=None)]
    for i, action in enumerate(evidence["actions"]):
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
    return observations, frames


def agents(evidence):
    for attempt in evidence["driver_attempts"]:
        if attempt["decision"]["evidence"].get("agent"):
            yield attempt


def receipt(response):
    """The tool's JSON result, as compact scalars and short lists."""
    try:
        result = json.loads(response.get("stdout") or "")
    except ValueError:
        return {}
    if not isinstance(result, dict):
        return {}
    return {
        k: v
        for k, v in result.items()
        if isinstance(v, (int, float, bool))
        or (isinstance(v, str) and len(v) <= 160)
        or (isinstance(v, list) and len(v) <= 8 and all(isinstance(x, (int, float)) for x in v))
    }


def tool_segments(agent, steps, eid):
    segments = []
    previous = 0
    for turn in agent["robotics_execution"]["turns"]:
        if turn.get("normalization") == "prose":  # A text reply carries no tool call.
            continue
        # A malformed call has no request, only the error it was rejected with.
        request = turn.get("request") or {}
        failure = turn.get("tool_error") or {}
        start, end = turn["episode_steps_before"], turn["episode_steps_after"]
        if start != previous or not start <= end <= steps:
            raise ValueError(
                f"{eid}: environment turn {turn.get('environment_turn')} covers steps {start}–{end}"
            )
        response = turn.get("tool_response") or {}
        handler = turn.get("local_handler") or {}
        disposition = turn.get("disposition")
        if failure or disposition == "budget_rejected":
            ok = False
        elif disposition == "finish_claim":
            ok = None  # A claim; the environment decides success.
        elif handler:
            ok = handler.get("outcome") == "success"
        else:
            ok = response.get("exit_code") == 0
        error = None
        if ok is False:
            error = (
                ": ".join(filter(None, (failure.get("code"), failure.get("message"))))
                or turn.get("rejection_reason")
                or response.get("stderr")
                or disposition
            )
        args = request.get("arguments") or {}
        segments.append(
            dict(
                tool=request.get("tool_id") or failure.get("tool_id"),
                args=args,
                instruction=args.get("instruction"),
                ok=ok,
                error=error,
                feedback=receipt(response),
                start=start + 1,
                end=end,
            )
        )
        previous = end
    if previous != steps:
        raise ValueError(f"{eid}: tool calls cover {previous} of {steps} steps")
    return segments


class Images:
    """Store each image the planner received once, linked to its recorded frame."""

    def __init__(self, observations, directory, ffmpeg):
        # Renders repeat while the scene is still, so one digest can match many steps.
        self.frames = {}
        for step, obs in enumerate(observations):
            for camera, digest in obs["backend_metadata"]["artifact_roles"].items():
                self.frames.setdefault(digest, []).append(dict(step=step, camera=camera))
        self.directory = directory
        self.ffmpeg = ffmpeg
        self.table = {}

    def add(self, media_type, data, at=None):
        try:
            blob = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError):
            raise ValueError("planner image is not valid base64") from None
        return self.store(media_type, blob, at)

    def store(self, media_type, blob, at=None):
        """Link to the latest matching frame at or before step ``at``."""
        digest = hashlib.sha256(blob).hexdigest()
        matches = self.frames.get(digest, [])
        if at is not None:
            matches = [m for m in matches if m["step"] <= at][-1:] or matches
        frame = matches[0] if matches else {}
        key = digest[:20] + (f"-{frame['step']}" if frame else "")
        if key not in self.table:
            self.directory.mkdir(exist_ok=True)
            path = self.directory / (digest[:20] + ".jpg")
            if not path.exists():
                subprocess.run(
                    [
                        self.ffmpeg,
                        "-v",
                        "error",
                        "-nostdin",
                        "-i",
                        "pipe:0",
                        "-q:v",
                        "3",
                        "-y",
                        str(path),
                    ],
                    input=blob,
                    check=True,
                )
            entry = dict(src="images/" + path.name, sha256=digest, mediaType=media_type)
            entry.update(frame)
            self.table[key] = entry
        return key


def blocks(content):
    """Split flattened MCP content back into text and image blocks."""
    if isinstance(content, str):
        items = []
        for line in content.split("\n"):
            try:
                value = json.loads(line)
            except ValueError:
                value = None
            items.append(value if isinstance(value, dict) and "type" in value else line)
    else:
        items = list(content or [])
    for item in items:
        if isinstance(item, str):
            yield "text", item
        elif item.get("type") == "text":
            yield "text", item.get("text") or ""
        elif item.get("type") == "image" and (item.get("source") or {}).get("type") == "base64":
            yield "image", (item["source"].get("media_type"), item["source"]["data"])
        elif item.get("type") == "image_url":
            url = (item.get("image_url") or {}).get("url", "")
            if url.startswith("data:") and ";base64," in url:
                head, data = url[5:].split(";base64,", 1)
                yield "image", (head, data)
            else:
                yield "text", json.dumps(item)
        else:
            yield "text", json.dumps(item)


def calls_of(raw):
    out = []
    for call in raw or []:
        function = call.get("function") or call
        args = function.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        out.append(dict(id=call.get("id"), name=function.get("name"), args=args))
    return out


def planner(attempt, segments, images, artifacts, eid):
    trajectory = attempt["decision"]["evidence"]["agent"].get("trajectory") or {}
    turns = trajectory.get("turns") or []
    if not turns:
        raise ValueError(f"{eid}: the agent record has no planner trajectory")
    messages, index = [], {}
    result_step = {}  # Tool call id -> last step its result could show.

    def intern(message):
        key = hashlib.sha256(
            json.dumps(message, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        if key not in index:
            text, pictures = [], []
            for kind, value in blocks(message.get("content")):
                if kind == "text":
                    text.append(value)
                else:
                    pictures.append(
                        images.add(*value, result_step.get(message.get("tool_call_id")))
                    )
            entry = dict(role=message.get("role"), text="\n".join(text).strip("\n"))
            if pictures:
                entry["images"] = pictures
            if message.get("tool_calls"):
                entry["calls"] = calls_of(message["tool_calls"])
            if message.get("tool_call_id"):
                entry["callId"] = message["tool_call_id"]
            index[key] = len(messages)
            messages.append(entry)
        return index[key]

    # The episode request holds the observation the agent was started with.
    initial = []
    for view in attempt["request"]["observation"].get("rgb_views") or []:
        digest = view["image_handle"]["artifact_id"]
        blob = (artifacts / digest[:2] / digest).read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"{eid}: initial {view['role']} image digest mismatch")
        initial.append(images.store(view["image_handle"].get("media_type"), blob, 0))
    rows = []
    position = 0
    for turn in turns:
        request = turn.get("generation_request") or {}
        response = turn.get("generation_response") or {}
        context = [intern(m) for m in request.get("messages") or []]
        calls = calls_of(response.get("tool_calls"))
        # A turn's calls run as the next len(calls) environment turns. Parallel
        # calls may finish in any order, so pair them by tool and arguments.
        window = list(range(position, position + len(calls)))
        if window and window[-1] >= len(segments):
            raise ValueError(
                f"{eid}: planner calls in turn {len(rows) + 1} have no environment step"
            )
        for call in calls:
            name = call["name"].rsplit("__", 1)[-1]
            same = [p for p in window if segments[p]["tool"] in (name, None)]
            exact = [p for p in same if segments[p]["args"] == call["args"]]
            if not same:
                raise ValueError(
                    f"{eid}: planner call {call['name']} has no matching environment call"
                )
            chosen = (exact or same)[0]
            window.remove(chosen)
            segments[chosen]["turn"] = len(rows)
            call["segment"] = chosen
            result_step[call["id"]] = segments[chosen]["end"]
        position += len(calls)
        rows.append(
            dict(
                context=context,
                text=response.get("content") or "",
                reasoning=response.get("reasoning_content") or "",
                calls=calls,
                finish=response.get("finish_reason"),
                usage=response.get("usage") or {},
            )
        )
    if position != len(segments):
        missing = len(segments) - position
        raise ValueError(f"{eid}: {missing} environment calls have no planner turn")
    # The tool results a call returned appear in later contexts, keyed by call id.
    results = {m["callId"]: i for i, m in enumerate(messages) if m.get("callId")}
    for row in rows:
        for call in row["calls"]:
            if call["id"] in results:
                call["result"] = results[call["id"]]
    metadata = trajectory.get("metadata") or {}
    external = metadata.get("external") or {}
    return dict(
        agent={
            k: external.get(k)
            for k in ("agent", "model", "cli_version", "total_cost_usd", "num_turns", "stop_reason")
        },
        runtimeSeconds=metadata.get("runtime_seconds"),
        finalText=trajectory.get("final_text") or "",
        initialImages=initial,
        messages=messages,
        turns=rows,
        images=images.table,
    )


def export(run, row, raw, evidence, output, ffmpeg, method):
    spec = evidence["episode"]
    eid = spec["episode_id"]
    # Runs reuse episode ids, so the run directory is part of the identity.
    uid = hashlib.sha256(f"{run.resolve().name}\n{eid}".encode()).hexdigest()[:20]
    episodes = output / "episodes"
    episodes.mkdir(parents=True, exist_ok=True)
    if (episodes / uid).exists():
        raise ValueError(f"{eid}: already exists in {output}")
    observations, frames = steps_and_frames(evidence, eid)
    steps = len(evidence["actions"])
    found = list(agents(evidence))
    if len(found) != 1:
        raise ValueError(f"{eid}: expected one agent record, found {len(found)}")
    segments = tool_segments(found[0]["decision"]["evidence"]["agent"], steps, eid)
    case = spec["task"]["backend_metadata"]["case"]
    with tempfile.TemporaryDirectory(dir=episodes) as scratch:
        work = Path(scratch) / uid
        work.mkdir()
        trace = planner(
            found[0],
            segments,
            Images(observations, work / "images", ffmpeg),
            run / "artifacts",
            eid,
        )
        model = trace["agent"]
        for camera in CAMERAS:
            encode(
                observations,
                camera,
                run / "artifacts",
                work / (camera + ".mp4"),
                ffmpeg,
                preview=True,
            )
        write(work / "actions.json", dict(segments=segments, frames=frames))
        write(work / "planner.json", trace)
        write(
            work / "episode.json",
            dict(
                id=uid,
                episode=eid,
                task=case["runtime_task"],
                taskIndex=spec["task_index"],
                group=case["eval_seed"],
                layout=case["layout_id"],
                method=method or " · ".join(filter(None, (model.get("agent"), model.get("model")))),
                status=row["status"] if row["status"] in VALID else "invalid",
                instruction=observations[0]["state"]["instruction"],
                steps=steps,
                reason=evidence["result"].get("terminal_reason"),
                fps=FPS,
                cameras=CAMERAS,
                episodeSha256=hashlib.sha256(raw).hexdigest(),
                origin=run.resolve().name,
                planner=True,
            ),
        )
        os.rename(work, episodes / uid)
    print(eid, steps, len(segments), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Apollo run directories")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", help="Label for these runs (default: agent · model)")
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    args = parser.parse_args()
    for run in args.runs:
        rows = {r["episode_id"]: r for r in read(run / "report.json")["coverage"]["episodes"]}
        seen = set()
        for path in sorted((run / "episodes").glob("*/episode.json")):
            raw = path.read_bytes()
            evidence = json.loads(raw)
            eid = evidence["episode"]["episode_id"]
            if eid in rows:
                if eid in seen:
                    raise ValueError(f"Repeated episode {eid}")
                export(run, rows[eid], raw, evidence, args.output, args.ffmpeg, args.method)
                seen.add(eid)
            del raw, evidence
        if seen != rows.keys():
            raise ValueError(f"{run}: missing episode evidence: {sorted(rows.keys() - seen)}")


if __name__ == "__main__":
    main()
