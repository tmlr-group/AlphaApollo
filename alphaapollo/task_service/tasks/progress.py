"""Bounded delivery journal; final messages reuse canonical runtime projections.

This journal never drives execution or resume. Replacement snapshots make browser
reconnect independent of retained delta history and avoid replay accounting.
"""

import hashlib
import json
import os
import time

from alphaapollo.task_service.display_data import pick, text
from alphaapollo.task_service.storage import atomic_json, read_json
from alphaapollo.task_service.tasks.projections import tool_arguments, tool_projection


class ProgressJournal:
    def __init__(self, folder):
        self.folder = folder
        self.state = {"version": 1, "seq": 0, "requests": []}
        self.seen, self.size = {}, 0
        self.started = time.monotonic()
        self.failed = False

    def __call__(self, event):
        if self.failed:
            return
        try:
            self.append(event)
        except Exception:
            # Delivery is observational. Preserve execution and canonical evidence.
            self.failed = True
            try:
                atomic_json(self.folder / "progress-error.json", {"unavailable": True})
            except OSError:
                pass

    def append(self, event):
        request_id, kind = event["request_id"], event["kind"]
        key = (request_id, kind, event.get("fragment"))
        payload = json.dumps(event, sort_keys=True, allow_nan=False).encode()
        digest = hashlib.sha256(payload).hexdigest()
        if key in self.seen:
            if self.seen[key] != digest:
                raise ValueError("conflicting progress event identity")
            return
        if self.size + len(payload) > 2 * 1024 * 1024 or self.state["seq"] >= 16384:
            raise ValueError("progress journal size limit reached")
        request = next((r for r in self.state["requests"] if r["request_id"] == request_id), None)
        if request is None:
            if len(self.state["requests"]) >= 4:
                raise ValueError("progress request limit reached")
            request = {"request_id": request_id, "text": "", "calls": {}, "state": "receiving"}
            self.state["requests"].append(request)
        if kind == "text_delta":
            request["text"] += event["text"]
        elif kind == "tool_arguments_delta":
            call = request["calls"].setdefault(str(event["tool_index"]), {"arguments": ""})
            call.update(id=event["call_id"], name=event["name"])
            call["arguments"] += event["arguments_delta"]
        elif kind == "generation_completed":
            request.update(
                response=event["response"], state="generated", text=event["response"]["content"]
            )
        elif kind == "turn_completed":
            request.update(transition=event["transition"], state="settled")
        elif kind == "generation_failed":
            request["state"] = "incomplete"
        elif kind != "generation_started":
            raise ValueError("unsupported progress event kind")
        self.state["seq"] += 1
        record = {
            "version": 1,
            "seq": self.state["seq"],
            "observed_s": time.monotonic() - self.started,
            **event,
        }
        wire = json.dumps(record, allow_nan=False).encode() + b"\n"
        fd = os.open(self.folder / "progress.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "ab") as out:
            out.write(wire)
            out.flush()
            os.fsync(out.fileno())
        atomic_json(self.folder / "progress.json", self.state)
        self.size += len(wire)
        self.seen[key] = digest


def progress_view(folder):
    try:
        if (folder / "progress-error.json").exists():
            raise ValueError("delivery failed")
        raw = read_json(folder, "progress.json")
        if raw["version"] != 1 or type(raw["seq"]) is not int or not 0 <= raw["seq"] <= 16384:
            raise ValueError("unsupported progress version/cursor")
        if not isinstance(raw["requests"], list) or len(raw["requests"]) > 4:
            raise ValueError("invalid progress records")
        requests = []
        for request in raw["requests"]:
            response = request.get("response")
            transition = request.get("transition", {})
            if response is None:
                calls = request.get("calls", {})
                if not isinstance(calls, dict) or len(calls) > 32:
                    raise ValueError("invalid progress calls")
                tools = [
                    {
                        "call_id": text(c.get("id")),
                        "name": text(c.get("name")),
                        "arguments": tool_arguments(c.get("arguments")),
                        "status": "arguments incomplete",
                        "attempted": False,
                        "result": None,
                    }
                    for c in calls.values()
                ]
            else:
                tools = tool_projection(response, transition)
            requests.append(
                {
                    "request_id": text(request["request_id"]),
                    "text": text(request["text"]),
                    "state": request["state"]
                    if request["state"] in {"receiving", "generated", "settled", "incomplete"}
                    else "incomplete",
                    "tools": tools,
                    "finish_reason": text((response or {}).get("finish_reason")),
                    "usage": pick(
                        (response or {}).get("usage"),
                        ("prompt_tokens", "completion_tokens", "total_tokens"),
                    )
                    or None,
                }
            )
        return {"version": 1, "seq": raw["seq"], "requests": requests}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {
            "version": 1,
            "seq": 0,
            "requests": [],
            "notice": "Live evidence is unavailable; inspect the preserved canonical run.",
        }
