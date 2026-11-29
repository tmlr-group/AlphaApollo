"""Durable serial provider queue. Credentials stay in the transport process."""

import fcntl
import hashlib
import json
import os
import time
import uuid
from http.client import HTTPException
from pathlib import Path

from examples.bio.minicell.assets import require

from .config import read, save
from .experiment import validate_reply


def usage(queue, config):
    settled = unknown = reserved = 0
    for path in Path(queue).glob("*/started.json"):
        response = path.with_name("response.json")
        tokens = (
            (read(response).get("usage") or {}).get("total_tokens") if response.exists() else None
        )
        if type(tokens) is int and tokens >= 0:
            settled += tokens
        else:
            unknown += 1
            reserved += read(path)["reserved_tokens"]
    limit = config.planner.max_total_tokens
    approval = Path(queue) / "budget-authorization.json"
    if approval.exists():
        value = read(approval)
        require(
            set(value)
            == {"config_sha256", "original_limit", "approved_total_limit", "authorization"}
            and value["config_sha256"] == config.identity()
            and value["original_limit"] == limit
            and type(value["approved_total_limit"]) is int
            and value["approved_total_limit"] > limit
            and isinstance(value["authorization"], str)
            and bool(value["authorization"].strip()),
            "invalid explicit budget authorization",
        )
        limit = value["approved_total_limit"]
    return {
        "known_tokens": settled,
        "unknown_attempts": unknown,
        "unknown_reserved_tokens": reserved,
        "charged_tokens": settled + reserved,
        "limit": limit,
    }


def serve_one(queue, config, send):
    """Hold one process lock for the whole queue; no automatic retries.

    A saved success is reused. A start receipt without a settled result may have
    consumed tokens; it blocks another attempt and keeps its reservation charged.
    """
    queue = Path(queue)
    queue.mkdir(parents=True, exist_ok=True)
    with (queue / ".transport.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _serve_one(queue, config, send)


def _serve_one(queue, config, send):
    for request in sorted(queue.glob("*/request.json")):
        path = request.parent
        if (path / "response.json").exists():
            continue
        require(
            not (path / "started.json").exists(),
            "unsettled provider request requires inspection: " + path.name,
        )
        body = read(request)
        identity = queue / "identity.json"
        if identity.exists():
            require(read(identity) == {"config_sha256": config.identity()}, "queue config changed")
        else:
            save(identity, {"config_sha256": config.identity()})
        require(
            body["model"] == config.planner.model
            and body["reasoning"] == {"effort": config.planner.reasoning_effort},
            "queue model settings changed",
        )
        require(
            body["tool_choice"] == "required" and body["parallel_tool_calls"] is False,
            "queue tool policy changed",
        )
        cost = usage(queue, config)
        require(
            cost["charged_tokens"] + config.planner.max_request_tokens <= cost["limit"],
            "token admission limit reached; no request sent",
        )
        save(
            path / "started.json",
            {"time": time.time(), "reserved_tokens": config.planner.max_request_tokens},
        )
        try:
            reply = send(body, config.planner.timeout_s)
            save(path / "response.json", reply)
            validate_reply(reply, config)
        except Exception as error:
            save(
                path / "failure.json",
                {"type": type(error).__name__, "message": str(error), "time": time.time()},
            )
            raise
        save(queue / "usage.json", usage(queue, config))
        return path.name
    return None


def parse_stream(lines, *, model, provider_identity, timeout_s):
    """Parse only public function calls/text and usage; omit private reasoning."""
    started = time.monotonic()
    completed = None
    calls = {}
    text = ""
    for line in lines:
        if time.monotonic() - started > timeout_s:
            raise TimeoutError("provider stream deadline")
        if not line.startswith(b"data: ") or line[6:] == b"[DONE]":
            continue
        event = json.loads(line[6:])
        kind = event.get("type")
        if kind in {"response.output_item.added", "response.output_item.done"}:
            item = event.get("item", {})
            if item.get("type") == "function_call":
                calls[item["id"]] = {"name": item["name"], "arguments": item.get("arguments", "")}
        elif kind == "response.function_call_arguments.delta" and event.get("item_id") in calls:
            calls[event["item_id"]]["arguments"] += event.get("delta", "")
        elif kind == "response.function_call_arguments.done" and event.get("item_id") in calls:
            calls[event["item_id"]]["arguments"] = event["arguments"]
        elif kind == "response.output_text.delta":
            text += event.get("delta", "")
        elif kind in {
            "response.completed",
            "response.done",
            "response.incomplete",
            "response.failed",
        }:
            completed = event.get("response", {})
            break
        elif kind == "error":
            raise RuntimeError("provider stream error")
    require(completed is not None, "no settled provider response; usage unknown")
    require(completed.get("model") == model, "response model differs from requested model")
    final_calls = [
        {"name": x["name"], "arguments": x["arguments"]}
        for x in completed.get("output", [])
        if x.get("type") == "function_call"
    ]
    result = {
        "status": completed.get("status"),
        "model": completed.get("model"),
        "provider_identity": provider_identity,
        "usage": completed.get("usage"),
        "text": text,
        "calls": [
            {"name": x["name"], "arguments": json.loads(x["arguments"])}
            for x in final_calls or calls.values()
        ],
    }
    return result


def service_https(queue, cfg, endpoint):
    from urllib.parse import urlparse
    from urllib.request import Request, urlopen

    from examples.bio.minicell.allocation.config import save

    queue = Path(queue)
    if urlparse(endpoint).scheme != "https":
        raise ValueError("provider endpoint must use HTTPS")
    token = os.environ.get("OPENAI_API_KEY")
    if not token:
        raise ValueError("supply OPENAI_API_KEY only in the transport process")

    def send(body, timeout_s):
        directory = queue / "provider-streams"
        directory.mkdir(parents=True, exist_ok=True)
        raw = directory / (uuid.uuid4().hex + ".sse")
        request = Request(
            endpoint,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        # Preserve provider-exposed reasoning and metadata in the original stream.
        # Authentication headers are never written to the transcript.
        with raw.open("xb") as transcript:
            raw.chmod(0o600)
            trailing_read_error = None
            try:
                with urlopen(request, timeout=timeout_s) as response:
                    started = time.monotonic()

                    def lines():
                        for line in response:
                            if time.monotonic() - started > timeout_s:
                                raise TimeoutError("provider transcript deadline")
                            transcript.write(line)
                            transcript.flush()
                            yield line.rstrip(b"\r\n")

                    stream = lines()
                    reply = parse_stream(
                        stream,
                        model=cfg.planner.model,
                        provider_identity=cfg.planner.provider_identity,
                        timeout_s=timeout_s,
                    )
                    # parse_stream stops at the settled event; preserve the SSE
                    # separator and any trailing provider metadata as well.
                    try:
                        for _ in stream:
                            pass
                    except (OSError, HTTPException) as error:
                        # A settled response remains usable after a trailing disconnect.
                        trailing_read_error = type(error).__name__
                    return reply
            finally:
                transcript.flush()
                metadata = {
                    "stream_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                    "request_sha256": hashlib.sha256(
                        json.dumps(body, sort_keys=True).encode()
                    ).hexdigest(),
                }
                if trailing_read_error is not None:
                    metadata["trailing_read_error"] = trailing_read_error
                save(
                    raw.with_suffix(".json"),
                    metadata,
                )

    return {"serviced": serve_one(queue, cfg, send), "usage": usage(queue, cfg)}


def main():
    """Service one request through an operator-supplied Responses endpoint."""
    import argparse

    from .config import load_config

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--queue", required=True, type=Path)
    parser.add_argument("--endpoint", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    print(json.dumps(service_https(args.queue, cfg, args.endpoint)))


if __name__ == "__main__":
    main()
