"""CPU-side NCU launcher: immutable request to an operator-owned profiling worker."""

import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))

import argparse
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path


def publish_request(path, request):
    """Publish complete bytes without replacing an existing attempt identity."""
    temp = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp")
    stream = temp.open("x", encoding="utf-8")
    try:
        with stream:
            json.dump(request, stream)
        try:
            # Same-directory hard linking is atomic and refuses an existing name.
            os.link(temp, path)
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8")) != request:
                raise ValueError("Conflicting profiling request for existing id") from None
    finally:
        temp.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--queue", type=Path, required=True)
    p.add_argument("--wait-seconds", type=float, default=600)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    if not math.isfinite(a.wait_seconds) or a.wait_seconds <= 0:
        raise ValueError("A finite positive wait bound is required")
    request = json.loads((a.run / "request.json").read_text())
    # Preserve frozen bytes: text-mode universal newlines change CRLF source.
    with (a.run / "harness.py").open("rb") as stream:
        source = stream.read(1024 * 1024 + 1)
    if len(source) > 1024 * 1024:
        raise ValueError("Oversized profiling harness")
    if hashlib.sha256(source).hexdigest() != request["sha256"]:
        raise ValueError("Profiling source identity mismatch")
    request["harness_source"] = source.decode("utf-8")
    identifier = request["id"]
    if len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
        raise ValueError("Invalid profiling id")
    request_path = a.queue / "inbox" / (identifier + ".json")
    publish_request(request_path, request)
    response = a.queue / "outbox" / (identifier + ".json")
    deadline = time.monotonic() + a.wait_seconds
    while not response.exists():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1.0, remaining))
    if response.exists():
        data = json.loads(response.read_text())
        if not isinstance(data, dict):
            raise ValueError("Invalid profiling response: expected an object")
        if data.get("id") != identifier or data.get("sha256") != request["sha256"]:
            raise ValueError("Profiling response identity mismatch")
        result = data.get("result")
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("status"), str)
            or not result["status"].strip()
        ):
            raise ValueError("Invalid profiling response: result requires a nonempty status")
        summary = data.get("summary", "")
        analysis = data.get("analysis")
        if not isinstance(summary, str) or (
            analysis is not None and not isinstance(analysis, dict)
        ):
            raise ValueError("Invalid profiling response: summary/analysis types")
        # Validate the whole envelope before writing any consumer-side artifacts.
        (a.run / "summary.txt").write_text(summary[:24000])
        if analysis is not None:
            (a.run / "analysis.json").write_text(json.dumps(analysis))
    else:
        result = {"status": "profiling_queue_timeout", "reason": "No worker response; not a score"}
    (a.run / "result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
