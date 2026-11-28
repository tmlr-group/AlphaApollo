"""Bounded llama.cpp observations, using Core's owned process execution.

Only the registered loopback status and token-count endpoints are admitted.
The child uses no SDK and starts no descendants. Core owns waiting, cancellation,
group cleanup and reaping; a child watchdog also stops after parent loss.
Closing this client does not establish server-side cancellation.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
from urllib.parse import urlsplit

REQUEST_LIMIT = 256 * 1024
RESPONSE_LIMIT = 1024 * 1024
_ENVELOPE_LIMIT = 2 * REQUEST_LIMIT + 32 * 1024


def _validate_endpoint(url, body):
    if not isinstance(url, str) or len(url) > 8192 or "\\" in url:
        raise ValueError("Local probe requires an explicit loopback endpoint")
    parsed = urlsplit(url)
    if (
        any(ord(c) <= 32 or ord(c) == 127 for c in url)
        or parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.port == 0
        or parsed.path not in {"/props", "/tokenize", "/v1/chat/completions/input_tokens"}
        or (body is None) != (parsed.path == "/props")
    ):
        raise ValueError("Local probe requires a supported loopback observation endpoint")


def request(url, *, body=None, timeout, cancelled=None):
    """Observe one admitted endpoint within a total timeout; never retry."""
    started = time.monotonic()
    import math
    import subprocess
    import tempfile
    from pathlib import Path

    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ValueError("Local probe timeout must be finite and positive")
    if cancelled is not None and not callable(cancelled):
        raise ValueError("Local probe cancellation must be callable")
    deadline = started + timeout
    _validate_endpoint(url, body)
    encoded = None
    if body is not None:
        content = bytearray()
        for part in json.JSONEncoder(allow_nan=False).iterencode(body):
            content.extend(part.encode())
            if len(content) > REQUEST_LIMIT:
                raise ValueError("Local probe request exceeds 256 KiB")
        encoded = content.decode()
    try:
        from alphacore.execution import owned_process
    except ImportError:
        raise RuntimeError("Local probes require AlphaCore owned process API v2 or newer") from None
    if getattr(owned_process, "PROCESS_GROUP_API_VERSION", 0) < 2:
        raise RuntimeError("Local probes require AlphaCore owned process API v2 or newer")

    def stopped():
        return bool(cancelled and cancelled()) or time.monotonic() >= deadline

    envelope = json.dumps(
        {"url": url, "body": encoded, "deadline": deadline, "parent": os.getpid()},
        allow_nan=False,
    ).encode()
    assert len(envelope) <= _ENVELOPE_LIMIT
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
        source.write(envelope)
        source.seek(0)
        try:
            result = owned_process.run_process_group(
                [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())],
                timeout=max(0.0, deadline - time.monotonic()),
                terminate_grace=0,
                cleanup_timeout=3,
                cancelled=stopped,
                stdin=source,
                stdout=output,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.TimeoutExpired, InterruptedError) as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError("Local probe exceeded its total timeout") from exc
            raise
        if result.returncode == 124:
            raise TimeoutError("Local probe exceeded its total timeout")
        if result.returncode == 2:
            raise ValueError("Local probe response exceeds 1 MiB")
        if result.returncode == 3:
            raise ValueError("Local probe refused an HTTP error or redirect")
        if result.returncode != 0:
            raise OSError("Local probe transport unavailable; server outcome is unknown")
        if cancelled is not None and cancelled():
            raise InterruptedError("Local probe cancelled")
        output.seek(0)
        raw = output.read(RESPONSE_LIMIT + 1)
        if len(raw) > RESPONSE_LIMIT:
            raise ValueError("Local probe response exceeds 1 MiB")
        try:
            value = json.loads(raw)
        except RecursionError as exc:
            raise ValueError("Local probe JSON exceeds the nesting limit") from exc
        if not isinstance(value, dict):
            raise ValueError("Local probe requires a JSON object response")
        return value


def _worker():
    envelope = sys.stdin.buffer.read(_ENVELOPE_LIMIT + 1)
    if len(envelope) > _ENVELOPE_LIMIT:
        return 1
    data = json.loads(envelope)
    _validate_endpoint(data["url"], data["body"])
    body = data["body"].encode() if data["body"] is not None else None
    if body is not None and len(body) > REQUEST_LIMIT:
        return 1

    def watch_owner():
        while os.getppid() == data["parent"]:
            remaining = data["deadline"] - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.05, remaining))
        os._exit(124)

    if os.getppid() != data["parent"] or time.monotonic() >= data["deadline"]:
        return 124
    threading.Thread(target=watch_owner, daemon=True).start()

    endpoint = urlsplit(data["url"])
    connection = http.client.HTTPConnection(
        endpoint.hostname,
        endpoint.port or 80,
        timeout=max(0.001, data["deadline"] - time.monotonic()),
    )
    try:
        connection.request(
            "GET" if body is None else "POST",
            endpoint.path,
            body=body,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        response = connection.getresponse()
        if not 200 <= response.status < 300:
            return 3
        raw = response.read(RESPONSE_LIMIT + 1)
        if time.monotonic() >= data["deadline"]:
            return 124
        if len(raw) > RESPONSE_LIMIT:
            return 2
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        return 0
    except (OSError, http.client.HTTPException):
        return 1
    finally:
        connection.close()


if __name__ == "__main__":
    # The response and HTTP handle are already settled. Avoid interpreter
    # teardown racing the watchdog after a timely response was flushed.
    os._exit(_worker())
