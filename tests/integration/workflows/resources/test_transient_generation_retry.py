"""Transient provider failures are retried, recorded and bounded by the clock."""

import json
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import openai
import pytest
from alphacore.generation.base import GenerationRequest, SamplingOptions

import alphaapollo.workflows.setup.runtime as runtime_resources

COMPLETION = {
    "id": "chatcmpl-constructed",
    "object": "chat.completion",
    "created": 0,
    "model": "constructed",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.fixture
def server():
    """A local chat endpoint answering with a scripted list of status codes."""
    statuses, calls = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status = statuses.pop(0) if statuses else 200
            calls.append(status)
            body = COMPLETION if status == 200 else {"error": {"message": "constructed"}}
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/v1", statuses, calls
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture
def sleeps(monkeypatch):
    waited = []
    monkeypatch.setattr(runtime_resources.time, "sleep", waited.append)
    return waited


def _backend(base_url, **options):
    spec = runtime_resources._validate_backend_options(
        {
            "type": "openai_compatible",
            "options": {"base_url": base_url, "max_retries": 0, **options},
        },
        where="constructed",
    )
    return runtime_resources._build_backend(spec, verifier_formats={})


def _request():
    return GenerationRequest(
        request_id="constructed",
        model="constructed",
        messages=({"role": "user", "content": "hi"},),
        sampling=SamplingOptions(temperature=0.0, max_tokens=8, top_p=1.0),
    )


def test_recorded_retries_replace_hidden_sdk_retries_by_default(server):
    base_url, _, _ = server
    for options, expected in (({}, 3), ({"max_retries": 2}, 0), ({"stream": True}, 0)):
        spec = runtime_resources._validate_backend_options(
            {
                "type": "openai_compatible",
                "options": {"base_url": base_url, "max_retries": 0, **options},
            },
            where="constructed",
        )
        assert spec.options["transient_retries"] == expected


def test_a_502_is_retried_with_backoff_and_recorded(server, sleeps):
    base_url, statuses, calls = server
    statuses.extend([502, 503])
    backend = _backend(base_url)
    try:
        (response,) = backend.generate_batch([_request()])
    finally:
        backend.close()
    assert response.content == "ok"
    assert calls == [502, 503, 200]
    assert sleeps == [5.0, 10.0]
    retries = response.backend_metadata["transient_retries"]
    assert [(r["retry"], r["status_code"], r["backoff_s"]) for r in retries] == [
        (1, 502, 5.0),
        (2, 503, 10.0),
    ]


def test_a_400_is_not_retried(server, sleeps):
    base_url, statuses, calls = server
    statuses.append(400)
    backend = _backend(base_url)
    try:
        with pytest.raises(openai.BadRequestError):
            backend.generate_batch([_request()])
    finally:
        backend.close()
    assert calls == [400] and sleeps == []


def test_attempts_are_bounded_and_the_count_is_reported(server, sleeps):
    base_url, statuses, calls = server
    statuses.extend([502] * 10)
    backend = _backend(base_url)
    try:
        with pytest.raises(openai.InternalServerError) as raised:
            backend.generate_batch([_request()])
    finally:
        backend.close()
    assert calls == [502] * 4
    assert sleeps == [5.0, 10.0, 20.0]
    assert "transient generation retries" in "".join(raised.value.__notes__)


def test_retry_never_outlasts_the_episode_clock(server, sleeps):
    base_url, statuses, calls = server
    statuses.extend([502, 502])
    backend = _backend(base_url)
    previous = signal.signal(signal.SIGALRM, lambda *a: None)
    # 8 s left: the 5 s backoff fits, the next 10 s one would not.
    signal.setitimer(signal.ITIMER_REAL, 8.0)
    try:
        with pytest.raises(openai.InternalServerError):
            backend.generate_batch([_request()])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        backend.close()
    assert calls == [502, 502] and sleeps == [5.0]
