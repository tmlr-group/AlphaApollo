"""Opt-in real Pi CLI regression with a constructed local provider (no model/GPU)."""

from __future__ import annotations

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.external.agents.pi import PiSession


@pytest.mark.parametrize(
    ("summary_failure", "summary_error"),
    [
        (False, None),
        (True, None),
        (False, "transient"),
        (False, "exhausted"),
        (False, "deterministic"),
        (False, "disabled"),
    ],
)
def test_real_pi_compacts_and_accounts_for_every_request(
    tmp_path: Path, summary_failure: bool, summary_error: str | None
):
    cli = os.environ.get("ALPHAAPOLLO_TEST_PI_CLI")
    if not cli:
        pytest.skip("set ALPHAAPOLLO_TEST_PI_CLI; uses only a local fake provider")
    requests = []
    normal_calls = 0
    summaries = 0
    failed_summaries = 0

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            nonlocal normal_calls, summaries, failed_summaries
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            summary = not body.get("tools")
            if summary:
                summaries += 1
            else:
                normal_calls += 1
            if summary and (
                summary_error in {"exhausted", "deterministic", "disabled"}
                or summary_error == "transient"
                and summaries == 1
            ):
                failed_summaries += 1
                status = 400 if summary_error == "deterministic" else 503
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {"error": {"message": f"{status} fixture provider rejection"}}
                    ).encode()
                )
                return
            if not summary and normal_calls == 2:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "error": {
                                "message": "maximum context length exceeded",
                                "type": "BadRequestError",
                            }
                        }
                    ).encode()
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if summary:
                delta = {
                    "role": "assistant",
                    "content": "A previous control completed. Continue with the next control.",
                }
                finish = "length" if summary_failure else "stop"
            elif normal_calls in (1, 3):
                delta = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"call-{normal_calls}",
                            "type": "function",
                            "function": {"name": "control_arm", "arguments": "{}"},
                        }
                    ],
                }
                finish = "tool_calls"
            else:
                delta = {"role": "assistant", "content": "done"}
                finish = "stop"
            for choices, usage in [
                ([{"index": 0, "delta": delta, "finish_reason": None}], None),
                ([{"index": 0, "delta": {}, "finish_reason": finish}], None),
                ([], {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}),
            ]:
                event = {
                    "id": "fixture",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "fixture",
                    "choices": choices,
                }
                if usage:
                    event["usage"] = usage
                self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    agent_dir = tmp_path / "pi"
    agent_dir.mkdir()
    model = {
        "id": "fixture",
        "input": ["text", "image"],
        "reasoning": True,
        "contextWindow": 262144,
        "maxTokens": 16384,
        "thinkingLevelMap": {"xhigh": "xhigh"},
        "compat": {"supportsReasoningEffort": True, "maxTokensField": "max_tokens"},
    }
    (agent_dir / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "fixture": {
                        "baseUrl": f"http://127.0.0.1:{server.server_port}/v1",
                        "api": "openai-completions",
                        "apiKey": "fixture",
                        "models": [model],
                    }
                }
            }
        )
    )
    (agent_dir / "settings.json").write_text(
        json.dumps(
            {
                "compaction": {"enabled": True, "reserveTokens": 32768, "keepRecentTokens": 1},
                "retry": {
                    "enabled": summary_error not in {None, "disabled"},
                    "maxRetries": 3,
                    "baseDelayMs": 2000,
                    "provider": {"maxRetries": 0},
                },
            }
        )
    )
    extension = tmp_path / "control.ts"
    extension.write_text("""
export default function(pi) {
  pi.registerTool({
    name: "control_arm", label: "control_arm", description: "fixture control",
    parameters: {type: "object", properties: {}},
    async execute() {
      return {content: [
        {type: "text", text: "observed ".repeat(1000)},
        {type: "image", mimeType: "image/png", data:
          "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jWZkAAAAASUVORK5CYII="},
      ], details: {}};
    },
  });
}
""")
    sampling = {"temperature": 0, "top_p": 1, "seed": 7, "max_tokens": 16384}
    session = PiSession(
        cli=cli,
        provider="fixture",
        model="fixture",
        thinking="xhigh",
        sampling=sampling,
        tool_mode="no_builtin",
        image_history_messages=2,
        isolate_discovery=True,
        timeout_s=60,
        extra_args=["-e", str(extension)],
        env={**os.environ, "PI_CODING_AGENT_DIR": str(agent_dir), "PI_OFFLINE": "1"},
    )
    try:
        outcome = session.run(
            AgentTask(
                task_id="compaction", system="Exercise the fixture controls.", prompt="Start."
            ),
            workspace=tmp_path,
        )
    finally:
        session.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert summaries > 0
    image_counts = [
        sum("data:image/" in json.dumps(m) for m in body["messages"]) for body in requests
    ]
    assert max(image_counts) in (1, 2)
    assert all(all(body.get(key) == value for key, value in sampling.items()) for body in requests)
    assert all(body.get("reasoning_effort") == "xhigh" for body in requests)
    assert outcome.provider_metadata["sampling_applied_requests"] == len(requests)
    assert len(outcome.provider_metadata["compaction_requests"]) == summaries
    assert outcome.usage["input"] == 100 * (len(requests) - 1 - failed_summaries)
    assert outcome.usage["output"] == 10 * (len(requests) - 1 - failed_summaries)
    retry_events = outcome.provider_metadata.get("compaction_retries", [])
    scheduled = [event for event in retry_events if event["type"] == "scheduled"]
    if summary_error in {"transient", "exhausted"}:
        assert [event["delayMs"] for event in scheduled] == (
            [2000] if summary_error == "transient" else [2000, 4000, 8000]
        )
        assert all(event["maxAttempts"] == 3 for event in scheduled)
        assert retry_events[-1]["type"] == "finished"
        assert retry_events[-1]["success"] is (summary_error == "transient")
        assert summaries == (2 if summary_error == "transient" else 4)
    else:
        assert retry_events == []
        assert summaries == 1
    if summary_failure or summary_error in {"exhausted", "deterministic", "disabled"}:
        assert outcome.termination_reason == "external_error"
        assert "compaction_error" in outcome.provider_metadata
        assert normal_calls == 2  # No uncontrolled fallback or repeated robot action.
    else:
        assert outcome.termination_reason == "final"
        assert normal_calls == 4
        assert [event.tool_call.id for event in outcome.events if event.kind == "tool_call"] == [
            "call-1",
            "call-3",
        ]
        assert any(row.get("result") for row in outcome.provider_metadata["compactions"])
