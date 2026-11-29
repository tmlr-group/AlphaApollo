"""Test Pi 1.5.0 continuation and the per-invocation budget against a local provider."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from alphaapollo.reasoning.agents import AgentTask
from alphaapollo.reasoning.agents.external.agents.pi import PiSession


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def do_POST(self):
        capture = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, capture))
        self.server.conversation_ids.append(self.headers.get("X-Conversation-ID"))
        text = json.dumps(capture["messages"])
        if "REASONING-LIMIT" in str(capture["messages"][-1].get("content", "")):
            delta = {"role": "assistant", "reasoning_content": "unfinished fixture reasoning"}
            stop = "length"
        elif "WRITE-CANDIDATE" in text and "NEW-PUBLIC-FEEDBACK" not in text:
            delta = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "fixture-write",
                        "type": "function",
                        "function": {
                            "name": "write",
                            "arguments": json.dumps(
                                {"path": "solution.cpp", "content": "// FIRST-ROUND-OUTPUT"}
                            ),
                        },
                    }
                ],
            }
            stop = "tool_calls"
        else:
            delta = {"role": "assistant", "content": "Updated candidate."}
            stop = "stop"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for choices, usage in [
            ([{"index": 0, "delta": delta, "finish_reason": None}], None),
            ([{"index": 0, "delta": {}, "finish_reason": stop}], None),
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


def _exercise_rounds(server, cli, root):
    requests = server.requests
    config = root / "cfg"
    workspace = root / "task"
    new_workspace = root / "other"
    for path in (config, workspace, new_workspace):
        path.mkdir()
    (config / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "fixture": {
                        "baseUrl": f"http://127.0.0.1:{server.server_port}/v1",
                        "api": "openai-completions",
                        "apiKey": "fixture",
                        "models": [
                            {
                                "id": "fixture",
                                "input": ["text"],
                                "reasoning": False,
                                "contextWindow": 131072,
                                "maxTokens": 131072,
                            }
                        ],
                    }
                }
            }
        )
    )
    (config / "settings.json").write_text(
        json.dumps({"retry": {"enabled": False}, "compaction": {"enabled": False}})
    )
    options = dict(
        cli=cli,
        provider="fixture",
        model="fixture",
        timeout_s=30,
        env={**os.environ, "PI_CODING_AGENT_DIR": str(config)},
        isolate_discovery=True,
        tool_mode="allowlist",
        tools=["write"],
        sampling={"temperature": 1, "top_p": 0.95, "top_k": 20, "seed": 0},
        max_turns=1,
    )
    session = PiSession(continuation=True, conversation_header=True, **options)
    baseline = PiSession(conversation_header=True, **options)
    try:
        first = session.run(
            AgentTask(
                task_id="first", system="Solve one task", prompt="FIRST-ROUND-ONLY WRITE-CANDIDATE"
            ),
            workspace=workspace,
        )
        assert first.termination_reason == "truncated" and len(requests) == 1
        assert "provider_error" not in first.provider_metadata
        assert "FIRST-ROUND-OUTPUT" in (workspace / "solution.cpp").read_text()
        second = session.run(
            AgentTask(task_id="second", system="Solve one task", prompt="NEW-PUBLIC-FEEDBACK"),
            workspace=workspace,
        )
        assert second.termination_reason == "final" and len(requests) == 2
        assert second.provider_metadata["session_id"] == first.provider_metadata["session_id"]
        assert second.provider_metadata["pi_run_id"] != first.provider_metadata["pi_run_id"]
        assert second.provider_metadata["turn_budget"]["turns"] == 1
        # Both rounds of the continued conversation carry one gateway routing ID.
        assert server.conversation_ids == [first.provider_metadata["pi_run_id"]] * 2
        assert second.provider_metadata["conversation_header"] == {
            "name": "X-Conversation-ID",
            "id": first.provider_metadata["pi_run_id"],
            "requests": 1,
        }
        assert "FIRST-ROUND-ONLY" in json.dumps(requests[-1][1]["messages"])
        assert "FIRST-ROUND-OUTPUT" in json.dumps(requests[-1][1]["messages"])
        assert "NEW-PUBLIC-FEEDBACK" in json.dumps(requests[-1][1]["messages"])
        # A settled native reasoning-only length result keeps its budget outcome
        # and conversation identity; it is neither a provider error nor an answer.
        limited = session.run(
            AgentTask(task_id="limited", system="Solve one task", prompt="REASONING-LIMIT"),
            workspace=workspace,
        )
        assert limited.termination_reason == "truncated" and len(requests) == 3
        assert limited.final_text == ""
        assert limited.provider_metadata["empty_response"] is True
        assert limited.provider_metadata["session_id"] == first.provider_metadata["session_id"]
        recovered = session.run(
            AgentTask(task_id="recovered", system="Solve one task", prompt="EXPLICIT-NEXT-ROUND"),
            workspace=workspace,
        )
        assert recovered.termination_reason == "final" and len(requests) == 4
        assert recovered.provider_metadata["session_id"] == first.provider_metadata["session_id"]
        for index in range(2):
            fresh = baseline.run(
                AgentTask(
                    task_id=f"fresh-{index}", system="Solve one task", prompt=f"FRESH-ROUND-{index}"
                ),
                workspace=new_workspace,
            )
            assert fresh.provider_metadata["session_id"] != first.provider_metadata["session_id"]
            assert server.conversation_ids[-1] == fresh.provider_metadata["pi_run_id"]
        assert len(set(server.conversation_ids)) == 3
        assert "FRESH-ROUND-0" not in json.dumps(requests[-1][1]["messages"])
        assert all(path == "/v1/chat/completions" for path, _ in requests)
        assert all(body["top_k"] == 20 and body["seed"] == 0 for _, body in requests)
        unrouted = PiSession(**options).run(
            AgentTask(task_id="unrouted", system="Solve one task", prompt="UNROUTED-ROUND"),
            workspace=new_workspace,
        )
        assert server.conversation_ids[-1] is None
        assert "conversation_header" not in unrouted.provider_metadata
    finally:
        session.close()
        baseline.close()


def test_real_pi_reuses_public_round_history_and_resets_turn_limit(tmp_path: Path):
    cli = os.environ.get("ALPHAAPOLLO_TEST_PI_CLI")
    if not cli:
        pytest.skip("set ALPHAAPOLLO_TEST_PI_CLI to Pi 1.5.0; local fake provider only")
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        server.requests = []
        server.conversation_ids = []
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            _exercise_rounds(server, cli, tmp_path.resolve())
        finally:
            server.shutdown()
            thread.join()
