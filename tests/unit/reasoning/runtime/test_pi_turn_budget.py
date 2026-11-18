"""Budget configuration and failure isolation at the native Pi boundary."""

import json

import pytest

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents.pi import MAX_TURNS_ENV, PiSession
from alphaapollo.reasoning.agents.external.cli import CliRun


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, "20", 2**53])
def test_invalid_turn_budget(value):
    with pytest.raises(ValueError, match="max_turns"):
        PiSession(max_turns=value)


@pytest.mark.parametrize(
    "budget", [None, {}, {"max_turns": 3, "completed_turns": 2, "exhausted": True}]
)
def test_budget_acknowledgement_is_required(tmp_path, budget):
    stderr = "" if budget is None else "ALPHAAPOLLO_PI_TURN_BUDGET:" + json.dumps(budget)

    def runner(argv, **kwargs):
        assert kwargs["env"][MAX_TURNS_ENV] == "2"
        assert "-e" in argv
        return CliRun("", stderr, 0, timed_out=False)

    with pytest.raises(RuntimeError, match="(acknowledge|acknowledgement)"):
        PiSession(max_turns=2, runner=runner).run(
            AgentTask(task_id="x", system="", prompt="test"), workspace=tmp_path
        )


def test_inherited_budget_cannot_change_default(tmp_path):
    def runner(argv, **kwargs):
        assert MAX_TURNS_ENV not in kwargs["env"]
        return CliRun("", "", 0, timed_out=False)

    PiSession(env={MAX_TURNS_ENV: "20"}, runner=runner).run(
        AgentTask(task_id="x", system="", prompt="test"), workspace=tmp_path
    )


def test_real_pi_cli_stops_before_third_generation(tmp_path):
    """Actual installed Pi loop, scripted HTTP generations, no external service."""
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    cli = os.environ.get("ALPHAAPOLLO_TEST_PI_CLI")
    if not cli:
        pytest.skip("set ALPHAAPOLLO_TEST_PI_CLI for the real native loop")
    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            delta = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"call-{len(calls)}",
                        "type": "function",
                        "function": {"name": "bash", "arguments": '{"command":"true"}'},
                    }
                ],
            }
            for choices, usage in [
                ([{"index": 0, "delta": delta, "finish_reason": None}], None),
                ([{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], None),
                ([], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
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
    agent_dir = tmp_path / "pi-home"
    agent_dir.mkdir()
    (agent_dir / "models.json").write_text(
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
                                "maxTokens": 1024,
                                "samplingParams": {"top_k": 20, "reasoning_effort": "medium"},
                            }
                        ],
                    }
                }
            }
        )
    )
    (agent_dir / "settings.json").write_text(json.dumps({"retry": {"enabled": False}}))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = PiSession(
        cli=cli,
        provider="fixture",
        model="fixture",
        max_turns=2,
        sampling={
            "temperature": 1,
            "top_p": 0.95,
            "seed": 0,
        },
        isolate_discovery=True,
        timeout_s=30,
        env={**os.environ, "PI_CODING_AGENT_DIR": str(agent_dir), "PI_OFFLINE": "1"},
    )
    try:
        result = session.run(
            AgentTask(task_id="limit", system="Use bash.", prompt="Continue."), workspace=workspace
        )
    finally:
        session.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert len(calls) == 2
    for request in calls:
        assert {
            key: request[key]
            for key in ("temperature", "top_p", "top_k", "seed", "reasoning_effort")
        } == {
            "temperature": 1,
            "top_p": 0.95,
            "top_k": 20,
            "seed": 0,
            "reasoning_effort": "medium",
        }
    assert result.termination_reason == "truncated"
    assert result.provider_metadata["turn_budget"] == {
        "max_turns": 2,
        "completed_turns": 2,
        "exhausted": True,
    }
