"""Constructed model/network fixtures for the standalone example, no API calls."""

from __future__ import annotations

import base64
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphaapollo.reasoning.agents.model import (
    GenerationResponse,
    OpenAICompatibleGenerationBackend,
    ToolCall,
)
from alphaapollo.tool_execution.tools.base import ToolResponse
from alphaapollo.tool_execution.tools.web import WebToolExecutor
from examples.basic.deep_search.run_search import run_search


class ScriptedBackend:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return replace(response, request_id=request.request_id)


class RecordingExecutor:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def execute(self, request, context):
        self.calls.append(request)
        assert context.timeout_s == 30
        return ToolResponse(
            request.call_id,
            request.tool_id,
            stdout=json.dumps(
                {
                    "text": "synthetic evidence",
                    "url": "https://example.org",
                    "evidence_artifact_id": "fixture-artifact",
                }
            ),
            exit_code=1 if self.fail else 0,
        )


def tools(*calls):
    return GenerationResponse("fixture", "", tool_calls=tuple(calls))


SEARCH = ToolCall("s1", "web_search", '{"query":"synthetic question"}')
FETCH = ToolCall("f1", "web_fetch", '{"url":"https://example.org"}')
ANSWER = GenerationResponse("fixture", "Synthetic answer: https://example.org [fixture-artifact]")


def test_search_fetch_answer_and_full_observation(tmp_path):
    backend = ScriptedBackend(tools(SEARCH), tools(FETCH), ANSWER)
    executor = RecordingExecutor()
    result = run_search(
        "Question",
        backend=backend,
        executor=executor,
        model="fake",
        output_dir=tmp_path / "run",
        max_turns=3,
    )
    assert result["status"] == "completed"
    assert result["tool_calls"] == 2
    assert backend.requests[-1].tool_choice == "none"
    messages = backend.requests[-1].messages
    assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["s1", "f1"]
    assert "fixture-artifact" in json.dumps(messages)
    assert json.loads((tmp_path / "run/result.json").read_text()) == result
    assert len((tmp_path / "run/events.jsonl").read_text().splitlines()) >= 6


def test_batch_over_budget_is_answered_without_extra_execution(tmp_path):
    extra = ToolCall("s2", "web_search", '{"query":"more"}')
    backend = ScriptedBackend(tools(SEARCH, FETCH, extra), ANSWER)
    executor = RecordingExecutor()
    result = run_search(
        "Question",
        backend=backend,
        executor=executor,
        model="fake",
        output_dir=tmp_path / "run",
        max_tool_calls=2,
    )
    assert result["status"] == "completed"
    assert len(executor.calls) == 2
    assert "tool_budget_exhausted" in json.dumps(backend.requests[-1].messages)


@pytest.mark.parametrize(
    "response",
    [
        tools(ToolCall("bad", "web_search", "{")),
        tools(ToolCall("bad", "bash", '{"command":"echo bad"}')),
    ],
)
def test_invalid_calls_never_execute(tmp_path, response):
    backend = ScriptedBackend(response, ANSWER)
    executor = RecordingExecutor()
    result = run_search(
        "Question",
        backend=backend,
        executor=executor,
        model="fake",
        output_dir=tmp_path / "run",
        max_turns=2,
    )
    assert not executor.calls
    assert result["status"] == "insufficient_evidence"


def test_network_failures_are_not_success(tmp_path):
    result = run_search(
        "Question",
        backend=ScriptedBackend(tools(SEARCH, FETCH), ANSWER),
        executor=RecordingExecutor(fail=True),
        model="fake",
        output_dir=tmp_path / "run",
        max_turns=2,
    )
    assert result["status"] == "insufficient_evidence"


def test_model_error_persists_failure_without_exception_secrets(tmp_path):
    result = run_search(
        "Question",
        backend=ScriptedBackend(RuntimeError("secret-key")),
        executor=RecordingExecutor(),
        model="fake",
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "error"
    assert result["error_type"] == "RuntimeError"
    assert "secret-key" not in (tmp_path / "run/result.json").read_text()


def test_no_overwrite(tmp_path):
    target = tmp_path / "run"
    target.mkdir()
    (target / "result.json").write_text("previous")
    with pytest.raises(FileExistsError):
        run_search(
            "Question",
            backend=ScriptedBackend(),
            executor=RecordingExecutor(),
            model="fake",
            output_dir=target,
        )
    assert (target / "result.json").read_text() == "previous"


def test_truncated_model_output_is_incomplete(tmp_path):
    result = run_search(
        "Question",
        backend=ScriptedBackend(replace(ANSWER, finish_reason="length")),
        executor=RecordingExecutor(),
        model="fake",
        output_dir=tmp_path / "run",
    )
    assert result["status"] == "model_output_incomplete"


def test_last_turn_tool_calls_do_not_execute(tmp_path):
    executor = RecordingExecutor()
    result = run_search(
        "Question",
        backend=ScriptedBackend(tools(SEARCH), tools(FETCH)),
        executor=executor,
        model="fake",
        output_dir=tmp_path / "run",
        max_turns=2,
    )
    assert result["status"] == "budget_exhausted"
    assert len(executor.calls) == 1


def test_limits_validate_before_creating_output(tmp_path):
    with pytest.raises(ValueError):
        run_search(
            "Question",
            backend=ScriptedBackend(),
            executor=RecordingExecutor(),
            model="fake",
            output_dir=tmp_path / "run",
            max_turns=0,
        )
    assert not (tmp_path / "run").exists()


def test_real_backend_executor_composition_with_stubbed_transports(tmp_path, monkeypatch):
    responses = iter([tools(SEARCH), tools(FETCH), ANSWER])

    def create(**kwargs):
        response = next(responses)
        calls = [
            SimpleNamespace(id=c.id, function=SimpleNamespace(name=c.name, arguments=c.arguments))
            for c in response.tool_calls
        ]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=response.content, tool_calls=calls),
                    finish_reason="tool_calls" if calls else "stop",
                )
            ]
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    backend = OpenAICompatibleGenerationBackend(
        base_url="https://model.example/v1",
        client_factory=lambda **kwargs: client,
    )
    executor = WebToolExecutor(
        artifact_dir=tmp_path / "evidence", provider="serper", api_key="synthetic-key"
    )

    def fetch(wire, timeout):
        if "serper" in wire["url"]:
            body = json.dumps(
                {
                    "organic": [
                        {
                            "title": "Synthetic page",
                            "link": "https://example.org",
                            "snippet": "Synthetic evidence",
                        }
                    ]
                }
            ).encode()
            content_type = "application/json"
        else:
            body = ("<html><body>" + "Long evidence " * 1000 + "</body></html>").encode()
            content_type = "text/html"
        return {
            "body_base64": base64.b64encode(body).decode(),
            "url": wire["url"],
            "content_type": content_type,
        }

    monkeypatch.setattr(executor, "_request", fetch)
    try:
        result = run_search(
            "Question",
            backend=backend,
            executor=executor,
            model="fake",
            output_dir=tmp_path / "run",
            max_turns=3,
        )
    finally:
        executor.close()
    assert result["status"] == "completed"
    events = (tmp_path / "run/events.jsonl").read_text()
    assert "evidence_artifact_id" in events
    assert "Long evidence " * 400 in events
    assert "synthetic-key" not in events
    assert any(p.is_file() for p in (tmp_path / "evidence").rglob("*"))
