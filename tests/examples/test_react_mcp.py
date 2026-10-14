"""ReAct contracts plus an actual local MCP subprocess (no model/API network)."""

from __future__ import annotations

import asyncio
import io
import json
import sys
from dataclasses import replace
from datetime import timedelta

import pytest
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from alphaapollo.common.generation import GenerationResponse, ToolCall
from examples.react_mcp.run import Config, react


class Backend:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        return replace(next(self.responses), request_id=request.request_id)


class Session:
    def __init__(self):
        self.calls = []

    async def list_tools(self, cursor=None):
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name="add",
                    inputSchema={"type": "object"},
                )
            ]
        )

    async def call_tool(self, name, arguments, **kwargs):
        self.calls.append((name, arguments))
        return types.CallToolResult(content=[types.TextContent(type="text", text="4")])


def response(*calls, text=""):
    return GenerationResponse("fixture", text, tool_calls=tuple(calls))


def config(**kwargs):
    return Config(server={"command": "python"}, allowed_tools=["add"], **kwargs)


def test_real_stdio_discovery_and_react_round_trip():
    async def scenario():
        backend = Backend(
            response(ToolCall("a", "add", '{"a":2,"b":3}')),
            response(ToolCall("b", "multiply", '{"a":5,"b":9}')),
            response(text="45"),
        )
        journal = io.StringIO()
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "examples.react_mcp.server"]
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=10)) as s:
                await s.initialize()
                result = await react(
                    "(2+3)*9",
                    backend=backend,
                    session=s,
                    model="fake",
                    config=Config(
                        server={"command": "python"}, allowed_tools=["add", "multiply"], max_turns=3
                    ),
                    journal=journal,
                )
        assert result["status"] == "completed"
        assert result["tool_calls"] == 2
        observations = [
            json.loads(m["content"]) for m in backend.requests[-1].messages if m["role"] == "tool"
        ]
        assert observations[-1]["structuredContent"]["result"] == 45
        assert observations[-1]["isError"] is False
        assert backend.requests[-1].tool_choice == "none"
        records = [json.loads(line) for line in journal.getvalue().splitlines()]
        assert any(r.get("method") == "tools/list" for r in records)
        assert [r["params"]["name"] for r in records if r.get("method") == "tools/call"] == [
            "add",
            "multiply",
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "call",
    [
        ToolCall("a", "add", "{"),
        ToolCall("a", "add", "[]"),
        ToolCall("a", "ungranted", "{}"),
    ],
)
def test_invalid_call_is_mcp_error_observation(call):
    backend = Backend(response(call), response(text="Cannot complete."))
    session = Session()
    result = asyncio.run(
        react(
            "question",
            backend=backend,
            session=session,
            model="fake",
            config=config(max_turns=2),
            journal=io.StringIO(),
        )
    )
    assert not session.calls
    assert result["tool_calls"] == 1
    tool_message = next(m for m in backend.requests[-1].messages if m["role"] == "tool")
    assert json.loads(tool_message["content"])["isError"] is True


def test_batch_budget_never_executes_extra_calls():
    backend = Backend(
        response(ToolCall("a", "add", "{}"), ToolCall("b", "add", "{}")), response(text="Done")
    )
    session = Session()
    result = asyncio.run(
        react(
            "question",
            backend=backend,
            session=session,
            model="fake",
            config=config(max_tool_calls=1),
            journal=io.StringIO(),
        )
    )
    assert len(session.calls) == 1
    assert result["tool_calls"] == 1
    assert "tool_budget_exhausted" in json.dumps(backend.requests[-1].messages)


def test_missing_tool_fails_before_model_call():
    backend = Backend()
    cfg = Config(server={"command": "python"}, allowed_tools=["absent"])
    with pytest.raises(ValueError, match="absent"):
        asyncio.run(
            react(
                "question",
                backend=backend,
                session=Session(),
                model="fake",
                config=cfg,
                journal=io.StringIO(),
            )
        )
    assert not backend.requests


def test_last_turn_tools_fail_without_execution():
    backend = Backend(response(ToolCall("a", "add", "{}")), response(ToolCall("b", "add", "{}")))
    session = Session()
    result = asyncio.run(
        react(
            "question",
            backend=backend,
            session=session,
            model="fake",
            config=config(max_turns=2),
            journal=io.StringIO(),
        )
    )
    assert result["status"] == "budget_exhausted"
    assert len(session.calls) == 1


def test_server_error_fields_are_preserved_for_model():
    class FailingSession(Session):
        async def call_tool(self, name, arguments, **kwargs):
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="cannot calculate")],
                structuredContent={"reason": "invalid_number"},
                isError=True,
            )

    backend = Backend(response(ToolCall("a", "add", "{}")), response(text="Tool failed."))
    asyncio.run(
        react(
            "question",
            backend=backend,
            session=FailingSession(),
            model="fake",
            config=config(max_turns=2),
            journal=io.StringIO(),
        )
    )
    observation = next(m for m in backend.requests[-1].messages if m["role"] == "tool")
    payload = json.loads(observation["content"])
    assert payload["isError"] is True
    assert payload["structuredContent"] == {"reason": "invalid_number"}


def test_cli_saves_result_and_refuses_existing_directory(tmp_path, monkeypatch):
    from argparse import Namespace

    from examples.react_mcp import run

    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "http://unused.example/v1")
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fake")
    backend = Backend(response(ToolCall("a", "add", '{"a":2,"b":3}')), response(text="5"))
    monkeypatch.setattr(run, "OpenAICompatibleGenerationBackend", lambda **kwargs: backend)
    cfg = Config(
        server={"command": "python", "args": ["-m", "examples.react_mcp.server"]},
        allowed_tools=["add"],
        max_turns=2,
    )
    args = Namespace(question="2+3", output_dir=tmp_path / "run")
    assert asyncio.run(run.run_cli(args, cfg)) == 0
    saved = json.loads((args.output_dir / "result.json").read_text())
    assert saved["answer"] == "5"
    assert saved["tool_calls"] == 1
    with pytest.raises(FileExistsError):
        asyncio.run(run.run_cli(args, cfg))


def test_truncated_output_retries_without_executing_partial_calls():
    backend = Backend(
        replace(response(ToolCall("partial", "add", "{")), finish_reason="length"),
        response(text="FINAL ANSWER: 4"),
    )
    session = Session()
    journal = io.StringIO()
    result = asyncio.run(
        react(
            "2+2",
            backend=backend,
            session=session,
            model="fixture",
            config=config(max_tokens=2048),
            journal=journal,
        )
    )
    assert result["status"] == "completed"
    assert not session.calls
    assert backend.requests[1].sampling.max_tokens == 4096
    assert backend.requests[1].messages == backend.requests[0].messages
    assert "truncated_response" in journal.getvalue()


def test_chinese_raw_page_uses_utf8_observation_size():
    class RawSession(Session):
        async def call_tool(self, name, arguments, **kwargs):
            value = {"page_text": "文" * 8000, "extraction_status": "raw_page"}
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text=json.dumps(value, ensure_ascii=False))
                ],
                structuredContent=value,
            )

    backend = Backend(response(ToolCall("a", "add", "{}")), response(text="Done"))
    result = asyncio.run(
        react(
            "Read",
            backend=backend,
            session=RawSession(),
            model="fixture",
            config=config(),
            journal=io.StringIO(),
        )
    )
    assert result["status"] == "completed"


def test_duplicate_mcp_text_is_removed_only_from_model_context():
    class StructuredSession(Session):
        async def call_tool(self, name, arguments, **kwargs):
            value = {"result": 4}
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(value))],
                structuredContent=value,
            )

    backend = Backend(response(ToolCall("a", "add", "{}")), response(text="4"))
    journal = io.StringIO()
    asyncio.run(
        react(
            "2+2",
            backend=backend,
            session=StructuredSession(),
            model="fixture",
            config=config(),
            journal=journal,
        )
    )
    value = json.loads(
        next(m["content"] for m in backend.requests[-1].messages if m["role"] == "tool")
    )
    assert value["content"] == []
    assert value["structuredContent"] == {"result": 4}
    recorded = next(
        json.loads(line)["result"]
        for line in journal.getvalue().splitlines()
        if json.loads(line).get("event") == "observation"
    )
    assert recorded["content"]
