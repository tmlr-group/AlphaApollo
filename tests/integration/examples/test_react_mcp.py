"""ReAct contracts plus an actual local MCP subprocess (no model/API network)."""

from __future__ import annotations

import asyncio
import io
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from alphaapollo.reasoning.agents.model import GenerationResponse, ToolCall
from examples.basic.react_mcp.run import Config, react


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
            command=sys.executable, args=["-m", "examples.basic.react_mcp.server"]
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


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
@pytest.mark.parametrize("shape", ['{"value":%s}', '{"nested":[{"value":%s}]}'])
def test_nonfinite_arguments_are_rejected_before_mcp_dispatch(number, shape):
    backend = Backend(
        response(
            ToolCall("bad", "add", shape % number),
            ToolCall("after-budget", "add", '{"a":2,"b":3}'),
        ),
        response(text="Cannot complete."),
    )
    session = Session()
    journal = io.StringIO()
    result = asyncio.run(
        react(
            "question",
            backend=backend,
            session=session,
            model="fake",
            config=config(max_turns=2, max_tool_calls=1),
            journal=journal,
        )
    )
    assert not session.calls
    assert result["tool_calls"] == 1
    observations = [
        json.loads(message["content"])
        for message in backend.requests[-1].messages
        if message["role"] == "tool"
    ]
    assert all(observation["isError"] for observation in observations)
    assert observations[0]["content"][0]["text"] == "invalid_arguments_json"
    assert observations[1]["content"][0]["text"] == "tool_budget_exhausted"
    assert not any(
        json.loads(line).get("method") == "tools/call" for line in journal.getvalue().splitlines()
    )


def test_real_stdio_preserves_finite_and_null_arguments_without_coercing_nonfinite(tmp_path):
    calls = tmp_path / "calls.jsonl"
    script = """
import json, sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP
server = FastMCP("argument-fixture")
@server.tool()
def echo(value: float | None) -> str:
    with Path(sys.argv[1]).open("a") as stream:
        stream.write(json.dumps(value) + "\\n")
    return repr(value)
server.run(transport="stdio")
"""

    async def scenario():
        backend = Backend(
            response(ToolCall("bad", "echo", '{"value":NaN}')),
            response(
                ToolCall("finite", "echo", '{"value":1.25}'),
                ToolCall("null", "echo", '{"value":null}'),
            ),
            response(text="Done."),
        )
        parameters = StdioServerParameters(command=sys.executable, args=["-c", script, str(calls)])
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(
                read, write, read_timeout_seconds=timedelta(seconds=10)
            ) as session:
                await session.initialize()
                result = await react(
                    "Echo the values",
                    backend=backend,
                    session=session,
                    model="fake",
                    config=Config(
                        server={"command": "python"},
                        allowed_tools=["echo"],
                        max_turns=3,
                        max_tool_calls=3,
                    ),
                    journal=io.StringIO(),
                )
        assert result["status"] == "completed"
        assert result["tool_calls"] == 3
        assert [json.loads(line) for line in calls.read_text().splitlines()] == [1.25, None]
        observations = [
            json.loads(message["content"])
            for message in backend.requests[-1].messages
            if message["role"] == "tool"
        ]
        assert [observation["isError"] for observation in observations] == [True, False, False]
        assert observations[1]["structuredContent"]["result"] == "1.25"
        assert observations[2]["structuredContent"]["result"] == "None"

    asyncio.run(scenario())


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

    from examples.basic.react_mcp import run

    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "http://unused.example/v1")
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fake")
    backend = Backend(response(ToolCall("a", "add", '{"a":2,"b":3}')), response(text="5"))
    monkeypatch.setattr(run, "OpenAICompatibleGenerationBackend", lambda **kwargs: backend)
    cfg = Config(
        server={"command": "python", "args": ["-m", "examples.basic.react_mcp.server"]},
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


def test_large_duplicate_content_is_deduplicated_before_budget_check():
    value = {"results": [{"snippet": "文" * 1000} for _ in range(15)]}

    class LargeSession(Session):
        async def call_tool(self, name, arguments, **kwargs):
            return types.CallToolResult(
                content=[
                    types.TextContent(type="text", text=json.dumps(value, ensure_ascii=False))
                ],
                structuredContent=value,
            )

    backend = Backend(response(ToolCall("a", "add", "{}")), response(text="Done"))
    journal = io.StringIO()
    result = asyncio.run(
        react(
            "Read",
            backend=backend,
            session=LargeSession(),
            model="fixture",
            config=config(),
            journal=journal,
        )
    )
    assert result["status"] == "completed"
    observation = json.loads(
        next(
            message["content"]
            for message in backend.requests[-1].messages
            if message["role"] == "tool"
        )
    )
    assert observation["structuredContent"] == value
    assert observation["content"] == []
    retained = next(
        json.loads(line)["result"]
        for line in journal.getvalue().splitlines()
        if json.loads(line).get("event") == "observation"
    )
    assert len(json.dumps(retained, ensure_ascii=False).encode()) <= 64 * 1024


def test_oversized_observation_is_recoverable_and_journal_stays_bounded():
    class LargeSession(Session):
        async def call_tool(self, name, arguments, **kwargs):
            self.calls.append((name, arguments))
            text = "文" * 1000 if len(self.calls) == 1 else "4"
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    backend = Backend(
        response(ToolCall("a", "add", "{}")),
        response(ToolCall("b", "add", "{}")),
        response(text="Done"),
    )
    journal = io.StringIO()
    result = asyncio.run(
        react(
            "Read",
            backend=backend,
            session=LargeSession(),
            model="fixture",
            config=config(max_turns=3, max_observation_bytes=512),
            journal=journal,
        )
    )
    assert result["status"] == "completed"
    assert result["tool_calls"] == 2
    observations = [
        json.loads(message["content"])
        for message in backend.requests[-1].messages
        if message["role"] == "tool"
    ]
    assert observations[0]["isError"] is True
    assert "tool_observation_too_large" in observations[0]["content"][0]["text"]
    assert observations[1]["content"][0]["text"] == "4"
    retained = [
        json.loads(line)["result"]
        for line in journal.getvalue().splitlines()
        if json.loads(line).get("event") == "observation"
    ]
    assert all(len(json.dumps(value, ensure_ascii=False).encode()) <= 512 for value in retained)


@pytest.mark.parametrize("limit", [True, 0, 255, 1.5])
def test_observation_budget_is_validated(limit):
    with pytest.raises(ValueError):
        config(max_observation_bytes=limit)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
def test_supervisor_refuses_a_lost_owner_before_starting_the_server(tmp_path):
    from examples.basic.react_mcp import run

    marker = tmp_path / "should-not-start"
    process = subprocess.run(
        [
            sys.executable,
            str(Path(run.__file__).with_name("_server_process.py")),
            "0",  # No userspace process can have PID 0 as its parent.
            sys.executable,
            "-c",
            "from pathlib import Path; import sys; Path(sys.argv[1]).touch()",
            str(marker),
        ],
        start_new_session=True,
        check=False,
        timeout=5,
    )
    assert process.returncode == 0
    assert not marker.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group ownership")
def test_cli_cleanup_stops_workers_after_a_normal_final_answer(tmp_path, monkeypatch):
    from argparse import Namespace

    from examples.basic.react_mcp import run

    marker = tmp_path / "processes.json"
    server_script = tmp_path / "server.py"
    server_script.write_text(
        "import json, os, subprocess, sys\n"
        "from pathlib import Path\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "server = FastMCP('cleanup-fixture')\n"
        "@server.tool()\n"
        "def start() -> int:\n"
        "    worker = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "    Path(sys.argv[1]).write_text(json.dumps({'worker': worker.pid, "
        "'group': os.getpgrp()}))\n"
        "    return 4\n"
        "server.run(transport='stdio')\n"
    )
    backend = Backend(response(ToolCall("a", "start", "{}")), response(text="4"))
    monkeypatch.setattr(run, "OpenAICompatibleGenerationBackend", lambda **kwargs: backend)
    monkeypatch.setenv("ALPHAAPOLLO_BASE_URL", "http://unused.example/v1")
    monkeypatch.setenv("ALPHAAPOLLO_MODEL", "fixture")
    cfg = Config(
        server={"command": sys.executable, "args": [str(server_script), str(marker)]},
        allowed_tools=["start"],
        max_turns=2,
    )
    try:
        assert (
            asyncio.run(run.run_cli(Namespace(question="Start", output_dir=tmp_path / "run"), cfg))
            == 0
        )
        process = json.loads(marker.read_text())
        deadline = time.monotonic() + 5
        while True:
            state = subprocess.run(
                ["ps", "-p", str(process["worker"]), "-o", "stat="],
                check=False,
                capture_output=True,
                text=True,
            ).stdout.strip()
            if not state or state.startswith("Z"):
                break
            assert time.monotonic() < deadline, "MCP worker survived normal CLI cleanup"
            time.sleep(0.05)
    finally:
        if marker.exists():
            group = json.loads(marker.read_text())["group"]
            assert group != os.getpgrp()
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
