"""No-model vendor CLI fixture for real MCP and Circle Packing integration."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main() -> None:
    spec = {}
    args = sys.argv[1:]
    agent = "claude_code" if "--mcp-config" in args else "pi" if "--mode" in args else "codex"
    for index, arg in enumerate(args[:-1]):
        if arg != "-c":
            continue
        key, _, value = args[index + 1].partition("=")
        prefix = "mcp_servers.alphaapollo."
        if key in (prefix + "command", prefix + "args"):
            spec[key.removeprefix(prefix)] = json.loads(value)
        elif key.startswith(prefix + "env."):
            spec.setdefault("env", {})[key.removeprefix(prefix + "env.")] = json.loads(value)
    if agent == "claude_code":
        spec = json.loads(args[args.index("--mcp-config") + 1])["mcpServers"]["alphaapollo"]
        assert args[args.index("--allowedTools") + 1] == "mcp__alphaapollo__bash"
        assert args[args.index("--tools") + 1] == ""
        assert "--safe-mode" not in args
    elif agent == "pi":
        assert "--no-builtin-tools" in args and "--no-tools" not in args
    prompt = sys.stdin.read()
    counter = Path(__file__).with_suffix(".count")
    round_number = int(counter.read_text()) + 1 if counter.exists() else 1
    counter.write_text(str(round_number))
    assert round_number <= 2
    if round_number == 2:
        assert "2.25" in prompt, "authoritative first-round score must reach the second call"
    previous, radius = (0.08, 0.09) if round_number == 1 else (0.09, 0.095)
    command = f"python3 -c 'print({radius})'"
    if agent == "pi":
        helper = os.environ["ALPHAAPOLLO_TEST_PI_CLIENT"]
        completed = subprocess.run(
            [
                os.environ["ALPHAAPOLLO_TEST_NODE"],
                "--experimental-transform-types",
                helper,
                args[args.index("-e") + 1],
                command,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=45,
        )
        reply = json.loads(completed.stdout)
        catalog_record = {"tools": reply["catalog"]}
        result_record = reply["result"]
        payload = json.loads(result_record["content"][0]["text"])
    else:
        parameters = StdioServerParameters(**{**spec, "env": {**os.environ, **spec.get("env", {})}})
        async with stdio_client(parameters) as (reader, writer):
            async with ClientSession(reader, writer) as client:
                await client.initialize()
                catalog = await client.list_tools()
                assert [tool.name for tool in catalog.tools] == ["bash"]
                result = await client.call_tool("bash", {"command": command})
                assert result.isError is False
                catalog_record = catalog.model_dump(mode="json")
                result_record = result.model_dump(mode="json")
                payload = result.structuredContent
    assert payload["ok"] is True
    observed = float(payload["stdout"].strip())
    assert observed == radius
    response = (
        f"<<<<<<< SEARCH\n_RADIUS = {previous}\n=======\n_RADIUS = {observed}\n>>>>>>> REPLACE"
    )
    Path("math-tools-probe.json").write_text(
        json.dumps(
            {
                "fixture": True,
                "agent": agent,
                "model_calls": 0,
                "round": round_number,
                "catalog": catalog_record,
                "tool_result": result_record,
                "response": response,
                "prior_score_in_prompt": round_number == 2 and "2.25" in prompt,
            },
            indent=2,
        )
        + "\n"
    )
    records = [
        {"type": "thread.started", "thread_id": f"no-model-math-{round_number}"},
        {
            "type": "item.completed",
            "item": {
                "id": f"tool-{round_number}",
                "type": "mcp_tool_call",
                "server": "alphaapollo",
                "tool": "bash",
                "arguments": {"command": command},
                "result": result_record,
                "status": "completed",
            },
        },
        {"type": "item.completed", "item": {"type": "agent_message", "text": response}},
        {"type": "turn.completed", "usage": {"input_tokens": 0, "output_tokens": 0}},
    ]
    if agent == "claude_code":
        records = [
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": f"tool-{round_number}",
                            "name": "mcp__alphaapollo__bash",
                            "input": {"command": command},
                        }
                    ]
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": f"tool-{round_number}",
                            "content": result_record["content"],
                            "is_error": False,
                        }
                    ]
                },
            },
            {"type": "result", "subtype": "success", "result": response},
        ]
    elif agent == "pi":
        records = [
            {
                "type": "tool_execution_start",
                "toolCallId": f"tool-{round_number}",
                "toolName": "bash",
                "args": {"command": command},
            },
            {
                "type": "tool_execution_end",
                "toolCallId": f"tool-{round_number}",
                "toolName": "bash",
                "result": result_record,
                "isError": False,
            },
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": response},
                    ],
                },
            },
            {"type": "agent_settled"},
        ]
    for row in records:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
