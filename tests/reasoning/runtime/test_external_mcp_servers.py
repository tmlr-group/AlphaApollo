from __future__ import annotations

import json
import sys

import pytest

from alphaapollo.common.execution.tools.base import PUBLIC_TOOL_IDS
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.claude_code import ClaudeCodeSession
from alphaapollo.reasoning.runtime.external.codex import CodexSession
from alphaapollo.reasoning.runtime.external.mcp_servers import (
    BRIDGE_MODULE,
    alphaapollo_bridge,
    claude_mcp_config,
    codex_config_overrides,
    normalize_mcp_servers,
)

TASK = AgentTask(task_id="t1", system="be brief", prompt="solve")


def test_bridge_declaration_runs_this_interpreter_not_whatever_is_on_path() -> None:
    spec = alphaapollo_bridge()

    assert spec["command"] == sys.executable
    assert spec["args"] == ["-m", BRIDGE_MODULE, "--tools", ",".join(PUBLIC_TOOL_IDS)]


def test_bridge_declaration_carries_the_selected_tools_and_limits() -> None:
    spec = alphaapollo_bridge(tool_ids=("read", "bash"), timeout_s=30, max_tool_calls=4)

    assert spec["args"] == [
        "-m",
        BRIDGE_MODULE,
        "--tools",
        "read,bash",
        "--timeout-s",
        "30.0",
        "--max-tool-calls",
        "4",
    ]


def test_bridge_declaration_rejects_an_empty_or_invalid_selection() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        alphaapollo_bridge(tool_ids=())
    with pytest.raises(TypeError, match="sequence"):
        alphaapollo_bridge(tool_ids="bash")
    with pytest.raises(ValueError, match="positive"):
        alphaapollo_bridge(max_tool_calls=0)


def test_stdio_and_http_declarations_are_both_accepted() -> None:
    servers = normalize_mcp_servers(
        {
            "local": {"command": "python", "args": ["-m", "server"], "env": {"KEY": "value"}},
            "remote": {"url": "https://example.invalid/mcp", "headers": {"X-Token": "t"}},
        }
    )

    assert servers == {
        "local": {"command": "python", "args": ["-m", "server"], "env": {"KEY": "value"}},
        "remote": {"url": "https://example.invalid/mcp", "headers": {"X-Token": "t"}},
    }


def test_a_declaration_naming_neither_transport_is_rejected() -> None:
    with pytest.raises(ValueError, match="command or a url"):
        normalize_mcp_servers({"broken": {}})


def test_a_declaration_naming_both_transports_is_rejected_rather_than_ranked() -> None:
    with pytest.raises(ValueError, match="not both"):
        normalize_mcp_servers({"broken": {"command": "python", "url": "https://x.invalid"}})


def test_an_unknown_key_fails_here_instead_of_inside_the_agent() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        normalize_mcp_servers({"broken": {"command": "python", "transport": "stdio"}})


def test_declaration_field_types_are_checked() -> None:
    with pytest.raises(TypeError, match="sequence of strings"):
        normalize_mcp_servers({"s": {"command": "python", "args": "-m server"}})
    with pytest.raises(TypeError, match="must be a mapping"):
        normalize_mcp_servers({"s": {"command": "python", "env": ["KEY=value"]}})
    with pytest.raises(ValueError, match="non-empty string"):
        normalize_mcp_servers({"s": {"command": "  "}})


def test_no_declaration_normalizes_to_nothing() -> None:
    assert normalize_mcp_servers(None) == {}
    assert normalize_mcp_servers({}) == {}


def test_claude_config_is_the_documented_mcp_servers_document() -> None:
    servers = normalize_mcp_servers({"local": {"command": "python", "args": ["-m", "s"]}})

    assert json.loads(claude_mcp_config(servers)) == {
        "mcpServers": {"local": {"command": "python", "args": ["-m", "s"]}}
    }


def test_codex_overrides_flatten_every_leaf_to_a_dotted_toml_value() -> None:
    servers = normalize_mcp_servers(
        {"local": {"command": "python", "args": ["-m", "s"], "env": {"KEY": "value"}}}
    )

    assert codex_config_overrides(servers) == [
        'mcp_servers.local.command="python"',
        'mcp_servers.local.args=["-m", "s"]',
        'mcp_servers.local.env.KEY="value"',
    ]


def test_claude_argv_pins_the_run_to_the_declared_servers() -> None:
    session = ClaudeCodeSession(
        safe_mode=False, mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("bash",))}
    )

    argv = session.argv(TASK)

    index = argv.index("--mcp-config")
    assert json.loads(argv[index + 1])["mcpServers"]["alphaapollo"]["command"] == sys.executable
    assert "--strict-mcp-config" in argv
    # Bridging forfeits --safe-mode, so isolation is bought back where it can be.
    assert argv[argv.index("--setting-sources") + 1] == ""


def test_claude_refuses_the_combination_that_would_drop_the_bridge() -> None:
    # --safe-mode disables MCP servers even when they are named on the command
    # line, so this pairing would have produced a paid run with no tools.
    with pytest.raises(ValueError, match="safe_mode"):
        ClaudeCodeSession(safe_mode=True, mcp_servers={"s": {"command": "python"}})


def test_claude_argv_stays_unchanged_without_a_declaration() -> None:
    argv = ClaudeCodeSession().argv(TASK)

    assert "--mcp-config" not in argv
    assert "--strict-mcp-config" not in argv
    assert "--setting-sources" not in argv
    assert "--safe-mode" in argv


def test_codex_argv_appends_bridge_overrides_after_explicit_ones() -> None:
    session = CodexSession(
        sandbox=None,
        config_overrides=("model_provider=oss",),
        mcp_servers={"alphaapollo": {"command": "python", "args": ["-m", BRIDGE_MODULE]}},
    )

    argv = session.argv()

    assert argv.count("-c") == 3
    assert argv[argv.index("model_provider=oss") + 1] == "-c"
    assert 'mcp_servers.alphaapollo.command="python"' in argv
    assert f'mcp_servers.alphaapollo.args=["-m", "{BRIDGE_MODULE}"]' in argv
    # codex exec cannot answer an approval request any other way, and the CLI
    # refuses --approve-for-me together with -s.
    assert "--approve-for-me" in argv
    assert "-s" not in argv


def test_codex_refuses_a_sandbox_choice_that_would_deny_every_bridged_call() -> None:
    with pytest.raises(ValueError, match="sandbox=None"):
        CodexSession(sandbox="read-only", mcp_servers={"s": {"command": "python"}})


def test_codex_refuses_to_drop_the_sandbox_without_a_reason_to() -> None:
    with pytest.raises(ValueError, match="only meaningful"):
        CodexSession(sandbox=None)


def test_codex_argv_stays_unchanged_without_a_declaration() -> None:
    argv = CodexSession().argv()

    assert "-c" not in argv
    assert "--approve-for-me" not in argv
    assert argv[argv.index("-s") + 1] == "read-only"


def test_a_malformed_declaration_fails_when_the_session_is_built() -> None:
    # Composition validates by constructing the session, so this is what turns a
    # typo into a ConfigError instead of a crash at the first subprocess.
    with pytest.raises(ValueError, match="unknown keys"):
        ClaudeCodeSession(safe_mode=False, mcp_servers={"s": {"cmd": "python"}})
    with pytest.raises(ValueError, match="unknown keys"):
        CodexSession(sandbox=None, mcp_servers={"s": {"cmd": "python"}})
