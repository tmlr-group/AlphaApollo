# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Google Antigravity CLI (``agy``) as an external agent session.

The CLI runs headless with one ``--input-format stream-json`` user message on
stdin and ``--output-format stream-json`` on stdout. The run is confined in
three independent ways, because agy's own tools (file reads and writes, a
terminal, web access, subagents) must never reach the host:

1. **Custom agent.** Each run writes ``.agents/agents/<name>.md`` into its
   workspace with ``tools: ["view_file"]`` and the MCP servers under
   ``mcpServers``. No other built-in tool is exposed to the model; MCP tools
   marked ``eager`` reach it as ``mcp_<server>_<tool>``. MCP tool names cannot
   go in ``tools`` (agy 1.5.14 rejects them as unknown components).

   agy 1.5.14 attaches only very small MCP images (about 10 KB) to the model; a
   larger one is saved under ``~/.gemini/antigravity-cli/brain/<conversation>/``
   and the model sees only a file reference. The agent therefore keeps
   ``view_file``, restricted by the hook to those saved images, and its prompt
   says so. These reads are not Environment steps: they are left out of the
   reported tool calls and counted in ``media_reads``.
2. **Policy.** ``--settings`` denies ``write_file``, ``command``, ``read_url`` and
   ``execute_url``, allows the declared MCP servers and allows reads only under
   agy's conversation directory; a ``PreToolUse`` hook (``agy_hook.py``) denies
   every tool that is not a granted MCP tool, except reading an image agy saved
   for this conversation, and logs each decision. ``useG1Credits`` is forced off
   so a run never spends purchased AI credits.
3. **Filesystem sandbox.** agy runs under ``bwrap`` and sees only system
   directories, its own state directory, its binary, the Python paths the MCP
   bridge needs (read-only) and the run workspace. Optionally ``systemd-run``
   caps its memory.

agy 1.5.14 reads MCP servers only from ``~/.gemini/config/mcp_config.json``;
the sandbox mounts a per-run copy over that path, so the operator's file is
never modified. The stream input accepts text blocks only, so an Environment's
initial images are replaced by an explicit note to call the observation tool,
and the count is recorded.

Verified with agy 1.5.14 on Linux (see ``docs/guides/reasoning/external-agy.md``).
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from alphacore.execution.tools.mcp_content import mcp_content_blocks
from alphacore.generation.base import ToolCall

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.bridge.mcp_config import normalize_mcp_servers
from alphaapollo.reasoning.agents.external.cli import CliSettings, finalize_outcome, run_cli
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
    encode_arguments,
)

__all__ = ["AgySession", "parse_stream_json"]

_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_NAME = re.compile(r"[A-Za-z0-9_-]+\Z")
_MEMORY = re.compile(r"[1-9][0-9]*[KMGT]?\Z")
_HOOK = Path(__file__).with_name("agy_hook.py")
_PRIVATE_DIR = ".alphaapollo-agy"
_DENIED_ACTIONS = ("write_file(*)", "command(*)", "read_url(*)", "execute_url(*)")
#: agy's only built-in tool in a run: the hook limits it to images agy saved.
_MEDIA_TOOLS = ("view_file",)
_MEDIA_STEP_NAMES = frozenset({"view_file", "read_file"})
_MEDIA_NOTE = (
    "Camera images returned by the tools may be saved to files instead of being shown "
    "inline. When a tool result names such a file, open it with view_file to see the image."
)
#: Environment variables passed into the sandbox when the operator has them set.
#: The ``SSH_*`` values select agy's file-based credential store on remote hosts.
_PASSED_ENV = ("LANG", "LC_ALL", "USER", "LOGNAME", "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")
_PROXY_ENV = ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy")
_INITIAL_IMAGE_NOTE = (
    "[The initial observation included {count} image(s) that cannot be attached in this "
    "session. Call the observation tool to see the current camera images.]"
)


class AgySession:
    """One sandboxed ``agy`` stream-json run per task.

    ``runner`` is injectable so tests never start the real CLI or spend quota.
    """

    CONFIG_DEFAULTS = {"timeout_s": 3600, "mcp_timeout_s": 600, "agent_name": "alphaapollo"}

    def __init__(
        self,
        *,
        cli: str = "agy",
        model: str | None = None,
        effort: str | None = None,
        timeout_s: float = CONFIG_DEFAULTS["timeout_s"],
        mcp_servers: Mapping[str, Any] | None = None,
        mcp_tools: Mapping[str, Sequence[str]] | None = None,
        mcp_timeout_s: int = CONFIG_DEFAULTS["mcp_timeout_s"],
        agent_name: str = CONFIG_DEFAULTS["agent_name"],
        state_dir: str | None = None,
        proxy: str | None = None,
        memory_max: str | None = None,
        sandbox_read_only: Sequence[str] = (),
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("model must be a non-empty string when provided")
        if effort is not None and effort not in _EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {_EFFORT_LEVELS} when provided")
        if not isinstance(agent_name, str) or _NAME.fullmatch(agent_name) is None:
            raise ValueError("agent_name must be a literal name")
        if (
            isinstance(mcp_timeout_s, bool)
            or not isinstance(mcp_timeout_s, int)
            or mcp_timeout_s < 1
        ):
            raise ValueError("mcp_timeout_s must be a positive integer")
        if memory_max is not None and (
            not isinstance(memory_max, str) or _MEMORY.fullmatch(memory_max) is None
        ):
            raise ValueError("memory_max must look like '3G' when provided")
        if proxy is not None and (not isinstance(proxy, str) or "://" not in proxy):
            raise ValueError("proxy must be a URL such as http://127.0.0.1:17911")
        if isinstance(sandbox_read_only, (str, bytes)) or not isinstance(
            sandbox_read_only, Sequence
        ):
            raise TypeError("sandbox_read_only must be a sequence of absolute paths")
        for path in sandbox_read_only:
            if not isinstance(path, str) or not os.path.isabs(path):
                raise ValueError("sandbox_read_only entries must be absolute paths")
        self._settings = CliSettings(
            cli=cli, timeout_s=timeout_s, env=env, extra_args=extra_args, runner=runner
        )
        self._model = model
        self._effort = effort
        self._agent_name = agent_name
        self._mcp_servers = normalize_mcp_servers(mcp_servers)
        if not self._mcp_servers:
            raise ValueError("agy needs at least one MCP server: it runs with no built-in tools")
        for name in self._mcp_servers:
            if _NAME.fullmatch(name) is None:
                raise ValueError(f"MCP server name {name!r} must be a literal name")
            if "command" not in self._mcp_servers[name]:
                raise ValueError("agy sessions support stdio MCP servers only")
        self._mcp_tools = _resolve_tools(self._mcp_servers, mcp_tools)
        self._mcp_timeout_s = mcp_timeout_s
        self._state_dir = Path(state_dir or Path.home() / ".gemini").expanduser()
        self._proxy = proxy
        self._memory_max = memory_max
        self._read_only = tuple(sandbox_read_only)
        self._closed = False
        self._initial_images_omitted = 0

    # -- command line -------------------------------------------------------
    def allowed_tool_names(self) -> tuple[str, ...]:
        """The exact model tool names this run may call."""

        return tuple(self.canonical_tool_names())

    def canonical_tool_names(self) -> dict[str, str]:
        """Map agy's ``mcp_<server>_<tool>`` names to ``mcp__<server>__<tool>``.

        agy joins with single underscores, which cannot be split back when a tool
        id itself contains one, so the Runtime gets the unambiguous form.
        """

        return {
            f"mcp_{server}_{tool}": f"mcp__{server}__{tool}"
            for server, tools in self._mcp_tools.items()
            for tool in tools
        }

    def argv(self, task: AgentTask, workspace: Path) -> list[str]:
        """Build the full command line, exposed so tests can assert the isolation."""

        workspace = Path(os.path.abspath(workspace))
        private = workspace / _PRIVATE_DIR
        agy = [
            self._resolved_cli(),
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--agent",
            self._agent_name,
            "--settings",
            str(private / "settings.json"),
            "--disable-slash-commands",
        ]
        if self._model is not None:
            agy.extend(("--model", self._model))
        if self._effort is not None:
            agy.extend(("--effort", self._effort))
        agy.extend(self._settings.extra_args)
        prefix: list[str] = []
        if self._memory_max is not None:
            prefix = [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "-p",
                f"MemoryMax={self._memory_max}",
                "-p",
                "MemorySwapMax=0",
                "--",
            ]
        return [*prefix, *self._sandbox(workspace), *agy]

    def _resolved_cli(self) -> str:
        cli = self._settings.cli
        if os.sep in cli:
            return str(Path(cli).expanduser().resolve())
        from shutil import which

        found = which(cli)
        if found is None:
            raise FileNotFoundError(f"agy CLI {cli!r} is not on PATH")
        return str(Path(found).resolve())

    def _sandbox(self, workspace: Path) -> list[str]:
        home = str(Path.home())
        state = str(self._state_dir)
        argv = [
            "bwrap",
            "--die-with-parent",
            "--new-session",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--unshare-cgroup-try",
            "--ro-bind",
            "/usr",
            "/usr",
        ]
        for name in ("bin", "lib", "lib64", "sbin"):
            path = Path("/") / name
            if path.is_symlink():
                argv.extend(("--symlink", os.readlink(path), str(path)))
            elif path.exists():
                argv.extend(("--ro-bind", str(path), str(path)))
        argv.extend(("--ro-bind", "/etc", "/etc"))
        resolv = Path("/etc/resolv.conf")
        if resolv.is_symlink():
            target = resolv.resolve()
            if not str(target).startswith("/etc/") and target.parent.exists():
                argv.extend(("--ro-bind", str(target.parent), str(target.parent)))
        argv.extend(("--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", home))
        for path in self._read_only_paths():
            argv.extend(("--ro-bind", path, path))
        argv.extend(("--bind", str(workspace), str(workspace)))
        argv.extend(("--bind", state, state))
        argv.extend(
            (
                "--ro-bind",
                str(workspace / _PRIVATE_DIR / "mcp_config.json"),
                str(Path(state) / "config" / "mcp_config.json"),
            )
        )
        cli = self._resolved_cli()
        argv.extend(("--ro-bind", cli, cli))
        argv.extend(("--clearenv", "--setenv", "HOME", home, "--setenv", "PATH", "/usr/bin:/bin"))
        for name in _PASSED_ENV:
            value = os.environ.get(name)
            if value:
                argv.extend(("--setenv", name, value))
        if self._proxy is not None:
            for name in _PROXY_ENV:
                argv.extend(("--setenv", name, self._proxy))
            argv.extend(("--setenv", "NO_PROXY", "127.0.0.1,localhost"))
        argv.extend(("--chdir", str(workspace)))
        return argv

    def _read_only_paths(self) -> tuple[str, ...]:
        """Interpreter and import paths the stdio MCP servers and the hook need."""

        home = os.path.realpath(str(Path.home()))
        state = os.path.realpath(str(self._state_dir))
        raw_candidates = [sys.prefix, sys.base_prefix, str(Path(sys.executable).parent)]
        raw_candidates.extend(entry for entry in sys.path if entry)
        raw_candidates.append(str(_HOOK.parent))
        for server in self._mcp_servers.values():
            pythonpath = (server.get("env") or {}).get("PYTHONPATH", "")
            raw_candidates.extend(entry for entry in pythonpath.split(os.pathsep) if entry)
        raw_candidates.extend(self._read_only)
        candidates: list[str] = []
        for candidate in raw_candidates:
            resolved = os.path.realpath(candidate)
            if not os.path.exists(resolved) or _is_excluded_ro_path(
                resolved, home=home, state=state
            ):
                continue
            candidates.append(resolved)
        # Import directories often hold symlinks to packages kept elsewhere (a
        # site directory linking to source checkouts); mount their targets too.
        for candidate in list(candidates):
            if os.path.isdir(candidate):
                try:
                    entries = list(os.scandir(candidate))
                except OSError:
                    continue
                candidates.extend(entry.path for entry in entries if entry.is_symlink())
        selected: list[str] = []
        for candidate in candidates:
            path = os.path.realpath(candidate)
            if not os.path.exists(path) or _is_excluded_ro_path(path, home=home, state=state):
                continue
            if any(path == kept or path.startswith(kept + os.sep) for kept in selected):
                continue
            selected = [kept for kept in selected if not kept.startswith(path + os.sep)]
            selected.append(path)
        return tuple(selected)

    # -- per-run files -------------------------------------------------------
    def _write_run_files(self, task: AgentTask, workspace: Path) -> Path:
        private = workspace / _PRIVATE_DIR
        private.mkdir(mode=0o700, exist_ok=True)
        agents = workspace / ".agents" / "agents"
        agents.mkdir(parents=True, exist_ok=True)
        servers = [
            self._server_entry(name, spec, workspace) for name, spec in self._mcp_servers.items()
        ]
        front = {
            "name": self._agent_name,
            "description": "AlphaApollo episode agent. It may use only the episode's MCP tools.",
            "tools": list(_MEDIA_TOOLS),
            "mainAgent": True,
            "subagent": False,
            "commandExecutionPolicy": "off",
            "mcpServers": servers,
        }
        body = (task.system or "Use only the tools you are given.") + "\n\n" + _MEDIA_NOTE
        # JSON is valid YAML, so the front matter needs no YAML writer.
        (agents / f"{self._agent_name}.md").write_text(
            "---\n"
            + "\n".join(f"{key}: {json.dumps(value)}" for key, value in front.items())
            + "\n---\n\n"
            + body
            + "\n",
            encoding="utf-8",
        )
        mcp_config = {"mcpServers": {entry["name"]: _without_name(entry) for entry in servers}}
        _write_json(private / "mcp_config.json", mcp_config)
        _write_json(
            private / "policy.json",
            {
                "allowed": list(self.allowed_tool_names()),
                "servers": list(self._mcp_servers),
                "media_root": str(self._media_root()),
            },
        )
        hook_log = private / "hook-decisions.jsonl"
        hook_log.touch()
        hook = [sys.executable, "-I", str(_HOOK), str(private / "policy.json"), str(hook_log)]
        _write_json(
            workspace / ".agents" / "hooks.json",
            {
                "alphaapollo-tools-only": {
                    "PreToolUse": [
                        {
                            "matcher": "*",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": " ".join(_shell_quote(part) for part in hook),
                                    "timeout": 10,
                                }
                            ],
                        }
                    ]
                }
            },
        )
        _write_json(
            private / "settings.json",
            {
                "permissions": {
                    "allow": [
                        *(f"mcp({server}/*)" for server in self._mcp_servers),
                        f"read_file({self._media_root()})",
                    ],
                    "deny": list(_DENIED_ACTIONS),
                },
                "trustedWorkspaces": [str(workspace)],
                "useG1Credits": False,
                "allowNonWorkspaceAccess": False,
                "agentMode": "",
                "toolPermission": "request-review",
            },
        )
        return hook_log

    def _media_root(self) -> Path:
        return self._state_dir / "antigravity-cli" / "brain"

    def _server_entry(self, name: str, spec: Mapping[str, Any], workspace: Path) -> dict[str, Any]:
        tools = list(self._mcp_tools[name])
        # The bridge finds its Environment endpoint relative to its working directory.
        entry: dict[str, Any] = {"name": name, "command": spec["command"], "cwd": str(workspace)}
        if spec.get("args"):
            entry["args"] = list(spec["args"])
        if spec.get("env"):
            entry["env"] = dict(spec["env"])
        entry.update(
            enabledTools=tools,
            tools={tool: {"eager": True} for tool in tools},
            timeoutSeconds=self._mcp_timeout_s,
        )
        return entry

    # -- session protocol ------------------------------------------------------
    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("AgySession is closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        workspace = Path(os.path.abspath(workspace))
        omitted = self._initial_images_omitted
        self._initial_images_omitted = 0
        hook_log = self._write_run_files(task, workspace)
        message = {"event": "user", "message": {"content": task.prompt}}
        run = run_cli(
            self.argv(task, workspace),
            prompt=json.dumps(message) + "\n",
            workspace=workspace,
            settings=self._settings,
            cancel=cancel,
        )
        outcome = parse_stream_json(run.stdout, tool_names=self.canonical_tool_names())
        extra: dict[str, Any] = {"hook_decisions": _hook_summary(hook_log)}
        if omitted:
            extra["initial_images_omitted"] = omitted
        return finalize_outcome(outcome, run, timeout_s=self._settings.timeout_s, extra=extra)

    def prepare_initial_observation(self, observation: Any, *, prompt: str, workspace: Path) -> str:
        """Return the observation text; images are replaced by an explicit note."""

        if self._closed:
            raise RuntimeError("AgySession is closed")
        text: list[str] = []
        images = 0
        for block in mcp_content_blocks(observation):
            if block["type"] == "text":
                text.append(block["text"])
            else:
                images += 1
        if images:
            text.append(_INITIAL_IMAGE_NOTE.format(count=images))
        self._initial_images_omitted = images
        return "\n".join(text) or prompt

    def close(self) -> None:
        self._closed = True


def _resolve_tools(
    servers: Mapping[str, Mapping[str, Any]],
    declared: Mapping[str, Sequence[str]] | None,
) -> dict[str, tuple[str, ...]]:
    """Tool names per server: declared, or read from AlphaApollo's ``--tools`` argument."""

    if declared is not None and not isinstance(declared, Mapping):
        raise TypeError("mcp_tools must be a mapping of server name to tool names")
    resolved: dict[str, tuple[str, ...]] = {}
    for name, spec in servers.items():
        tools: Sequence[str] | None = (declared or {}).get(name)
        if tools is None:
            args = list(spec.get("args") or ())
            if "--tools" in args and args.index("--tools") + 1 < len(args):
                tools = args[args.index("--tools") + 1].split(",")
        if not tools or isinstance(tools, (str, bytes)):
            raise ValueError(f"MCP server {name!r} needs its tool names in mcp_tools")
        for tool in tools:
            if not isinstance(tool, str) or _NAME.fullmatch(tool) is None:
                raise ValueError(f"MCP tool name {tool!r} must be a literal name")
        resolved[name] = tuple(tools)
    unknown = set(declared or {}) - set(servers)
    if unknown:
        raise ValueError(f"mcp_tools names undeclared servers: {sorted(unknown)}")
    return resolved


def _is_excluded_ro_path(path: str, *, home: str, state: str) -> bool:
    """Paths that must never be mounted read-only (system roots, HOME, state ancestors)."""

    if path in {"/", "/usr", "/etc", "/tmp", "/dev", "/proc"} or path.startswith(
        ("/usr/", "/etc/", "/dev/", "/proc/")
    ):
        return True
    if path == home or home.startswith(path + os.sep):
        return True
    return path == state or state.startswith(path + os.sep)


def _without_name(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "name"}


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _shell_quote(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_./=:-]+", value):
        return value
    return "'" + value.replace("'", "'\\''") + "'"


def _hook_summary(path: Path) -> dict[str, Any]:
    """Count the hook's allow/deny decisions and name every denied tool."""

    allowed = 0
    denied: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {"unreadable": True}
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record.get("decision") == "allow":
            allowed += 1
        else:
            denied.append(str(record.get("tool")))
    return {"allowed": allowed, "denied": len(denied), "denied_tools": sorted(set(denied))}


def parse_stream_json(
    stdout: str, *, tool_names: Mapping[str, str] | None = None
) -> ExternalRunOutcome:
    """Normalize agy's ``stream-json`` output into one outcome.

    Steps are keyed by ``step_index``: text deltas of an ``agent_response`` are
    joined until its ``DONE`` update, and each ``DONE`` tool step becomes a call
    and its result. ``tool_names`` maps each granted agy tool name to the name
    reported to the Runtime; a tool step outside it keeps its agy name and is
    listed in ``non_mcp_tool_steps`` so an isolation failure stays visible.
    """

    if not isinstance(stdout, str):
        raise TypeError("stdout must be a string")
    allowed = dict(tool_names or {})
    events: list[ExternalEvent] = []
    metadata: dict[str, Any] = {"agent": "agy"}
    unhandled: list[str] = []
    non_mcp: list[str] = []
    media_reads: list[str] = []
    errors: list[str] = []
    texts: dict[int, list[str]] = {}
    final_text = ""
    usage: dict[str, Any] = {}
    termination_reason = "external_error"
    saw_result = False

    for number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"agy stream-json line {number} is not valid JSON: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"agy stream-json line {number} is not a JSON object")
        kind = record.get("event")
        if kind == "init":
            init = record.get("init") if isinstance(record.get("init"), Mapping) else {}
            metadata.update(
                conversation_id=record.get("conversation_id"),
                model=init.get("model"),
                agent_name=init.get("agent"),
                permission_mode=init.get("permission_mode"),
                session_tools=len(init.get("tools") or ()),
            )
        elif kind == "step_update":
            step = record.get("step_update")
            if not isinstance(step, Mapping):
                unhandled.append("step_update_without_payload")
                continue
            _project_step(step, texts, events, allowed, non_mcp, media_reads, errors, unhandled)
        elif kind == "result":
            saw_result = True
            result = record.get("result") if isinstance(record.get("result"), Mapping) else {}
            final_text = str(result.get("response") or "")
            raw_usage = result.get("usage")
            usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
            status = result.get("status")
            termination_reason = "final" if status == "SUCCESS" else "external_error"
            metadata.update(
                status=status,
                num_turns=result.get("num_turns"),
                duration_seconds=result.get("duration_seconds"),
                finished_reason=result.get("finished_reason"),
            )
            if result.get("error"):
                metadata["error"] = str(result["error"])[:2000]
        else:
            unhandled.append(str(kind))

    if not saw_result:
        metadata["missing_result_event"] = True
    metadata["non_mcp_tool_steps"] = non_mcp
    metadata["media_reads"] = len(media_reads)
    if media_reads:
        metadata["media_read_failures"] = sum(1 for status in media_reads if status != "ok")
    if errors:
        metadata["error_steps"] = errors
    if unhandled:
        metadata["unhandled_event_types"] = sorted(set(unhandled))
    return ExternalRunOutcome(
        final_text=final_text,
        events=tuple(events),
        termination_reason=termination_reason,
        usage=usage,
        provider_metadata=metadata,
    )


def _project_step(
    step: Mapping[str, Any],
    texts: dict[int, list[str]],
    events: list[ExternalEvent],
    allowed: Mapping[str, str],
    non_mcp: list[str],
    media_reads: list[str],
    errors: list[str],
    unhandled: list[str],
) -> None:
    index = step.get("step_index")
    step_type = step.get("step_type")
    if isinstance(step.get("text_delta"), str) and isinstance(index, int):
        texts.setdefault(index, []).append(step["text_delta"])
    if step.get("state") != "DONE":
        return
    if step_type == "agent_response":
        text = "".join(texts.pop(index, [])) if isinstance(index, int) else ""
        if text:
            events.append(ExternalEvent(kind="message", content=text, raw=dict(step)))
    elif step_type == "tool":
        info = step.get("tool_info") if isinstance(step.get("tool_info"), Mapping) else {}
        name = str(step.get("tool_name") or info.get("name") or "")
        if not name:
            unhandled.append("tool_step_without_name")
            return
        if name in _MEDIA_STEP_NAMES:
            # Opening an image agy saved is not an Environment step.
            media_reads.append("error" if info.get("error") else "ok")
            return
        if name not in allowed:
            non_mcp.append(name)
        reported = allowed.get(name, name)
        call_id = f"agy-step-{index}"
        events.append(
            ExternalEvent(
                kind="tool_call",
                tool_call=ToolCall(
                    id=call_id,
                    name=reported,
                    arguments=encode_arguments(info.get("parameters") or {}),
                ),
                raw=dict(step),
            )
        )
        error = info.get("error")
        output = info.get("output")
        events.append(
            ExternalEvent(
                kind="tool_result",
                content=json.dumps(error) if error else str(output or ""),
                call_id=call_id,
                failed=bool(error),
                raw=dict(info),
            )
        )
    elif step_type == "error_message":
        errors.append(str(step.get("text_delta") or step.get("error") or "error_message"))
    elif step_type in {"user_input", "checkpoint"}:
        return
    elif step.get("subagent_info") is not None:
        non_mcp.append("subagent")
    else:
        unhandled.append(f"step:{step_type}")
