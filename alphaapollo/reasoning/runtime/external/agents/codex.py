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

"""OpenAI Codex as an external agent session.

Driven through ``codex exec - --json`` with the prompt on stdin.  The official
TypeScript and Python SDKs spawn the same binary and read the same JSONL event
stream, so this is the vendor's own integration seam rather than a workaround.

Two Codex-specific facts shape this adapter:

* There is no ``--system-prompt``.  The role's system text is prepended to the
  prompt and the outcome records ``system_prompt_inlined`` so a reader never
  assumes Codex received it as a separate system message.
* ``--ignore-user-config`` skips ``config.toml`` but still loads the operator's
  ``$CODEX_HOME/agents/*.toml``, which arrive as non-fatal ``error`` items.
  Those are counted in the outcome metadata instead of becoming trajectory
  events, because turning startup warnings into observations would invent turns.

Model routing stays config-driven: ``config_overrides`` are passed verbatim as
``-c key=value`` so a run can point Codex at a local server without touching the
operator's ``~/.codex/config.toml``.  ``mcp_servers`` uses the same mechanism,
and its calls arrive as ``mcp_tool_call`` items this parser already projects.

Bridging Codex costs the sandbox choice.  ``codex exec`` has no channel to
answer an approval request, so every MCP tool call is auto-denied unless
``--approve-for-me`` answers them, and the CLI refuses that flag together with
``-s``.  A bridged run therefore passes ``sandbox=None``.  Codex's own shell
then runs under ``--approve-for-me``'s workspace-write policy, one more reason
it is not a matched condition against agents whose native tools switch off.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from alphaapollo.common.generation.base import ToolCall
from alphaapollo.reasoning.runtime.agent_runtime import AgentTask
from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
    codex_config_overrides,
    normalize_mcp_servers,
)
from alphaapollo.reasoning.runtime.external.cli import (
    CliRunner,
    CliSettings,
    finalize_outcome,
    run_cli,
)
from alphaapollo.reasoning.runtime.external_agent_runtime import (
    ExternalEvent,
    ExternalRunOutcome,
    encode_arguments,
    flatten_content_blocks,
)

__all__ = ["CodexSession", "parse_exec_json"]

_SANDBOX_MODES = ("read-only", "workspace-write", "danger-full-access")

#: Item types that describe an action plus its result in one completed record.
_ACTION_ITEMS = ("command_execution", "file_change", "mcp_tool_call", "web_search")


class _CodexExecSession:
    """One headless ``codex exec`` invocation per task."""

    def __init__(
        self,
        *,
        cli: str = "codex",
        model: str | None = None,
        timeout_s: float = 600.0,
        sandbox: str | None = "read-only",
        config_overrides: Sequence[str] = (),
        mcp_servers: Mapping[str, Any] | None = None,
        ignore_user_config: bool = True,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: CliRunner | None = None,
    ) -> None:
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("model must be a non-empty string when provided")
        if sandbox is not None and sandbox not in _SANDBOX_MODES:
            raise ValueError(
                f"sandbox must be None or one of {list(_SANDBOX_MODES)}, got {sandbox!r}"
            )
        if isinstance(config_overrides, (str, bytes)) or not isinstance(config_overrides, Sequence):
            raise TypeError("config_overrides must be a sequence of arguments")
        for override in config_overrides:
            if not isinstance(override, str) or "=" not in override:
                raise ValueError("config_overrides entries must look like 'key=value'")
        if not isinstance(ignore_user_config, bool):
            raise TypeError("ignore_user_config must be a bool")
        self._settings = CliSettings(
            cli=cli, timeout_s=timeout_s, env=env, extra_args=extra_args, runner=runner
        )
        self._model = model
        self._sandbox = sandbox
        servers = normalize_mcp_servers(mcp_servers)
        if servers and sandbox is not None:
            raise ValueError(
                "codex exec auto-denies MCP tool calls unless --approve-for-me answers them, "
                "and that flag cannot be combined with -s; a bridged run must set sandbox=None"
            )
        if not servers and sandbox is None:
            raise ValueError("sandbox=None is only meaningful for a bridged run with mcp_servers")
        self._config_overrides = tuple(config_overrides) + tuple(codex_config_overrides(servers))
        self._ignore_user_config = ignore_user_config
        self._closed = False

    def argv(self) -> list[str]:
        """Build the exact command line, exposed so tests can assert isolation."""

        argv = [self._settings.cli, "exec", "-", "--json", "--skip-git-repo-check", "--ephemeral"]
        if self._ignore_user_config:
            argv.extend(("--ignore-user-config", "--ignore-rules"))
        if self._sandbox is not None:
            argv.extend(("-s", self._sandbox))
        else:
            # Without this every bridged tool call comes back "user cancelled".
            argv.append("--approve-for-me")
        if self._model is not None:
            argv.extend(("-m", self._model))
        for override in self._config_overrides:
            argv.extend(("-c", override))
        argv.extend(self._settings.extra_args)
        return argv

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("CodexSession is closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        # Codex has no --system-prompt, so the role's system text is prepended.
        prompt = f"{task.system}\n\n{task.prompt}" if task.system else task.prompt
        run = run_cli(
            self.argv(),
            prompt=prompt,
            workspace=workspace,
            settings=self._settings,
            cancel=cancel,
        )
        return finalize_outcome(
            parse_exec_json(run.stdout),
            run,
            timeout_s=self._settings.timeout_s,
            extra={"system_prompt_inlined": bool(task.system)},
        )

    def close(self) -> None:
        self._closed = True


class CodexSession:
    """Select portable ``codex exec`` or the reviewed native app-server profile.

    Absence of ``profile`` preserves the existing public adapter.  The one
    named profile is intentionally closed and delegates to a separate owner so
    image-era Codex options cannot leak into the matched robotics condition.
    """

    def __init__(
        self,
        *,
        cli: str = "codex",
        model: str | None = None,
        timeout_s: float = 600.0,
        sandbox: str | None = "read-only",
        config_overrides: Sequence[str] = (),
        mcp_servers: Mapping[str, Any] | None = None,
        ignore_user_config: bool = True,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: CliRunner | None = None,
        profile: str | None = None,
        auth_mode: str | None = None,
        reasoning_effort: str | None = None,
        release_manifest: str | Path | None = None,
        release_root: str | Path | None = None,
        provider: Mapping[str, Any] | None = None,
        expected_manifest_sha256: str | None = None,
        expected_launcher_version: str | None = None,
        expected_launcher_sha256: str | None = None,
    ) -> None:
        if profile is None:
            reviewed_only = {
                "auth_mode": auth_mode,
                "reasoning_effort": reasoning_effort,
                "release_manifest": release_manifest,
                "release_root": release_root,
                "provider": provider,
                "expected_manifest_sha256": expected_manifest_sha256,
                "expected_launcher_version": expected_launcher_version,
                "expected_launcher_sha256": expected_launcher_sha256,
            }
            unexpected = sorted(name for name, value in reviewed_only.items() if value is not None)
            if unexpected:
                raise ValueError(
                    f"portable codex exec cannot configure reviewed app-server fields: {unexpected}"
                )
            self._delegate: Any = _CodexExecSession(
                cli=cli,
                model=model,
                timeout_s=timeout_s,
                sandbox=sandbox,
                config_overrides=config_overrides,
                mcp_servers=mcp_servers,
                ignore_user_config=ignore_user_config,
                extra_args=extra_args,
                env=env,
                runner=runner,
            )
            return
        from alphaapollo.reasoning.runtime.external.agents._codex.session import (
            REVIEWED_CODEX_PROFILE,
            ReviewedCodexSession,
        )

        if profile != REVIEWED_CODEX_PROFILE:
            raise ValueError(f"unknown Codex session profile {profile!r}")
        if (
            cli != "codex"
            or sandbox != "read-only"
            or tuple(config_overrides)
            or mcp_servers is not None
            or ignore_user_config is not True
            or tuple(extra_args)
            or env is not None
        ):
            raise ValueError("reviewed Codex profile cannot configure portable codex exec fields")
        self._delegate = ReviewedCodexSession(
            profile=profile,
            auth_mode=auth_mode,
            model=model,
            timeout_s=timeout_s,
            reasoning_effort=reasoning_effort,
            release_manifest=release_manifest,
            release_root=release_root,
            provider=provider,
            runner=runner,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_launcher_version=expected_launcher_version,
            expected_launcher_sha256=expected_launcher_sha256,
        )

    def __getattr__(self, name: str) -> Any:
        """Preserve the portable adapter's observable surface through the facade."""

        if name == "_delegate":
            raise AttributeError(name)
        return getattr(self._delegate, name)

    def argv(self) -> list[str]:
        argv = getattr(self._delegate, "argv", None)
        if not callable(argv):
            raise RuntimeError(
                "reviewed Codex launch argv is Episode-bound and unavailable before MCP binding"
            )
        return argv()

    def bind_environment_capability(self, **capability: Any) -> None:
        bind = getattr(self._delegate, "bind_environment_capability", None)
        if not callable(bind):
            raise TypeError("portable codex exec does not accept an Environment capability")
        bind(**capability)

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
    ) -> str:
        """Forward rich input only to a Codex profile with a native media seam."""

        prepare = getattr(self._delegate, "prepare_initial_observation", None)
        if not callable(prepare):
            raise TypeError("portable codex exec does not support a rich initial observation")
        prepared = prepare(observation, prompt=prompt, workspace=workspace)
        if not isinstance(prepared, str):
            raise TypeError("Codex initial observation preparation must return a string prompt")
        return prepared

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        return self._delegate.run(task, workspace=workspace, cancel=cancel)

    def close(self) -> None:
        self._delegate.close()


def parse_exec_json(stdout: str) -> ExternalRunOutcome:
    """Normalize a ``codex exec --json`` stream into one outcome.

    Only ``item.completed`` is projected: it carries the whole record, and using
    ``item.started`` as well would double every action.  Unknown event and item
    types are named in the metadata rather than dropped.
    """

    if not isinstance(stdout, str):
        raise TypeError("stdout must be a string")

    events: list[ExternalEvent] = []
    metadata: dict[str, Any] = {"agent": "codex"}
    unhandled: list[str] = []
    warnings: list[str] = []
    usage: dict[str, Any] = {}
    final_text = ""
    termination_reason = "external_error"
    seen_completion = False

    for number, line in enumerate(stdout.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"codex exec line {number} is not valid JSON: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"codex exec line {number} is not a JSON object")

        record_type = record.get("type")
        if record_type == "thread.started":
            metadata["thread_id"] = record.get("thread_id")
        elif record_type in {"turn.started", "item.started", "item.updated"}:
            continue
        elif record_type == "turn.completed":
            seen_completion = True
            termination_reason = "final"
            raw_usage = record.get("usage")
            usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
        elif record_type == "turn.failed":
            seen_completion = True
            termination_reason = "external_error"
            metadata["error"] = _error_message(record.get("error"))
        elif record_type == "error":
            termination_reason = "external_error"
            metadata["error"] = str(record.get("message") or "")
        elif record_type == "item.completed":
            item = record.get("item")
            if not isinstance(item, Mapping):
                unhandled.append("item.completed_without_item")
                continue
            text = _project_item(item, events, unhandled, warnings)
            if text:
                final_text = text
        else:
            unhandled.append(str(record_type))

    if not seen_completion:
        metadata["missing_turn_completion"] = True
    if warnings:
        # Startup warnings are configuration noise, not agent behaviour.
        metadata["startup_warnings"] = len(warnings)
        metadata["startup_warning_sample"] = warnings[:3]
    if unhandled:
        metadata["unhandled_event_types"] = sorted(set(unhandled))
    return ExternalRunOutcome(
        final_text=final_text,
        events=tuple(events),
        termination_reason=termination_reason,
        usage=usage,
        provider_metadata=metadata,
    )


def _error_message(error: Any) -> str:
    if isinstance(error, Mapping):
        return str(error.get("message") or "")
    return str(error or "")


def _project_item(
    item: Mapping[str, Any],
    events: list[ExternalEvent],
    unhandled: list[str],
    warnings: list[str],
) -> str:
    """Append the events for one completed item; return its final text, if any."""

    item_type = str(item.get("type") or "")
    if item_type == "agent_message":
        text = str(item.get("text") or "")
        if text:
            events.append(ExternalEvent(kind="message", content=text, raw=item))
        return text
    if item_type == "reasoning":
        text = str(item.get("text") or "")
        if text:
            events.append(ExternalEvent(kind="reasoning", content=text, raw=item))
        return ""
    if item_type == "error":
        # Non-fatal per the vendor schema; recorded as metadata, not a turn.
        warnings.append(str(item.get("message") or ""))
        return ""
    if item_type in _ACTION_ITEMS:
        events.extend(_action_events(item, item_type))
        return ""
    unhandled.append(f"item:{item_type}")
    return ""


def _action_events(item: Mapping[str, Any], item_type: str) -> list[ExternalEvent]:
    """Split one completed action item into its call and its result.

    Codex reports an action and its outcome as a single record, but a trajectory
    needs the request the agent made and the observation it received separately.
    """

    call_id = str(item.get("id") or "")
    tool_id, arguments, output, failed = _action_shape(item, item_type)
    if not call_id:
        call_id = f"{tool_id}-call"
    return [
        ExternalEvent(
            kind="tool_call",
            tool_call=ToolCall(id=call_id, name=tool_id, arguments=encode_arguments(arguments)),
            raw=item,
        ),
        ExternalEvent(
            kind="tool_result",
            content=output,
            call_id=call_id,
            tool_id=tool_id,
            failed=failed,
            raw=item,
        ),
    ]


def _action_shape(item: Mapping[str, Any], item_type: str) -> tuple[str, Any, str, bool]:
    status_failed = str(item.get("status") or "") == "failed"
    if item_type == "command_execution":
        exit_code = item.get("exit_code")
        failed = status_failed or (isinstance(exit_code, int) and exit_code != 0)
        return (
            "shell",
            {"command": item.get("command")},
            str(item.get("aggregated_output") or ""),
            failed,
        )
    if item_type == "file_change":
        changes = item.get("changes") or []
        return "apply_patch", {"changes": changes}, encode_arguments(changes), status_failed
    if item_type == "mcp_tool_call":
        error = item.get("error")
        result = item.get("result")
        content = flatten_content_blocks(
            result.get("content") if isinstance(result, Mapping) else result
        )
        if isinstance(error, Mapping) and error.get("message"):
            content = str(error["message"])
        tool_id = f"{item.get('server') or 'mcp'}.{item.get('tool') or 'tool'}"
        return tool_id, item.get("arguments") or {}, content, status_failed or error is not None
    query = str(item.get("query") or "")
    return "web_search", {"query": query}, query, status_failed
