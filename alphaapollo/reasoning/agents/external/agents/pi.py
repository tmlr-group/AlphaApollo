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

"""pi (earendil-works/pi) as an external agent session.

Driven through ``pi -p --mode json`` with the prompt on stdin: one shot in, one
JSONL event stream out.  pi also offers ``--mode rpc`` for bidirectional
control, which is what a steering or multi-turn driver would need; a single
``AgentTask`` does not, so this adapter stays on the simpler unidirectional
mode.

pi-hosted runs are the ones whose built-in tool ids (``read``, ``bash``, ``edit``,
``write``, ``grep``, ``find``, ``ls``) are exactly this repository's
``PUBLIC_TOOL_IDS`` -- they were vendored from it (see ``PI_SOURCE``).  It is
also the one with no MCP client, so ``mcp_servers`` is served through
``pi_extension.ts``, a bundled extension that speaks MCP to the same server the
other native runners spawn.  Because an extension registers plain names, a
bridged pi-hosted run is the one whose model-facing surface matches the native path:
``bash``, not ``mcp__alphaapollo__bash``.  Bridging costs the tool mode --
``--no-tools`` would disable extension tools too, and the default leaves pi's
own beside ours -- so a bridged run must choose ``no_builtin`` or ``allowlist``.

pi exits zero even when a provider rejects the request, emitting an assistant
message with empty content.  That silence is reported as ``external_error``
rather than an empty successful answer. An explicitly length-limited settled
reply is ``truncated``, including a reply containing only reasoning.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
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
    flatten_content_blocks,
)
from alphaapollo.reasoning.model_call_clock import active_model_call_clock

__all__ = [
    "EXTENSION_PATH",
    "IMAGE_HISTORY_ENV",
    "IMAGE_HISTORY_SLACK_ENV",
    "INITIAL_CONTENT_ENV",
    "SAMPLING_ENV",
    "CONTEXT_ENV",
    "TOKENIZE_TIMEOUT_ENV",
    "AUDIT_ENV",
    "MODEL_CALLS_ENV",
    "RUN_ID_ENV",
    "CONVERSATION_ID_ENV",
    "CONVERSATION_HEADER",
    "SERVERS_ENV",
    "CodexViaPiSession",
    "PiConfiguredDefaultIdentity",
    "PiContextExhausted",
    "PiSession",
    "parse_mode_json",
    "probe_pi_cli_version",
    "probe_pi_configured_default",
    "probe_pi_model_api",
]

_TOOL_MODES = ("default", "none", "no_builtin", "allowlist")

#: Tool modes that actually leave the bridged tools reachable and alone.
_BRIDGED_TOOL_MODES = ("no_builtin", "allowlist")

#: The bundled extension, loaded with ``-e``; it is packaged data, not source.
EXTENSION_PATH = Path(__file__).parent.parent / "bridge" / "pi_extension.ts"

#: How the extension learns which servers to speak to. pi has no way to pass
#: arguments to an extension, so the declaration travels in the environment.
SERVERS_ENV = "ALPHAAPOLLO_MCP_SERVERS"

#: Per-task sidecar consumed by the bundled extension before Pi's first model call.
INITIAL_CONTENT_ENV = "ALPHAAPOLLO_INITIAL_CONTENT_PATH"

#: Model-request image window enforced by the bundled extension.
IMAGE_HISTORY_ENV = "ALPHAAPOLLO_PI_IMAGE_HISTORY_MESSAGES"

#: Extra image-bearing messages the window may hold before it drops back to
#: ``image_history_messages``. Between drops the request only grows at its end,
#: so a provider prompt cache that matches only whole earlier requests still hits.
IMAGE_HISTORY_SLACK_ENV = "ALPHAAPOLLO_PI_IMAGE_HISTORY_SLACK"

#: Explicit OpenAI Chat Completions overrides, applied by the bundled extension.
SAMPLING_ENV = "ALPHAAPOLLO_PI_SAMPLING"
CONTEXT_ENV = "ALPHAAPOLLO_PI_CONTEXT_LIMIT"
TOKENIZE_TIMEOUT_ENV = "ALPHAAPOLLO_PI_TOKENIZE_TIMEOUT_MS"
AUDIT_ENV = "ALPHAAPOLLO_PI_AUDIT_PATH"
#: Ask the bundled extension to bracket each model request on stderr.
MODEL_CALLS_ENV = "ALPHAAPOLLO_PI_REPORT_MODEL_CALLS"
EXACT_SYSTEM_ENV = "ALPHAAPOLLO_PI_EXACT_SYSTEM_PROMPT"

#: Opaque per-invocation identifier available to operator-configured model headers.
RUN_ID_ENV = "ALPHAAPOLLO_PI_RUN_ID"
#: Gateway routing ID the bundled extension sends as ``CONVERSATION_HEADER`` with each
#: OpenAI-compatible model request, so one conversation keeps reusing one replica's
#: prefix cache. Transport only: the model never sees it.
CONVERSATION_ID_ENV = "ALPHAAPOLLO_PI_CONVERSATION_ID"
CONVERSATION_HEADER = "X-Conversation-ID"
_CONVERSATION_HEADER_PREFIX = "ALPHAAPOLLO_PI_CONVERSATION_HEADER:"
_TURN_LIMIT_ENV = "ALPHAAPOLLO_PI_MAX_TURNS"
# The extension's bound on consecutive follow-ups after a reply without a tool call
# while the bridged episode is still live (0 = off, the extension's default).
CONTINUE_LIMIT_ENV = "ALPHAAPOLLO_PI_CONTINUE_LIMIT"
_TURN_BUDGET_PREFIX = "ALPHAAPOLLO_PI_TURN_BUDGET:"
_PUBLIC_LIFECYCLE_ENV = "ALPHAAPOLLO_PI_PUBLIC_LIFECYCLE"
_CONTEXT_BUDGET_PREFIX = "ALPHAAPOLLO_PI_CONTEXT_BUDGET:"
_SAMPLING_APPLIED_PREFIX = "ALPHAAPOLLO_PI_SAMPLING_APPLIED:"
#: The bundled extension ends a run deliberately after idle tool results; Pi then
#: reports the cut stream as an aborted provider error.
_IDLE_LIMIT_PREFIX = "ALPHAAPOLLO_PI_IDLE_LIMIT:"
_SAMPLING_FAILURE_PREFIX = "ALPHAAPOLLO_PI_SAMPLING_FAILURE:"
_COMPACTION_USAGE_PREFIX = "ALPHAAPOLLO_PI_COMPACTION_USAGE:"
_COMPACTION_RETRY_PREFIX = "ALPHAAPOLLO_PI_COMPACTION_RETRY:"
_COMPACTION_FAILURE_PREFIX = "ALPHAAPOLLO_PI_COMPACTION_FAILURE:"

_INITIAL_CONTENT_VERSION = 1
_MAX_INITIAL_CONTENT_BYTES = 8 * 1024 * 1024
_PREFLIGHT_TIMEOUT_S = 10.0
_STARTUP_STDERR_LIMIT = 2_000
_PROVIDER_ERROR_LIMIT = 2_000
_IMAGE_ISOLATION_ERROR_DETAILS_KEY = "alphaapolloImageIsolationError"
_IMAGE_ISOLATION_STDERR_PREFIX = "ALPHAAPOLLO_PI_IMAGE_ISOLATION_FAILURE:"
_SESSION_ENV_KEYS = (
    SERVERS_ENV,
    INITIAL_CONTENT_ENV,
    IMAGE_HISTORY_ENV,
    IMAGE_HISTORY_SLACK_ENV,
    SAMPLING_ENV,
    CONTEXT_ENV,
    TOKENIZE_TIMEOUT_ENV,
    AUDIT_ENV,
    MODEL_CALLS_ENV,
    EXACT_SYSTEM_ENV,
    RUN_ID_ENV,
    CONVERSATION_ID_ENV,
    _TURN_LIMIT_ENV,
    _PUBLIC_LIFECYCLE_ENV,
)


def _private_audit_root(path: str | Path) -> Path:
    root = Path(path)
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError("audit_directory must be an absolute directory without symlinks")
    metadata = root.lstat()
    if (
        not stat.S_ISDIR(metadata.st_mode)
        or metadata.st_uid != os.getuid()
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise ValueError("audit_directory must be an existing private directory owned by this user")
    return root


def _normalize_sampling(sampling: Mapping[str, Any] | None) -> dict[str, int | float | bool]:
    if sampling is None:
        return {}
    if not isinstance(sampling, Mapping):
        raise TypeError("sampling must be a mapping")
    unknown = set(sampling) - {
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "max_tokens",
        "skip_special_tokens",
        # vLLM's cap on reasoning tokens (needs its reasoning parser); the extension
        # refuses to send it to OpenAI's own API.
        "thinking_token_budget",
    }
    if unknown:
        raise ValueError(f"unsupported Pi sampling fields: {sorted(unknown)}")
    result = dict(sampling)
    for name, value in result.items():
        if name == "skip_special_tokens":
            # vLLM detokenization only; generation is unchanged. With the default
            # (true) Qwen3.8 replies were observed to lose everything after the
            # reasoning, so a valid tool call reached Pi as a thinking-only reply.
            if not isinstance(value, bool):
                raise ValueError("sampling.skip_special_tokens must be a boolean")
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"sampling.{name} must be a number")
        if name in ("seed", "top_k", "max_tokens", "thinking_token_budget"):
            if not isinstance(value, int) or abs(value) > 2**53 - 1:
                raise ValueError(f"sampling.{name} must be a JavaScript-safe integer")
            if name in ("max_tokens", "thinking_token_budget") and value < 1:
                raise ValueError(f"sampling.{name} must be positive")
            if name == "top_k" and value < -1:
                raise ValueError("sampling.top_k must be at least -1")
        elif not math.isfinite(value):
            raise ValueError(f"sampling.{name} must be finite")
        elif name == "temperature" and not 0 <= value <= 2:
            raise ValueError("sampling.temperature must be between 0 and 2")
        elif name == "top_p" and not 0 < value <= 1:
            raise ValueError("sampling.top_p must be greater than 0 and at most 1")
    return result


# Pi Coding Agent's own compaction defaults (docs/domains/shared_setting.md).
PI_DEFAULT_COMPACTION = {"enabled": True, "reserveTokens": 16384, "keepRecentTokens": 20000}


def _normalize_compaction(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(PI_DEFAULT_COMPACTION):
        raise ValueError(f"compaction must set exactly {sorted(PI_DEFAULT_COMPACTION)}")
    if type(value["enabled"]) is not bool or any(
        type(value[name]) is not int or value[name] < 1
        for name in ("reserveTokens", "keepRecentTokens")
    ):
        raise ValueError("compaction needs a boolean and two positive token counts")
    return dict(value)


_CONTEXT_EXHAUSTED = re.compile(
    r"prompt exhausts context_limit; history was not truncated "
    r"\(prompt_tokens=(\d+), context_limit=(\d+)\)"
)


class PiContextExhausted(RuntimeError):
    """The counted prompt still exceeds context_limit although compaction is enabled.

    ``context_exhaustion`` is the auditable record a caller may score as the
    method exhausting its declared context budget (AlphaDiana-dev#332).
    """

    def __init__(self, message: str, *, context_exhaustion: Mapping[str, Any]) -> None:
        self.context_exhaustion = dict(context_exhaustion)
        super().__init__(message)


def _request_options_failure(
    detail: str, *, context_limit: int | None, compaction: Mapping[str, Any] | None
) -> RuntimeError:
    message = "pi request options failed: " + detail
    match = _CONTEXT_EXHAUSTED.search(detail)
    if (
        match is None
        or compaction is None
        or compaction.get("enabled") is not True
        or context_limit is None
        or int(match.group(2)) != context_limit
        or int(match.group(1)) < context_limit
    ):
        return RuntimeError(message)
    return PiContextExhausted(
        message,
        context_exhaustion={
            "context_limit": context_limit,
            "prompt_tokens": int(match.group(1)),
            "compaction": dict(compaction),
        },
    )


def pi_compaction_settings(env: Mapping[str, str]) -> dict[str, Any]:
    """Pi's effective compaction: its agent settings.json over Pi's defaults."""
    root = env.get("PI_CODING_AGENT_DIR") or str(Path.home() / ".pi" / "agent")
    path = Path(root) / "settings.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        settings = {}
    configured = settings.get("compaction", {}) if isinstance(settings, Mapping) else None
    if not isinstance(configured, Mapping):
        raise RuntimeError(f"Pi settings {path} hold no compaction mapping")
    return {name: configured.get(name, default) for name, default in PI_DEFAULT_COMPACTION.items()}


def _clean_session_environment(source: Mapping[str, str]) -> dict[str, str]:
    cleaned = dict(source)
    for name in _SESSION_ENV_KEYS:
        cleaned.pop(name, None)
    return cleaned


@dataclass(frozen=True, slots=True)
class PiConfiguredDefaultIdentity:
    """Provider/model selected by Pi without a CLI identity override."""

    provider: str
    model: str
    thinking: str


def probe_pi_cli_version(cli: str = "pi") -> str:
    """Return the exact version reported by the Pi executable used for a run."""

    try:
        completed = subprocess.run(
            [cli, "--version"],
            capture_output=True,
            check=False,
            encoding="utf-8",
            text=True,
            timeout=_PREFLIGHT_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
        raise RuntimeError("could not query the Pi CLI version") from exc
    if completed.returncode != 0:
        raise RuntimeError(f"Pi CLI version probe exited with code {completed.returncode}")
    version = completed.stdout.strip()
    if not version:
        raise RuntimeError("Pi CLI version probe returned empty output")
    return version


def _probe_pi_rpc_state(
    cli: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Mapping[str, Any]:
    request_id = "alphaapollo-configured-default"
    request = json.dumps({"id": request_id, "type": "get_state"}) + "\n"
    argv = [
        cli,
        "--mode",
        "rpc",
        "--no-session",
        "--no-approve",
        "--no-builtin-tools",
        "--no-extensions",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
    ]
    if provider is not None and model is not None:
        argv.extend(("--provider", provider, "--model", model))
    try:
        # Runtime tasks use fresh workspaces. Do not read this checkout's Pi settings.
        with tempfile.TemporaryDirectory(prefix="alphaapollo-pi-default-") as workspace:
            completed = subprocess.run(
                argv,
                input=request,
                capture_output=True,
                check=False,
                cwd=workspace,
                encoding="utf-8",
                text=True,
                timeout=_PREFLIGHT_TIMEOUT_S,
                env=_clean_session_environment(env) if env is not None else None,
            )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
        raise RuntimeError("could not query Pi's model state") from exc
    if completed.returncode != 0:
        raise RuntimeError(f"Pi model state probe exited with code {completed.returncode}")

    response: Mapping[str, Any] | None = None
    for _, line in _numbered_json_lines(completed.stdout):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Pi model state probe returned invalid JSON") from exc
        if not isinstance(record, Mapping):
            raise RuntimeError("Pi model state probe returned a non-object record")
        if record.get("id") == request_id and record.get("command") == "get_state":
            response = record
    if response is None or response.get("success") is not True:
        raise RuntimeError("Pi model state probe returned no successful state response")
    data = response.get("data")
    if not isinstance(data, Mapping):
        raise RuntimeError("Pi model state probe omitted session state")
    if data.get("messageCount") != 0 or data.get("pendingMessageCount") != 0:
        raise RuntimeError("Pi model state probe unexpectedly created model messages")
    return data


def probe_pi_configured_default(cli: str = "pi") -> PiConfiguredDefaultIdentity:
    """Resolve Pi's configured default with an RPC state query and no model request."""
    data = _probe_pi_rpc_state(cli)
    model = data.get("model")
    if not isinstance(model, Mapping):
        raise RuntimeError("Pi configured-default probe resolved no model")
    provider = model.get("provider")
    model_id = model.get("id")
    thinking = data.get("thinkingLevel")
    for name, value in (
        ("provider", provider),
        ("model", model_id),
        ("thinking", thinking),
    ):
        if not isinstance(value, str) or not value.strip():
            raise RuntimeError(f"Pi configured-default probe omitted {name}")
    return PiConfiguredDefaultIdentity(
        provider=provider.strip(),
        model=model_id.strip(),
        thinking=thinking.strip(),
    )


def probe_pi_model_api(
    *, provider: str, model: str, env: Mapping[str, str], cli: str = "pi"
) -> str:
    """Read the API Pi selects for an explicit model without sending any prompt."""
    selected = _probe_pi_rpc_state(cli, provider=provider, model=model, env=env).get("model")
    if (
        not isinstance(selected, Mapping)
        or selected.get("provider") != provider
        or selected.get("id") != model.removeprefix(f"{provider}/")
    ):
        raise ValueError(f"Pi did not resolve the configured model {model!r} for {provider!r}")
    api = selected.get("api")
    if not isinstance(api, str) or not api:
        raise ValueError(f"Pi did not report the API for model {model!r}")
    return api


class PiSession:
    """One headless Pi invocation per task step, optionally continuing its conversation."""

    # Constructor and composition share the defaults recorded in run identity.
    CONFIG_DEFAULTS = {"timeout_s": 600}

    def __init__(
        self,
        *,
        cli: str = "pi",
        model: str | None = None,
        provider: str | None = None,
        thinking: str | None = None,
        timeout_s: float | None = CONFIG_DEFAULTS["timeout_s"],
        tool_mode: str = "default",
        tools: Sequence[str] = (),
        mcp_servers: Mapping[str, Any] | None = None,
        isolate_discovery: bool = False,
        configured_default: bool = False,
        image_history_messages: int | None = None,
        image_history_slack: int | None = None,
        sampling: Mapping[str, Any] | None = None,
        context_limit: int | None = None,
        tokenize_timeout_s: float | None = None,
        compaction: Mapping[str, Any] | None = None,
        audit_directory: str | Path | None = None,
        experimental_public_lifecycle_continuation: bool = False,
        continuation: bool = False,
        conversation_header: bool = False,
        max_turns: int | None = None,
        continue_limit: int | None = None,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        for name, value in (("model", model), ("provider", provider), ("thinking", thinking)):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if not isinstance(isolate_discovery, bool):
            raise TypeError("isolate_discovery must be a bool")
        if not isinstance(configured_default, bool):
            raise TypeError("configured_default must be a bool")
        if configured_default and any(
            value is not None
            for value in (model, provider, thinking, sampling, context_limit, tokenize_timeout_s)
        ):
            raise ValueError(
                "configured_default cannot be combined with explicit model or request options"
            )
        if not isinstance(continuation, bool):
            raise TypeError("continuation must be a bool")
        if not isinstance(conversation_header, bool):
            raise TypeError("conversation_header must be a bool")
        self._conversation_header = conversation_header
        self._routing_id: str | None = None
        if max_turns is not None and (
            type(max_turns) is not int or not 1 <= max_turns <= 2**53 - 1
        ):
            raise ValueError("max_turns must be a positive JavaScript-safe integer")
        self._max_turns = max_turns
        if continue_limit is not None and (
            type(continue_limit) is not int or not 0 <= continue_limit <= 2**53 - 1
        ):
            raise ValueError("continue_limit must be a non-negative JavaScript-safe integer")
        self._continue_limit = continue_limit
        self._continuation = continuation
        self._conversation_directory: tempfile.TemporaryDirectory[str] | None = None
        self._conversation_context: tuple[Path, str] | None = None
        self._conversation_id: str | None = None
        self._conversation_failed = False
        self._sampling = _normalize_sampling(sampling)
        if "thinking_token_budget" in self._sampling and provider in ("openai", "openai-codex"):
            raise ValueError("sampling.thinking_token_budget is not sent to OpenAI's own API")
        if context_limit is not None:
            if type(context_limit) is not int or not 1 <= context_limit <= 2**53 - 1:
                raise ValueError("context_limit must be a positive JavaScript-safe integer")
            if "max_tokens" in self._sampling:
                raise ValueError("context_limit and sampling.max_tokens are mutually exclusive")
        self._context_limit = context_limit
        # Pi compacts by its own settings file; a declared value is verified per run.
        self._compaction = None if compaction is None else _normalize_compaction(compaction)
        self._tokenize_timeout_ms = None
        if tokenize_timeout_s is not None:
            if context_limit is None:
                raise ValueError("tokenize_timeout_s requires context_limit")
            if (
                type(tokenize_timeout_s) not in (int, float)
                or not math.isfinite(tokenize_timeout_s)
                or tokenize_timeout_s <= 0
            ):
                raise ValueError("tokenize_timeout_s must be finite and positive")
            if (
                timeout_s is not None
                and (
                    type(timeout_s) not in (int, float)
                    or not math.isfinite(timeout_s)
                    or tokenize_timeout_s > timeout_s
                )
                or tokenize_timeout_s > (2**31 - 1) / 1000
            ):
                raise ValueError("tokenize_timeout_s must fit timeout_s and the Node timer range")
            self._tokenize_timeout_ms = math.ceil(tokenize_timeout_s * 1000)
        self._audit_directory = (
            _private_audit_root(audit_directory) if audit_directory is not None else None
        )
        if image_history_messages is not None and (
            isinstance(image_history_messages, bool)
            or not isinstance(image_history_messages, int)
            or image_history_messages < 1
        ):
            raise ValueError("image_history_messages must be a positive integer when provided")
        if image_history_slack is not None:
            if (
                isinstance(image_history_slack, bool)
                or not isinstance(image_history_slack, int)
                or not 0 <= image_history_slack <= 2**53 - 1
            ):
                raise ValueError("image_history_slack must be a non-negative integer")
            if image_history_messages is None:
                raise ValueError("image_history_slack requires image_history_messages")
        if tool_mode not in _TOOL_MODES:
            raise ValueError(f"tool_mode must be one of {list(_TOOL_MODES)}, got {tool_mode!r}")
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise TypeError("tools must be a sequence of names")
        tool_names = tuple(str(tool) for tool in tools)
        if tool_mode == "allowlist" and not tool_names:
            raise ValueError("tool_mode 'allowlist' requires at least one tool name")
        if not isinstance(experimental_public_lifecycle_continuation, bool):
            raise TypeError("experimental_public_lifecycle_continuation must be a bool")
        self._public_lifecycle_enabled = experimental_public_lifecycle_continuation
        self._public_lifecycle_context: dict[str, Any] | None = None
        servers = normalize_mcp_servers(mcp_servers)
        if self._public_lifecycle_enabled and not servers:
            raise ValueError(
                "experimental_public_lifecycle_continuation requires an Environment MCP bridge"
            )
        scoped_env = _clean_session_environment(env) if env is not None else None
        server_declaration: str | None = None
        if servers:
            remote = sorted(name for name, spec in servers.items() if "url" in spec)
            if remote:
                raise ValueError(f"the pi extension speaks stdio only; {remote} declare a url")
            if tool_mode not in _BRIDGED_TOOL_MODES:
                raise ValueError(
                    f"tool_mode {tool_mode!r} would disable or shadow the bridged tools; "
                    f"a bridged run must use one of {list(_BRIDGED_TOOL_MODES)}"
                )
            if scoped_env is None:
                scoped_env = _clean_session_environment(os.environ)
            server_declaration = json.dumps(servers, sort_keys=True)
            scoped_env[SERVERS_ENV] = server_declaration
        if image_history_messages is not None:
            if scoped_env is None:
                scoped_env = _clean_session_environment(os.environ)
            scoped_env[IMAGE_HISTORY_ENV] = str(image_history_messages)
            if image_history_slack:
                scoped_env[IMAGE_HISTORY_SLACK_ENV] = str(image_history_slack)
        if self._sampling:
            if scoped_env is None:
                scoped_env = _clean_session_environment(os.environ)
            scoped_env[SAMPLING_ENV] = json.dumps(self._sampling, sort_keys=True)
        if context_limit is not None:
            if scoped_env is None:
                scoped_env = _clean_session_environment(os.environ)
            scoped_env[CONTEXT_ENV] = str(context_limit)
        if self._tokenize_timeout_ms is not None:
            scoped_env[TOKENIZE_TIMEOUT_ENV] = str(self._tokenize_timeout_ms)
        self._settings = CliSettings(
            cli=cli,
            timeout_s=timeout_s,
            env=scoped_env,
            extra_args=extra_args,
            runner=runner,
        )
        if continuation and any(
            arg.split("=", 1)[0]
            in {
                "--session",
                "--session-dir",
                "--session-id",
                "--continue",
                "--resume",
                "--fork",
                "--no-session",
                "-c",
                "-r",
            }
            for arg in self._settings.extra_args
        ):
            raise ValueError("Pi continuation owns its session selection")
        self._bridged = bool(servers)
        self._server_declaration = server_declaration
        self._model = model
        self._provider = provider
        self._thinking = thinking
        self._isolate_discovery = isolate_discovery
        self._configured_default = configured_default
        self._image_history_messages = image_history_messages
        self._tool_mode = tool_mode
        self._tools = tool_names
        self._closed = False
        self._initial_content_path: Path | None = None

    @property
    def supports_continuation(self) -> bool:
        return self._continuation

    def argv(self, task: AgentTask) -> list[str]:
        """Build the exact command line, exposed so tests can assert isolation."""

        argv = [self._settings.cli, "-p", "--mode", "json"]
        if self._conversation_directory is None:
            argv.append("--no-session")
        else:
            directory = self._conversation_directory.name
            argv.extend(("--session-dir", directory, "--session", str(self._conversation_path())))
        argv.append("--no-approve")
        if self._isolate_discovery:
            argv.extend(("--no-skills", "--no-prompt-templates", "--no-context-files"))
        if task.system:
            argv.extend(("--system-prompt", task.system))
        if self._provider is not None:
            argv.extend(("--provider", self._provider))
        if self._model is not None:
            argv.extend(("--model", self._model))
        if self._thinking is not None:
            argv.extend(("--thinking", self._thinking))
        if self._tool_mode == "none":
            argv.append("--no-tools")
        elif self._tool_mode == "no_builtin":
            argv.append("--no-builtin-tools")
        elif self._tool_mode == "allowlist":
            argv.extend(("--tools", ",".join(self._tools)))
        if (
            self._bridged
            or self._initial_content_path is not None
            or self._image_history_messages is not None
            or self._sampling
            or self._context_limit is not None
            or self._max_turns is not None
            or self._continue_limit is not None
            or self._audit_directory is not None
            or self._exact_system_prompt(task)
        ):
            # Keep robot runs deterministic: explicit extensions still load
            # with this flag, while user/project auto-discovery is disabled.
            argv.extend(("--no-extensions", "-e", str(EXTENSION_PATH)))
        else:
            if self._isolate_discovery:
                argv.append("--no-extensions")
            if active_model_call_clock() is not None:
                # Only the timing report needs the extension; keep discovery as configured.
                argv.extend(("-e", str(EXTENSION_PATH)))
        argv.extend(self._settings.extra_args)
        return argv

    def _exact_system_prompt(self, task: AgentTask) -> bool:
        return bool(
            task.system and self._isolate_discovery and self._tool_mode in ("none", "no_builtin")
        )

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("PiSession is closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        if not self._continuation:
            return self._run_once(task, workspace=workspace, cancel=cancel)
        if self._conversation_failed:
            raise RuntimeError("cannot resume a failed Pi conversation")

        resolved_workspace = workspace.resolve()
        resumed = self._conversation_id is not None
        try:
            if resumed:
                if self._conversation_context != (resolved_workspace, task.system):
                    raise RuntimeError(
                        "Pi continuation requires the original workspace and system prompt"
                    )
                if self._saved_conversation_id(resolved_workspace) != self._conversation_id:
                    raise RuntimeError("saved Pi conversation identity changed")
            else:
                self._conversation_directory = tempfile.TemporaryDirectory(
                    prefix="alphaapollo-pi-conversation-"
                )
                self._conversation_context = (resolved_workspace, task.system)
            outcome = self._run_once(task, workspace=workspace, cancel=cancel)
            if outcome.termination_reason not in {"final", "truncated"}:
                raise RuntimeError(
                    f"Pi conversation round failed ({outcome.termination_reason}, "
                    f"run {outcome.provider_metadata['pi_run_id']})"
                )
            identity = self._saved_conversation_id(resolved_workspace)
            if outcome.provider_metadata.get("session_id") != identity or (
                resumed and identity != self._conversation_id
            ):
                raise RuntimeError("Pi returned a different conversation than expected")
            self._conversation_id = identity
            return replace(
                outcome,
                provider_metadata={
                    **outcome.provider_metadata,
                    "conversation_continued": resumed,
                },
            )
        except BaseException:
            self._conversation_failed = True
            raise

    def _conversation_path(self) -> Path:
        assert self._conversation_directory is not None
        return Path(self._conversation_directory.name) / "conversation.jsonl"

    def _saved_conversation_id(self, workspace: Path) -> str:
        path = self._conversation_path()
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("conversation file is not regular")
                header = json.loads(stream.readline(64 * 1024))
        except (OSError, ValueError) as exc:
            raise RuntimeError("Pi continuation requires an intact saved conversation") from exc
        if (
            not isinstance(header, dict)
            or header.get("type") != "session"
            or header.get("cwd") != str(workspace)
            or not isinstance(header.get("id"), str)
            or not header["id"]
        ):
            raise RuntimeError("saved Pi conversation header does not match the workspace")
        return header["id"]

    def _run_once(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None,
    ) -> ExternalRunOutcome:
        # A session object can run several tasks. Bind routing to this CLI
        # invocation, keeping one ID through its provider retries/compaction.
        run_id = secrets.token_hex(16)
        run_env = (
            dict(self._settings.env)
            if self._settings.env is not None
            else _clean_session_environment(os.environ)
        )
        run_env[RUN_ID_ENV] = run_id
        routing_id = run_id
        if self._continuation:
            # Rounds of one continued conversation resend the same prefix: keep
            # their routing ID so they reach the replica that already cached it.
            routing_id = self._routing_id = self._routing_id or run_id
        if self._conversation_header:
            run_env[CONVERSATION_ID_ENV] = routing_id
        compaction = pi_compaction_settings(run_env)
        if self._compaction is not None and compaction != self._compaction:
            raise RuntimeError(
                f"Pi compaction settings {compaction} differ from the declared {self._compaction}"
            )
        if self._max_turns is not None:
            run_env[_TURN_LIMIT_ENV] = str(self._max_turns)
        if self._continue_limit is not None:
            # Declared in the recipe: overrides any value in the caller's environment.
            run_env[CONTINUE_LIMIT_ENV] = str(self._continue_limit)
        if self._public_lifecycle_enabled:
            lifecycle = self._public_lifecycle_context
            self._public_lifecycle_context = None
            if lifecycle is None:
                raise ValueError(
                    "public lifecycle continuation requires a prepared public Environment receipt "
                    "and original deadline"
                )
            run_env[_PUBLIC_LIFECYCLE_ENV] = json.dumps(lifecycle)
        if self._exact_system_prompt(task):
            run_env[EXACT_SYSTEM_ENV] = task.system
        settings = replace(self._settings, env=run_env)
        audit = None
        if self._audit_directory is not None:
            root = _private_audit_root(self._audit_directory)
            audit = Path(tempfile.mkdtemp(prefix="pi-", dir=root))
            descriptor = os.open(
                audit / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            os.close(descriptor)
            with (audit / "task.json").open("x", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(
                    {
                        "task_id": task.task_id,
                        "system": task.system,
                        "prompt": task.prompt,
                        "pi_run_id": run_id,
                    },
                    stream,
                )
            run_env = (
                dict(settings.env)
                if settings.env is not None
                else _clean_session_environment(os.environ)
            )
            run_env[AUDIT_ENV] = str(audit / "events.jsonl")
            settings = replace(settings, env=run_env)
        if active_model_call_clock() is not None:
            # A budget owner excludes model-call time; the CLI runner forwards
            # the extension's markers to that clock while Pi runs.
            run_env = (
                dict(settings.env)
                if settings.env is not None
                else _clean_session_environment(os.environ)
            )
            run_env[MODEL_CALLS_ENV] = "1"
            settings = replace(settings, env=run_env)
        initial_content_path = self._initial_content_path
        if initial_content_path is not None:
            if initial_content_path.parent.resolve() != workspace.resolve():
                raise RuntimeError("initial observation sidecar does not belong to this workspace")
            run_env = (
                dict(settings.env)
                if settings.env is not None
                else _clean_session_environment(os.environ)
            )
            run_env.pop(SERVERS_ENV, None)
            run_env.pop(INITIAL_CONTENT_ENV, None)
            if self._server_declaration is not None:
                run_env[SERVERS_ENV] = self._server_declaration
            run_env[INITIAL_CONTENT_ENV] = str(initial_content_path)
            settings = replace(settings, env=run_env)
        try:
            run = run_cli(
                self.argv(task),
                prompt=task.prompt,
                workspace=workspace,
                settings=settings,
                cancel=cancel,
            )
        except BaseException:
            if initial_content_path is not None:
                initial_content_path.unlink(missing_ok=True)
                self._initial_content_path = None
            raise
        if audit is not None:
            # Keep the complete native stream before projection removes pixels
            # and run_cli output is released. Incremental extension events survive
            # even if an outer process deadline prevents this final capture.
            for name, content in (
                ("native-session.jsonl", run.stdout),
                ("native-session.stderr", run.stderr),
            ):
                with (audit / name).open("x", encoding="utf-8") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    stream.write(content)
            with (audit / "process.json").open("x", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(
                    {
                        "returncode": run.returncode,
                        "timed_out": run.timed_out,
                        "cancelled": run.cancelled,
                        "cleanup_incomplete": run.cleanup_incomplete,
                    },
                    stream,
                )
        consumed_initial_content: bool | None = None
        if initial_content_path is not None:
            consumed_initial_content = not os.path.lexists(initial_content_path)
            initial_content_path.unlink(missing_ok=True)
            self._initial_content_path = None
        if consumed_initial_content is False and (
            run.cancelled or run.timed_out or run.returncode != 0
        ):
            if run.cancelled:
                process_failure = "pi process was cancelled"
            elif run.timed_out:
                process_failure = "pi process timed out"
            else:
                process_failure = f"pi process exited with code {run.returncode}"
            stderr = run.stderr[-_STARTUP_STDERR_LIMIT:].strip()
            detail = f": {stderr}" if stderr else ""
            raise RuntimeError(
                f"{process_failure} before the extension consumed the initial "
                f"multimodal observation{detail}"
            )
        outcome = parse_mode_json(run.stdout)
        outcome = replace(
            outcome, provider_metadata={**outcome.provider_metadata, "pi_run_id": run_id}
        )
        if self._conversation_header:
            # ``requests`` counts the model requests the extension acknowledged
            # sending the header with; 0 means none carried it.
            outcome = replace(
                outcome,
                provider_metadata={
                    **outcome.provider_metadata,
                    "conversation_header": {
                        "name": CONVERSATION_HEADER,
                        "id": routing_id,
                        "requests": sum(
                            line.startswith(_CONVERSATION_HEADER_PREFIX)
                            for line in run.stderr.splitlines()
                        ),
                    },
                },
            )
        if audit is not None:
            if not (audit / "events.jsonl").stat().st_size and not (
                run.timed_out or run.cancelled or run.returncode != 0
            ):
                raise RuntimeError("pi extension did not acknowledge audit_directory")
            files = {}
            for path in audit.iterdir():
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                files[path.name] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
            outcome = replace(
                outcome,
                provider_metadata={
                    **outcome.provider_metadata,
                    "audit_directory": str(audit),
                    "audit_files": files,
                },
            )
        budgets = []
        for line in run.stderr.splitlines():
            if (
                line.startswith(_SAMPLING_FAILURE_PREFIX)
                and (self._context_limit is not None or self._audit_directory is not None)
                and not (run.timed_out or run.cancelled)
            ):
                raise _request_options_failure(
                    line.removeprefix(_SAMPLING_FAILURE_PREFIX),
                    context_limit=self._context_limit,
                    compaction=self._compaction,
                )
            if line.startswith(_CONTEXT_BUDGET_PREFIX):
                budget = json.loads(line.removeprefix(_CONTEXT_BUDGET_PREFIX))
                if (
                    not isinstance(budget, dict)
                    or self._context_limit is None
                    or budget.get("context_limit") != self._context_limit
                    or type(budget.get("prompt_tokens")) is not int
                    or not 1 <= budget["prompt_tokens"] < self._context_limit
                    or type(budget.get("max_tokens")) is not int
                    or not 1
                    <= budget["max_tokens"]
                    <= self._context_limit - budget["prompt_tokens"]
                    or budget.get("kind") not in {"generation", "compaction"}
                    or budget["kind"] == "generation"
                    and budget["max_tokens"] != self._context_limit - budget["prompt_tokens"]
                    or self._tokenize_timeout_ms is not None
                    and (
                        type(budget.get("tokenize_timeout_ms")) is not int
                        or budget["tokenize_timeout_ms"] != self._tokenize_timeout_ms
                        or type(budget.get("tokenize_elapsed_ms")) is not int
                        or budget["tokenize_elapsed_ms"] < 0
                    )
                ):
                    raise RuntimeError(
                        "pi context budget acknowledgement does not match configuration"
                    )
                budgets.append(budget)
        if self._context_limit is not None:
            if not budgets and not (run.timed_out or run.cancelled):
                raise RuntimeError("pi extension did not acknowledge context_limit")
            # Requests whose prompt was estimated because /tokenize kept failing
            # (each budget says so); recorded only when there were any.
            fallbacks = sum(1 for budget in budgets if budget.get("tokenize_fallback") is True)
            outcome = replace(
                outcome,
                provider_metadata={
                    **outcome.provider_metadata,
                    "context_limit": self._context_limit,
                    "context_budgets": budgets,
                    **({"context_tokenize_fallbacks": fallbacks} if fallbacks else {}),
                },
            )
        compaction_requests = []
        compaction_retries = []
        compaction_failure = None
        for line in run.stderr.splitlines():
            if line.startswith(_COMPACTION_USAGE_PREFIX):
                compaction_requests.append(json.loads(line.removeprefix(_COMPACTION_USAGE_PREFIX)))
            elif line.startswith(_COMPACTION_RETRY_PREFIX):
                compaction_retries.append(json.loads(line.removeprefix(_COMPACTION_RETRY_PREFIX)))
            elif line.startswith(_COMPACTION_FAILURE_PREFIX):
                compaction_failure = line.removeprefix(_COMPACTION_FAILURE_PREFIX)
        if compaction_requests or compaction_failure:
            outcome = replace(
                outcome,
                usage=_aggregate_usage(
                    [
                        *outcome.provider_metadata.get("usage_by_message", ()),
                        *(request.get("usage") for request in compaction_requests),
                    ]
                ),
                termination_reason="external_error"
                if compaction_failure
                else outcome.termination_reason,
                provider_metadata={
                    **outcome.provider_metadata,
                    "compaction_requests": compaction_requests,
                    **({"compaction_retries": compaction_retries} if compaction_retries else {}),
                    **({"compaction_error": compaction_failure} if compaction_failure else {}),
                },
            )
        if (
            outcome.termination_reason == "external_error"
            and outcome.provider_metadata.get("assistant_stop_reason") == "error"
            and "aborted" in str(outcome.provider_metadata.get("provider_error", "")).lower()
            and any(line.startswith(_IDLE_LIMIT_PREFIX) for line in run.stderr.splitlines())
            and not (run.timed_out or run.cancelled)
        ):
            # The harness stopped an agent that kept calling tools without acting. That
            # is the agent's own outcome, not a provider fault: end it like a final reply.
            outcome = replace(
                outcome,
                termination_reason="final",
                provider_metadata={**outcome.provider_metadata, "harness_stop": "idle_limit"},
            )

        outcome = replace(
            outcome,
            provider_metadata={**outcome.provider_metadata, "compaction_settings": compaction},
        )
        if self._sampling:
            applied = 0
            for line in run.stderr.splitlines():
                if line.startswith(_SAMPLING_FAILURE_PREFIX):
                    raise RuntimeError(
                        "pi sampling failed: " + line.removeprefix(_SAMPLING_FAILURE_PREFIX)
                    )
                if line.startswith(_SAMPLING_APPLIED_PREFIX):
                    if json.loads(line.removeprefix(_SAMPLING_APPLIED_PREFIX)) != self._sampling:
                        raise RuntimeError(
                            "pi sampling acknowledgement does not match configuration"
                        )
                    applied += 1
            # Interruption can stop Pi before its first request reaches the extension.
            if not applied and not (run.timed_out or run.cancelled):
                raise RuntimeError("pi extension did not acknowledge explicit sampling")
            if any(
                error.get("event") == "before_provider_request"
                for error in outcome.provider_metadata.get("extension_errors", ())
            ):
                raise RuntimeError("pi provider request extension failed with explicit sampling")
            outcome = replace(
                outcome,
                provider_metadata={
                    **outcome.provider_metadata,
                    "sampling": dict(self._sampling),
                    "sampling_applied_requests": applied,
                },
            )
        if self._configured_default:
            outcome = _verify_configured_default_identity(outcome)
        image_isolation_failure = _image_isolation_failure_reason(
            outcome.provider_metadata
        ) or _image_isolation_stderr_reason(run.stderr)
        if image_isolation_failure is not None:
            raise RuntimeError("pi extension image isolation failed: " + image_isolation_failure)
        if initial_content_path is not None and _initial_observation_extension_failed(
            outcome.provider_metadata
        ):
            extension_error = outcome.provider_metadata.get("extension_error")
            detail = (
                f": {extension_error.strip()}"
                if isinstance(extension_error, str) and extension_error.strip()
                else ""
            )
            raise RuntimeError(
                f"pi extension failed while attaching the initial multimodal observation{detail}"
            )
        if consumed_initial_content is False:
            raise RuntimeError("pi extension did not consume the initial multimodal observation")
        # Parsed tool events have already replaced inline pixels with bounded
        # placeholders. Do not retain the original JSONL-sized image copies
        # through outcome finalization.
        run = replace(run, stdout="")
        finalized = finalize_outcome(outcome, run, timeout_s=self._settings.timeout_s)
        if self._max_turns is None or run.timed_out or run.cancelled or run.returncode != 0:
            return finalized

        budgets = [
            json.loads(line.removeprefix(_TURN_BUDGET_PREFIX))
            for line in run.stderr.splitlines()
            if line.startswith(_TURN_BUDGET_PREFIX)
        ]
        if not budgets:
            raise RuntimeError("Pi extension did not acknowledge max_turns")
        (budget,) = budgets
        if (
            not isinstance(budget, dict)
            or budget.get("max_turns") != self._max_turns
            or type(budget.get("turns")) is not int
            or not 0 <= budget["turns"] <= self._max_turns
            or type(budget.get("stopped")) is not bool
            or (budget["stopped"] and budget["turns"] != self._max_turns)
        ):
            raise RuntimeError("Pi extension reported an invalid turn budget")
        metadata = {**finalized.provider_metadata, "turn_budget": budget}
        # Pi may emit one zero-usage assistant error when the last tool turn
        # aborts the pending follow-up before its provider request is sent.
        budget_abort = metadata.get("provider_error") == "This operation was aborted"
        stopped = (
            budget["stopped"]
            and not run.cleanup_incomplete
            and not metadata.get("extension_errors")
            and (finalized.termination_reason == "final" or budget_abort)
        )
        if stopped and budget_abort:
            metadata["turn_budget_abort"] = metadata.pop("provider_error")
        return replace(
            finalized,
            termination_reason="truncated" if stopped else finalized.termination_reason,
            provider_metadata=metadata,
        )

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
        environment_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Stage rich Environment input for the extension's first-turn hook."""

        if self._closed:
            raise RuntimeError("PiSession is closed")
        if self._initial_content_path is not None:
            raise RuntimeError("PiSession already has a pending initial observation")
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(workspace, Path):
            raise TypeError("workspace must be a Path")

        blocks = (
            [{"type": "text", "text": observation}]
            if isinstance(observation, str)
            else list(mcp_content_blocks(observation))
        )
        if self._public_lifecycle_enabled:
            metadata = environment_metadata or {}
            if metadata.get("exclude_model_time") is True:
                raise ValueError(
                    "public lifecycle continuation requires wall time including model calls"
                )
            deadline = metadata.get("deadline_monotonic")
            if type(deadline) not in (int, float) or not math.isfinite(deadline):
                raise ValueError(
                    "public lifecycle continuation requires the original wall-time deadline"
                )
            receipt = metadata.get("public_lifecycle_receipt")
            if not isinstance(receipt, Mapping):
                raise ValueError(
                    "public lifecycle continuation requires a public Environment lifecycle receipt"
                )
            # Python and the Pi process share Unix time, not a monotonic clock origin.
            self._public_lifecycle_context = {
                "deadline_unix_s": time.time() + (deadline - time.monotonic()),
                "receipt": dict(receipt),
            }
        initial_prompt = prompt
        if blocks[0]["type"] == "text" and blocks[0]["text"].strip():
            initial_prompt = blocks.pop(0)["text"]
        if not blocks:
            return initial_prompt

        if (
            self._bridged
            and self._tool_mode == "no_builtin"
            and any(block["type"] == "image" for block in blocks)
        ):
            initial_prompt += (
                "\n\nObservation images are attached directly to the model input. "
                "Subsequent observation images arrive in tool results. "
                "Artifact references are identifiers, not local image filenames. "
                "Use the supplied image content; do not search the host filesystem "
                "for these observation images or run recursive searches from / "
                "or shared mount roots. "
                "If an image is unavailable, report the missing observation instead "
                "of searching for a replacement or inventing visual evidence."
            )

        document = _initial_content_document(blocks)
        resolved_workspace = workspace.resolve()
        resolved_workspace.mkdir(parents=True, exist_ok=True)
        path = resolved_workspace / f".alphaapollo-initial-content-{secrets.token_hex(12)}.json"
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(descriptor, "wb") as sidecar:
                sidecar.write(document)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self._initial_content_path = path
        return initial_prompt

    def close(self) -> None:
        if self._initial_content_path is not None:
            self._initial_content_path.unlink(missing_ok=True)
            self._initial_content_path = None
        if self._conversation_directory is not None:
            self._conversation_directory.cleanup()
            self._conversation_directory = None
        self._closed = True


class CodexViaPiSession(PiSession):
    """Run an OpenAI Codex provider through pi's exclusive tool loop.

    Native ``codex exec`` still exposes Codex-owned execution tools.  pi can
    select the same ``openai-codex`` provider while ``--no-builtin-tools``
    leaves only the AlphaApollo extension visible, so Environment-backed runs
    use this explicit adapter instead of claiming the native CLI is bounded.
    """

    def __init__(self, *, provider: str = "openai-codex", **options: Any) -> None:
        if provider != "openai-codex":
            raise ValueError("CodexViaPiSession provider is fixed to 'openai-codex'")
        super().__init__(provider=provider, **options)

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        outcome = super().run(task, workspace=workspace, cancel=cancel)
        return ExternalRunOutcome(
            final_text=outcome.final_text,
            events=outcome.events,
            termination_reason=outcome.termination_reason,
            usage=outcome.usage,
            provider_metadata={
                **outcome.provider_metadata,
                "agent": "codex_via_pi",
                "runner": "pi",
            },
        )


def parse_mode_json(stdout: str) -> ExternalRunOutcome:
    """Normalize a ``pi --mode json`` stream into one outcome.

    Assistant content comes from the authoritative ``message_end`` record rather
    than by re-assembling ``message_update`` deltas, and tool activity comes from
    the ``tool_execution_*`` events, which carry the call id on both halves.

    pi announces one call twice -- as a ``toolCall`` block inside the assistant
    message and again as ``tool_execution_start`` -- so calls are de-duplicated
    by id, first announcement wins. Without that, every tool-using run would
    report twice the tool calls it made.
    """

    if not isinstance(stdout, str):
        raise TypeError("stdout must be a string")

    events: list[ExternalEvent] = []
    metadata: dict[str, Any] = {"agent": "pi"}
    extension_errors: list[dict[str, Any]] = []
    unhandled: list[str] = []
    usage_by_message: list[Any] = []
    seen_call_ids: set[str] = set()
    final_text = ""
    settled = False
    stop_sequence: list[tuple[str, bool]] = []
    attempted_retry_or_compaction = False
    assistant_identities: list[tuple[str, str]] = []
    identity_errors: list[str] = []
    last_assistant_stop_reason: str | None = None
    last_provider_error: str | None = None
    image_isolation_errors: list[dict[str, Any]] = []
    compactions: list[dict[str, Any]] = []

    for number, line in _numbered_json_lines(stdout):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"pi json line {number} is not valid JSON: {exc}") from exc
        if not isinstance(record, Mapping):
            raise ValueError(f"pi json line {number} is not a JSON object")

        record_type = record.get("type")
        if record_type == "session":
            metadata.update(session_id=record.get("id"), session_version=record.get("version"))
        elif record_type == "message_end":
            message = record.get("message")
            # `user` and `toolResult` roles repeat input we already have; only the
            # assistant record describes what the agent produced.
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                stop_reason = message.get("stopReason")
                blocks = message.get("content")
                stop_sequence.append(
                    (
                        "assistant",
                        stop_reason == "stop"
                        and message.get("rawStopReason") == "stop"
                        and not message.get("errorMessage")
                        and isinstance(blocks, list)
                        and bool(blocks)
                        and all(
                            isinstance(block, Mapping) and block.get("type") == "thinking"
                            for block in blocks
                        ),
                    )
                )
                last_assistant_stop_reason = (
                    stop_reason.strip()
                    if isinstance(stop_reason, str) and stop_reason.strip()
                    else None
                )
                if last_assistant_stop_reason == "error":
                    # Pi can exit zero after a provider rejection. Do not retain
                    # text from the preceding tool-using turn as a final answer.
                    final_text = ""
                    error_message = message.get("errorMessage")
                    last_provider_error = (
                        error_message.strip()[:_PROVIDER_ERROR_LIMIT]
                        if isinstance(error_message, str) and error_message.strip()
                        else "Pi assistant stopped with an unspecified provider error"
                    )
                else:
                    # Every assistant turn is projected, but only a turn that
                    # actually produced text replaces the answer. A closing turn
                    # that holds nothing but a `finish` call must not erase the
                    # rationale the agent gave in an earlier turn.
                    text = _project_assistant(message, events, seen_call_ids)
                    if text or last_assistant_stop_reason == "length":
                        final_text = text
                    last_provider_error = None
                usage_by_message.append(message.get("usage"))
                provider = message.get("provider")
                model = message.get("model")
                if (
                    not isinstance(provider, str)
                    or not provider.strip()
                    or not isinstance(model, str)
                    or not model.strip()
                ):
                    identity_errors.append(
                        f"assistant message_end at JSONL line {number} omitted provider/model"
                    )
                else:
                    identity = (provider.strip(), model.strip())
                    assistant_identities.append(identity)
                    if assistant_identities[0] != identity:
                        identity_errors.append(
                            "assistant message_end provider/model changed within the session"
                        )
        elif record_type == "tool_execution_start":
            event = _tool_call_event(record)
            assert event.tool_call is not None  # guaranteed by ExternalEvent
            if event.tool_call.id not in seen_call_ids:
                seen_call_ids.add(event.tool_call.id)
                events.append(event)
        elif record_type == "tool_execution_end":
            events.append(_tool_result_event(record))
            image_isolation_error = _image_isolation_error(record, jsonl_line=number)
            if image_isolation_error is not None:
                image_isolation_errors.append(image_isolation_error)
        elif record_type == "compaction_end":
            compactions.append(dict(record))
        elif record_type in {"compaction_start", "auto_retry_start", "auto_retry_end"}:
            attempted_retry_or_compaction = True
        elif record_type == "agent_end":
            stop_sequence.append(("agent_end", record.get("willRetry") is False))
        elif record_type in {
            "agent_start",
            "turn_start",
            "turn_end",
            "message_start",
            "message_update",
            "tool_execution_update",
            "queue_update",
        }:
            continue
        elif record_type == "agent_settled":
            settled = True
            stop_sequence.append(("agent_settled", record.get("aborted") is False))
        elif record_type == "extension_error":
            metadata["extension_error"] = str(record.get("message") or record.get("error") or "")
            extension_errors.append(dict(record))
        else:
            unhandled.append(str(record_type))

    usage = _aggregate_usage(usage_by_message)
    if usage_by_message:
        # Keep the original counts so journals and reducers can audit every paid
        # message, including missing fields that an aggregate cannot explain.
        metadata["usage_by_message"] = usage_by_message
    has_content = any(event.kind in {"message", "tool_call"} for event in events)
    if not settled:
        metadata["missing_agent_settled"] = True
    if unhandled:
        metadata["unhandled_event_types"] = sorted(set(unhandled))
    if extension_errors:
        metadata["extension_errors"] = extension_errors
    if compactions:
        metadata["compactions"] = compactions
    if image_isolation_errors:
        metadata["image_isolation_errors"] = image_isolation_errors
    if assistant_identities:
        metadata["provider"], metadata["model"] = assistant_identities[0]
        metadata["assistant_message_end_count"] = len(assistant_identities)
    if identity_errors:
        metadata["identity_error"] = "; ".join(dict.fromkeys(identity_errors))
        metadata["identity_consistent"] = False
    elif assistant_identities:
        metadata["identity_consistent"] = True
    if last_assistant_stop_reason is not None:
        metadata["assistant_stop_reason"] = last_assistant_stop_reason
    if last_provider_error is not None:
        metadata["provider_error"] = last_provider_error
    length_limited = settled and last_assistant_stop_reason == "length"
    if length_limited and not (extension_errors or image_isolation_errors):
        if not has_content:
            metadata["empty_response"] = True
        return ExternalRunOutcome(
            final_text=final_text,
            events=tuple(events),
            termination_reason="truncated",
            usage=usage,
            provider_metadata=metadata,
        )
    if not has_content:
        # pi exits zero on provider rejection with an empty assistant message;
        # reporting that as a successful empty answer would hide the failure.
        metadata["empty_response"] = True
        output_tokens = usage.get("output")
        if (
            stop_sequence == [("assistant", True), ("agent_end", True), ("agent_settled", True)]
            and not attempted_retry_or_compaction
            and not (compactions or extension_errors or identity_errors or unhandled)
            and events
            and all(event.kind == "reasoning" and event.content.strip() for event in events)
            and type(output_tokens) is int
            and output_tokens > 0
        ):
            # A workflow may use a separately verified file as its submission.
            metadata["settled_reasoning_only"] = True
        return ExternalRunOutcome(
            final_text=final_text,
            events=tuple(events),
            termination_reason="external_error",
            usage=usage,
            provider_metadata=metadata,
        )
    return ExternalRunOutcome(
        final_text=final_text,
        events=tuple(events),
        termination_reason=(
            "final"
            if settled
            and last_assistant_stop_reason != "error"
            and not image_isolation_errors
            and not (length_limited and extension_errors)
            else "external_error"
        ),
        usage=usage,
        provider_metadata=metadata,
    )


def _verify_configured_default_identity(outcome: ExternalRunOutcome) -> ExternalRunOutcome:
    """Reject a configured-default stream that does not prove one non-Codex identity."""

    metadata = dict(outcome.provider_metadata)
    errors: list[str] = []
    parser_error = metadata.get("identity_error")
    if isinstance(parser_error, str) and parser_error:
        errors.append(parser_error)
    provider = metadata.get("provider")
    model = metadata.get("model")
    if not (isinstance(provider, str) and provider and isinstance(model, str) and model):
        errors.append("Pi reported no provider/model identity")
    if provider == "openai-codex":
        errors.append("Pi reported forbidden provider 'openai-codex'")

    # The JSONL proves what actually ran, not that Pi's mutable host default is
    # cryptographically tied to a requested model. Keep that distinction visible.
    metadata["identity_verified"] = False
    if errors:
        metadata["identity_error"] = "; ".join(dict.fromkeys(errors))
    return ExternalRunOutcome(
        final_text=outcome.final_text,
        events=outcome.events,
        termination_reason="external_error" if errors else outcome.termination_reason,
        usage=outcome.usage,
        provider_metadata=metadata,
    )


def _numbered_json_lines(value: str) -> Iterator[tuple[int, str]]:
    """Yield one line at a time without materializing a second full-size list."""

    start = 0
    number = 1
    while start < len(value):
        end = value.find("\n", start)
        if end < 0:
            line = value[start:]
            start = len(value)
        else:
            line = value[start:end]
            start = end + 1
        yield number, line.removesuffix("\r")
        number += 1


def _initial_observation_extension_failed(metadata: Mapping[str, Any]) -> bool:
    records = metadata.get("extension_errors")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        return False

    expected_path = os.path.normcase(str(EXTENSION_PATH.resolve()))
    for record in records:
        if not isinstance(record, Mapping) or record.get("event") != "before_agent_start":
            continue
        extension_path = record.get("extensionPath")
        if not isinstance(extension_path, str) or not extension_path:
            continue
        try:
            actual_path = os.path.normcase(str(Path(extension_path).resolve()))
        except (OSError, RuntimeError, ValueError):
            continue
        if actual_path == expected_path:
            return True
    return False


def _image_isolation_error(record: Mapping[str, Any], *, jsonl_line: int) -> dict[str, Any] | None:
    """Extract the bundled extension's fail-closed marker from its canonical event."""

    result = record.get("result")
    if not isinstance(result, Mapping):
        return None
    details = result.get("details")
    if not isinstance(details, Mapping) or _IMAGE_ISOLATION_ERROR_DETAILS_KEY not in details:
        return None
    raw_reason = details[_IMAGE_ISOLATION_ERROR_DETAILS_KEY]
    reason = raw_reason.strip() if isinstance(raw_reason, str) else ""
    if not reason:
        reason = "invalid_image_isolation_error_marker"
    return {
        "jsonl_line": jsonl_line,
        "tool_call_id": str(record.get("toolCallId") or ""),
        "tool_name": str(record.get("toolName") or ""),
        "reason": reason,
    }


def _image_isolation_failure_reason(metadata: Mapping[str, Any]) -> str | None:
    records = metadata.get("image_isolation_errors")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes, bytearray)):
        return None
    for record in records:
        if not isinstance(record, Mapping):
            return "invalid_image_isolation_error_marker"
        reason = record.get("reason")
        if isinstance(reason, str) and reason:
            return reason
        return "invalid_image_isolation_error_marker"
    return None


def _image_isolation_stderr_reason(stderr: str) -> str | None:
    for line in stderr.splitlines():
        if not line.startswith(_IMAGE_ISOLATION_STDERR_PREFIX):
            continue
        reason = line.removeprefix(_IMAGE_ISOLATION_STDERR_PREFIX).strip()
        return reason or "invalid_image_isolation_error_marker"
    return None


def _initial_content_document(blocks: Sequence[Mapping[str, Any]]) -> bytes:
    """Encode one bounded sidecar without first duplicating the whole JSON string."""

    document = bytearray()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
    envelope = {"version": _INITIAL_CONTENT_VERSION, "content": blocks}
    for chunk in encoder.iterencode(envelope):
        encoded = chunk.encode("utf-8")
        if len(document) + len(encoded) > _MAX_INITIAL_CONTENT_BYTES:
            raise ValueError("initial multimodal observation exceeds the size limit")
        document.extend(encoded)
    return bytes(document)


def _aggregate_usage(usages: Sequence[Any], *, costs: bool = False) -> dict[str, Any]:
    """Sum Pi's per-message counts; unavailable contributors remain explicit."""

    records = [usage if isinstance(usage, Mapping) else {} for usage in usages]
    totals: dict[str, Any] = {}
    for key in sorted({key for record in records for key in record}):
        values = [record.get(key) for record in records]
        if key == "cost" and not costs:
            totals[key] = _aggregate_usage(values, costs=True)
            continue
        valid = all(
            isinstance(value, (int, float) if costs else int)
            and not isinstance(value, bool)
            and value >= 0
            and (not isinstance(value, float) or math.isfinite(value))
            for value in values
        )
        totals[key] = sum(values) if valid else None
    return totals


def _project_assistant(
    message: Mapping[str, Any], events: list[ExternalEvent], seen_call_ids: set[str]
) -> str:
    content = message.get("content")
    if isinstance(content, str):
        if content:
            events.append(ExternalEvent(kind="message", content=content, raw=message))
        return content
    if not isinstance(content, Sequence):
        return ""
    text = ""
    for block in content:
        if not isinstance(block, Mapping):
            continue
        block_type = str(block.get("type") or "")
        if block_type == "text":
            value = str(block.get("text") or "")
            if value:
                events.append(ExternalEvent(kind="message", content=value, raw=block))
                text = value
        elif block_type == "thinking":
            value = str(block.get("thinking") or block.get("text") or "")
            if value:
                events.append(ExternalEvent(kind="reasoning", content=value, raw=block))
        elif block_type in {"toolCall", "tool_call"}:
            call_id = str(block.get("id") or "").strip() or "call"
            if call_id in seen_call_ids:
                continue
            seen_call_ids.add(call_id)
            events.append(
                ExternalEvent(
                    kind="tool_call",
                    tool_call=ToolCall(
                        id=call_id,
                        name=str(block.get("name") or "").strip() or "tool",
                        arguments=encode_arguments(block.get("arguments", block.get("input", {}))),
                    ),
                    raw=block,
                )
            )
    return text


def _tool_call_event(record: Mapping[str, Any]) -> ExternalEvent:
    return ExternalEvent(
        kind="tool_call",
        tool_call=ToolCall(
            id=str(record.get("toolCallId") or "").strip() or "call",
            name=str(record.get("toolName") or "").strip() or "tool",
            arguments=encode_arguments(record.get("args", {})),
        ),
        raw=record,
    )


def _tool_result_event(record: Mapping[str, Any]) -> ExternalEvent:
    result = record.get("result")
    content = result.get("content") if isinstance(result, Mapping) else result
    recorded_content = _without_inline_image_data(content)
    recorded_raw = dict(record)
    if isinstance(result, Mapping) and "content" in result:
        recorded_raw["result"] = {**dict(result), "content": recorded_content}
    elif not isinstance(result, Mapping) and "result" in record:
        recorded_raw["result"] = recorded_content
    call_id = str(record.get("toolCallId") or "").strip() or None
    tool_id = str(record.get("toolName") or "").strip() or None
    return ExternalEvent(
        kind="tool_result",
        content=flatten_content_blocks(recorded_content),
        call_id=call_id,
        tool_id=tool_id,
        failed=bool(record.get("isError")),
        raw=recorded_raw,
    )


def _without_inline_image_data(content: Any) -> Any:
    """Keep Pi event diagnostics without copying base64 pixels into trajectories."""

    if isinstance(content, Mapping) and content.get("type") == "image":
        return _image_event_placeholder(content)
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        return [
            (
                _image_event_placeholder(block)
                if isinstance(block, Mapping) and block.get("type") == "image"
                else block
            )
            for block in content
        ]
    return content


def _image_event_placeholder(block: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {"type": "image", "dataOmitted": True}
    mime_type = block.get("mimeType")
    if isinstance(mime_type, str):
        summary["mimeType"] = mime_type
    data = block.get("data")
    if isinstance(data, str):
        summary["base64Chars"] = len(data)
    return summary
