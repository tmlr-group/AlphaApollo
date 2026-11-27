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

"""Session option validation, child environment assembly, and Pi CLI argv building."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.external.agents._pi.config import (
    _BRIDGED_TOOL_MODES,
    _PUBLIC_LIFECYCLE_ENV,
    _TOOL_MODES,
    _TURN_LIMIT_ENV,
    CONTEXT_ENV,
    CONTINUE_LIMIT_ENV,
    CONVERSATION_ID_ENV,
    EXACT_SYSTEM_ENV,
    EXTENSION_PATH,
    IMAGE_HISTORY_ENV,
    IMAGE_HISTORY_SLACK_ENV,
    INITIAL_CONTENT_ENV,
    MODEL_CALLS_ENV,
    RUN_ID_ENV,
    SAMPLING_ENV,
    SERVERS_ENV,
    TOKENIZE_TIMEOUT_ENV,
    _clean_session_environment,
    _normalize_compaction,
    _normalize_sampling,
    _private_audit_root,
    pi_compaction_settings,
)
from alphaapollo.reasoning.agents.external.bridge.mcp_config import normalize_mcp_servers
from alphaapollo.reasoning.agents.external.cli import CliSettings
from alphaapollo.reasoning.model_call_clock import active_model_call_clock

_CONTINUATION_FORBIDDEN_ARGS = frozenset(
    {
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
)


@dataclass(frozen=True, slots=True)
class ValidatedSessionOptions:
    """Normalized PiSession configuration ready to bind into a session instance."""

    settings: CliSettings
    sampling: dict[str, int | float | bool]
    context_limit: int | None
    compaction: dict[str, Any] | None
    tokenize_timeout_ms: int | None
    audit_directory: Path | None
    bridged: bool
    server_declaration: str | None
    tool_names: tuple[str, ...]


def validate_session_options(
    *,
    cli: str,
    model: str | None,
    provider: str | None,
    thinking: str | None,
    timeout_s: float | None,
    tool_mode: str,
    tools: Sequence[str],
    mcp_servers: Mapping[str, Any] | None,
    isolate_discovery: bool,
    configured_default: bool,
    image_history_messages: int | None,
    image_history_slack: int | None,
    sampling: Mapping[str, Any] | None,
    context_limit: int | None,
    tokenize_timeout_s: float | None,
    compaction: Mapping[str, Any] | None,
    audit_directory: str | Path | None,
    experimental_public_lifecycle_continuation: bool,
    continuation: bool,
    conversation_header: bool,
    max_turns: int | None,
    continue_limit: int | None,
    extra_args: Sequence[str],
    env: Mapping[str, str] | None,
    runner: Callable[..., Any] | None,
) -> ValidatedSessionOptions:
    """Validate all PiSession constructor inputs and build the base CliSettings."""
    _validate_identity_and_flags(
        model=model,
        provider=provider,
        thinking=thinking,
        isolate_discovery=isolate_discovery,
        configured_default=configured_default,
        sampling=sampling,
        context_limit=context_limit,
        tokenize_timeout_s=tokenize_timeout_s,
        continuation=continuation,
        conversation_header=conversation_header,
        max_turns=max_turns,
        continue_limit=continue_limit,
    )
    normalized_sampling = _normalize_sampling(sampling)
    if "thinking_token_budget" in normalized_sampling and provider in ("openai", "openai-codex"):
        raise ValueError("sampling.thinking_token_budget is not sent to OpenAI's own API")
    if context_limit is not None:
        if type(context_limit) is not int or not 1 <= context_limit <= 2**53 - 1:
            raise ValueError("context_limit must be a positive JavaScript-safe integer")
        if "max_tokens" in normalized_sampling:
            raise ValueError("context_limit and sampling.max_tokens are mutually exclusive")
    normalized_compaction = None if compaction is None else _normalize_compaction(compaction)
    tokenize_timeout_ms = _validate_tokenize_timeout(
        tokenize_timeout_s, context_limit=context_limit, timeout_s=timeout_s
    )
    resolved_audit = _private_audit_root(audit_directory) if audit_directory is not None else None
    _validate_image_history(image_history_messages, image_history_slack)
    tool_names = _validate_tools(tool_mode, tools)
    if not isinstance(experimental_public_lifecycle_continuation, bool):
        raise TypeError("experimental_public_lifecycle_continuation must be a bool")

    scoped_env, bridged, server_declaration = _build_session_env(
        env=env,
        mcp_servers=mcp_servers,
        tool_mode=tool_mode,
        public_lifecycle_enabled=experimental_public_lifecycle_continuation,
        image_history_messages=image_history_messages,
        image_history_slack=image_history_slack,
        sampling=normalized_sampling,
        context_limit=context_limit,
        tokenize_timeout_ms=tokenize_timeout_ms,
    )
    settings = CliSettings(
        cli=cli,
        timeout_s=timeout_s,
        env=scoped_env,
        extra_args=extra_args,
        runner=runner,
    )
    if continuation and any(
        arg.split("=", 1)[0] in _CONTINUATION_FORBIDDEN_ARGS for arg in settings.extra_args
    ):
        raise ValueError("Pi continuation owns its session selection")
    return ValidatedSessionOptions(
        settings=settings,
        sampling=normalized_sampling,
        context_limit=context_limit,
        compaction=normalized_compaction,
        tokenize_timeout_ms=tokenize_timeout_ms,
        audit_directory=resolved_audit,
        bridged=bridged,
        server_declaration=server_declaration,
        tool_names=tool_names,
    )


def _validate_identity_and_flags(
    *,
    model: str | None,
    provider: str | None,
    thinking: str | None,
    isolate_discovery: bool,
    configured_default: bool,
    sampling: Mapping[str, Any] | None,
    context_limit: int | None,
    tokenize_timeout_s: float | None,
    continuation: bool,
    conversation_header: bool,
    max_turns: int | None,
    continue_limit: int | None,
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
    if max_turns is not None and (type(max_turns) is not int or not 1 <= max_turns <= 2**53 - 1):
        raise ValueError("max_turns must be a positive JavaScript-safe integer")
    if continue_limit is not None and (
        type(continue_limit) is not int or not 0 <= continue_limit <= 2**53 - 1
    ):
        raise ValueError("continue_limit must be a non-negative JavaScript-safe integer")


def _validate_tokenize_timeout(
    tokenize_timeout_s: float | None,
    *,
    context_limit: int | None,
    timeout_s: float | None,
) -> int | None:
    if tokenize_timeout_s is None:
        return None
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
    return math.ceil(tokenize_timeout_s * 1000)


def _validate_image_history(
    image_history_messages: int | None,
    image_history_slack: int | None,
) -> None:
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


def _validate_tools(tool_mode: str, tools: Sequence[str]) -> tuple[str, ...]:
    if tool_mode not in _TOOL_MODES:
        raise ValueError(f"tool_mode must be one of {list(_TOOL_MODES)}, got {tool_mode!r}")
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise TypeError("tools must be a sequence of names")
    tool_names = tuple(str(tool) for tool in tools)
    if tool_mode == "allowlist" and not tool_names:
        raise ValueError("tool_mode 'allowlist' requires at least one tool name")
    return tool_names


def _build_session_env(
    *,
    env: Mapping[str, str] | None,
    mcp_servers: Mapping[str, Any] | None,
    tool_mode: str,
    public_lifecycle_enabled: bool,
    image_history_messages: int | None,
    image_history_slack: int | None,
    sampling: Mapping[str, int | float | bool],
    context_limit: int | None,
    tokenize_timeout_ms: int | None,
) -> tuple[dict[str, str] | None, bool, str | None]:
    servers = normalize_mcp_servers(mcp_servers)
    if public_lifecycle_enabled and not servers:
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
    if sampling:
        if scoped_env is None:
            scoped_env = _clean_session_environment(os.environ)
        scoped_env[SAMPLING_ENV] = json.dumps(sampling, sort_keys=True)
    if context_limit is not None:
        if scoped_env is None:
            scoped_env = _clean_session_environment(os.environ)
        scoped_env[CONTEXT_ENV] = str(context_limit)
    if tokenize_timeout_ms is not None:
        assert scoped_env is not None
        scoped_env[TOKENIZE_TIMEOUT_ENV] = str(tokenize_timeout_ms)
    return scoped_env, bool(servers), server_declaration


def build_pi_argv(
    *,
    cli: str,
    task: AgentTask,
    conversation_dir: str | None,
    conversation_path: Path | None,
    isolate_discovery: bool,
    provider: str | None,
    model: str | None,
    thinking: str | None,
    tool_mode: str,
    tools: Sequence[str],
    needs_extension: bool,
    extra_args: Sequence[str],
) -> list[str]:
    """Build the exact headless Pi command line for one task invocation."""
    argv = [cli, "-p", "--mode", "json"]
    if conversation_dir is None:
        argv.append("--no-session")
    else:
        assert conversation_path is not None
        argv.extend(("--session-dir", conversation_dir, "--session", str(conversation_path)))
    argv.append("--no-approve")
    if isolate_discovery:
        argv.extend(("--no-skills", "--no-prompt-templates", "--no-context-files"))
    if task.system:
        argv.extend(("--system-prompt", task.system))
    if provider is not None:
        argv.extend(("--provider", provider))
    if model is not None:
        argv.extend(("--model", model))
    if thinking is not None:
        argv.extend(("--thinking", thinking))
    if tool_mode == "none":
        argv.append("--no-tools")
    elif tool_mode == "no_builtin":
        argv.append("--no-builtin-tools")
    elif tool_mode == "allowlist":
        argv.extend(("--tools", ",".join(tools)))
    if needs_extension:
        # Keep robot runs deterministic: explicit extensions still load
        # with this flag, while user/project auto-discovery is disabled.
        argv.extend(("--no-extensions", "-e", str(EXTENSION_PATH)))
    else:
        if isolate_discovery:
            argv.append("--no-extensions")
        if active_model_call_clock() is not None:
            # Only the timing report needs the extension; keep discovery as configured.
            argv.extend(("-e", str(EXTENSION_PATH)))
    argv.extend(extra_args)
    return argv


def build_run_env(
    *,
    base_env: Mapping[str, str] | None,
    run_id: str,
    routing_id: str,
    conversation_header: bool,
    declared_compaction: Mapping[str, Any] | None,
    max_turns: int | None,
    continue_limit: int | None,
    public_lifecycle_enabled: bool,
    public_lifecycle_context: Mapping[str, Any] | None,
    exact_system_prompt: str | None,
    initial_content_path: Path | None,
    workspace: Path,
    server_declaration: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assemble per-invocation child environment and verify effective compaction settings."""
    run_env = dict(base_env) if base_env is not None else _clean_session_environment(os.environ)
    run_env[RUN_ID_ENV] = run_id
    if conversation_header:
        run_env[CONVERSATION_ID_ENV] = routing_id
    compaction = pi_compaction_settings(run_env)
    if declared_compaction is not None and compaction != declared_compaction:
        raise RuntimeError(
            f"Pi compaction settings {compaction} differ from the declared {declared_compaction}"
        )
    if max_turns is not None:
        run_env[_TURN_LIMIT_ENV] = str(max_turns)
    if continue_limit is not None:
        # Declared in the recipe: overrides any value in the caller's environment.
        run_env[CONTINUE_LIMIT_ENV] = str(continue_limit)
    if public_lifecycle_enabled:
        if public_lifecycle_context is None:
            raise ValueError(
                "public lifecycle continuation requires a prepared public Environment receipt "
                "and original deadline"
            )
        run_env[_PUBLIC_LIFECYCLE_ENV] = json.dumps(public_lifecycle_context)
    if exact_system_prompt is not None:
        run_env[EXACT_SYSTEM_ENV] = exact_system_prompt
    if active_model_call_clock() is not None:
        # A budget owner excludes model-call time; the CLI runner forwards
        # the extension's markers to that clock while Pi runs.
        run_env[MODEL_CALLS_ENV] = "1"
    if initial_content_path is not None:
        if initial_content_path.parent.resolve() != workspace.resolve():
            raise RuntimeError("initial observation sidecar does not belong to this workspace")
        run_env.pop(SERVERS_ENV, None)
        run_env.pop(INITIAL_CONTENT_ENV, None)
        if server_declaration is not None:
            run_env[SERVERS_ENV] = server_declaration
        run_env[INITIAL_CONTENT_ENV] = str(initial_content_path)
    return run_env, compaction
