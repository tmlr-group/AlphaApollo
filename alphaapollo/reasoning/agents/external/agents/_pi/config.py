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

"""Configuration constants, sampling/compaction normalization, and error types for Pi."""

from __future__ import annotations

import json
import math
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_TOOL_MODES = ("default", "none", "no_builtin", "allowlist")

#: Tool modes that actually leave the bridged tools reachable and alone.
_BRIDGED_TOOL_MODES = ("no_builtin", "allowlist")

#: The bundled extension, loaded with ``-e``; it is packaged data, not source.
EXTENSION_PATH = Path(__file__).parent.parent.parent / "bridge" / "pi_extension.ts"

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

# Pi Coding Agent's own compaction defaults (docs/domains/shared_setting.md).
PI_DEFAULT_COMPACTION = {"enabled": True, "reserveTokens": 16384, "keepRecentTokens": 20000}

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


def _normalize_compaction(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(PI_DEFAULT_COMPACTION):
        raise ValueError(f"compaction must set exactly {sorted(PI_DEFAULT_COMPACTION)}")
    if type(value["enabled"]) is not bool or any(
        type(value[name]) is not int or value[name] < 1
        for name in ("reserveTokens", "keepRecentTokens")
    ):
        raise ValueError("compaction needs a boolean and two positive token counts")
    return dict(value)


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
