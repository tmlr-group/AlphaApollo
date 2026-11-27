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


"""Validate and construct Runtimes, tool grants, and generation backends."""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents import AlphaApolloAgentRuntime
from alphaapollo.reasoning.agents.external_agent_runtime import (
    ENVIRONMENT_MODES,
    FINAL_RESPONSE_MODES,
)
from alphaapollo.records.values import _freeze_json_mapping, _thaw_json
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RoleConfig,
    RunConfig,
    WorkflowConfig,
    _closed_options,
    _non_empty_string,
    _positive_int,
)
from alphaapollo.workflows.setup import lifecycle as lifecycle_resources
from alphaapollo.workflows.setup import verifier as verifier_resources


@dataclass(frozen=True, slots=True)
class _ResolvedRuntime:
    """Keep raw identity input separate from validated, effective execution options."""

    resource: ResourceConfig
    options: Mapping[str, Any]
    backend: ResourceConfig | None = None
    tool_ids: tuple[str, ...] = ()
    session_options: Mapping[str, Any] | None = None


def _bind_runtime_tools(
    name: str,
    spec: _ResolvedRuntime,
    tool_ids: Sequence[str],
    *,
    environment_backed: bool,
    where: str | None = None,
) -> _ResolvedRuntime:
    if spec.resource.type != "external":
        return spec
    where = f"runtime {name!r}" if where is None else where
    session = _external_session_options(
        spec.resource, tool_ids, where=where, environment_backed=environment_backed
    )
    _probe_external_session(spec.options["agent"], session, where=f"{where}.options.session")
    return replace(
        spec,
        tool_ids=tuple(tool_ids),
        session_options=_freeze_json_mapping(session, f"{where}.options.session"),
    )


_MATH_TOOL_AGENTS = ("codex", "claude_code", "pi")


@dataclass(frozen=True, slots=True)
class _FakeResponse:
    request_id: str
    group_id: str
    sample_id: int
    content: str
    usage: Mapping[str, int]
    backend_metadata: Mapping[str, Any]
    finish_reason: str = "stop"
    reasoning_content: str | None = None
    tool_calls: tuple[object, ...] = ()


class _FakeBackend:
    """Deterministic GenerationBackend with verifier-aware structured output."""

    def __init__(
        self,
        *,
        verifier_formats: Mapping[str, str],
        text: str | None,
        verdict: str,
        feedback: str,
    ) -> None:
        self._verifier_formats = dict(verifier_formats)
        self._text = text
        self._verdict = verdict
        self._feedback = feedback
        self._closed = False

    def generate_batch(self, requests: Sequence[object]) -> list[_FakeResponse]:
        if self._closed:
            raise RuntimeError("fake backend is closed")
        materialized = _validate_generation_requests(requests)
        responses = [self._generate_one(request) for request in materialized]
        _validate_generation_response_identity(materialized, responses, backend="fake")
        return responses

    def _generate_one(self, request: object) -> _FakeResponse:
        request_id, group_id, sample_id = _generation_identity(request)
        messages = getattr(request, "messages", ())
        system = _message_content(messages, "system")
        prompt = _last_message_content(messages, "user")
        output_format = self._verifier_formats.get(system)
        if output_format == "json":
            content = json.dumps(
                {
                    "verdict": self._verdict,
                    "feedback": self._feedback,
                    "details": {"backend": "fake"},
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        elif output_format == "verdict-line":
            content = f"VERDICT: {self._verdict.upper()}\nFEEDBACK: {self._feedback}"
        else:
            content = self._text if self._text is not None else f"fake response: {prompt}"
        prompt_tokens = sum(len(str(message.get("content", ""))) for message in messages) // 4
        completion_tokens = max(1, len(content) // 4)
        return _FakeResponse(
            request_id=request_id,
            group_id=group_id,
            sample_id=sample_id,
            content=content,
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            backend_metadata={"backend": "fake"},
        )

    def terminate(self, _reason: str = "workflow_shutdown") -> None:
        return None

    def close(self) -> None:
        self._closed = True


# Provider failures worth another attempt: gateway/replica errors, rate limits,
# connection resets and read timeouts (no response, so nothing partial is lost).
_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})
_RETRY_BASE_S = 5.0
_RETRY_CAP_S = 30.0


def _is_transient_generation_error(error: BaseException) -> bool:
    try:
        import openai
    except ImportError:  # pragma: no cover - only the OpenAI transport raises these
        return False
    if isinstance(error, openai.APIStatusError):
        return error.status_code in _TRANSIENT_STATUS_CODES
    return isinstance(error, openai.APIConnectionError)


def _remaining_clock_s(execution_control: object | None) -> float | None:
    """Seconds left on the run control or the episode's real-time alarm, if any."""
    remaining = []
    if execution_control is not None:
        value = execution_control.remaining_seconds()  # type: ignore[attr-defined]
        if value is not None:
            remaining.append(value)
    # Robotics episodes enforce their wall clock with ITIMER_REAL.
    alarm = signal.getitimer(signal.ITIMER_REAL)[0]
    if alarm > 0:
        remaining.append(alarm)
    return min(remaining) if remaining else None


class _OwnedGenerationBackend:
    """Own a canonical GenerationBackend and its transport client lifecycle.

    With ``transient_retries`` it retries a batch that failed transiently, with
    exponential backoff that never outlasts the remaining run or episode clock,
    and records every retry in each response's ``backend_metadata``.
    """

    def __init__(
        self,
        backend: object,
        *,
        transient_retries: int = 0,
        execution_control: object | None = None,
    ) -> None:
        self._backend = backend
        self._closed = False
        self._transient_retries = transient_retries
        self._execution_control = execution_control

    @property
    def capabilities(self) -> object:
        return self._backend.capabilities  # type: ignore[attr-defined]

    def generate_batch(self, requests: Sequence[object]) -> object:
        if self._closed:
            raise RuntimeError("OpenAI-compatible backend is closed")
        retries: list[dict[str, Any]] = []
        while True:
            try:
                responses = self._backend.generate_batch(requests)  # type: ignore[attr-defined]
                break
            except Exception as error:
                delay = min(_RETRY_CAP_S, _RETRY_BASE_S * 2 ** len(retries))
                remaining = _remaining_clock_s(self._execution_control)
                if (
                    len(retries) >= self._transient_retries
                    or not _is_transient_generation_error(error)
                    or (remaining is not None and delay >= remaining)
                ):
                    if retries:
                        note = f"after transient generation retries: {retries}"
                        if sys.version_info >= (3, 11):
                            error.add_note(note)
                        else:
                            error.__notes__ = [*getattr(error, "__notes__", ()), note]
                    raise
                retries.append(
                    {
                        "retry": len(retries) + 1,
                        "error": type(error).__name__,
                        "status_code": getattr(error, "status_code", None),
                        "backoff_s": delay,
                    }
                )
                time.sleep(delay)
        if not retries:
            return responses
        from alphacore.generation.base import with_backend_metadata

        return [
            with_backend_metadata(response, {"transient_retries": list(retries)})
            for response in responses
        ]

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        terminate = getattr(self._backend, "terminate", None)
        if callable(terminate):
            lifecycle_resources._terminate_resource(terminate, reason=reason)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()
            return
        client = getattr(self._backend, "_client", None)
        client_close = getattr(client, "close", None)
        if callable(client_close):
            client_close()


def _validate_generation_requests(requests: Sequence[object]) -> tuple[object, ...]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("generation requests must be a sequence")
    materialized = tuple(requests)
    request_ids: set[str] = set()
    sample_ids: set[tuple[str, int]] = set()
    for request in materialized:
        request_id, group_id, sample_id = _generation_identity(request)
        if request_id in request_ids:
            raise RuntimeError(f"duplicate generation request_id {request_id!r}")
        sample_identity = (group_id, sample_id)
        if group_id and sample_identity in sample_ids:
            raise RuntimeError(
                f"duplicate generation sample identity ({group_id!r}, {sample_id!r})"
            )
        request_ids.add(request_id)
        if group_id:
            sample_ids.add(sample_identity)
    return materialized


def _generation_identity(value: object) -> tuple[str, str, int]:
    request_id = getattr(value, "request_id", None)
    group_id = getattr(value, "group_id", None)
    sample_id = getattr(value, "sample_id", None)
    if not isinstance(request_id, str) or not request_id.strip():
        raise RuntimeError("generation request_id must be a non-empty string")
    if not isinstance(group_id, str):
        raise RuntimeError("generation group_id must be a string")
    if isinstance(sample_id, bool) or not isinstance(sample_id, int) or sample_id < 0:
        raise RuntimeError("generation sample_id must be a non-negative int")
    return request_id, group_id, sample_id


def _validate_generation_response_identity(
    requests: Sequence[object],
    responses: Sequence[object],
    *,
    backend: str,
) -> None:
    if len(responses) != len(requests):
        raise RuntimeError(
            f"{backend} backend returned {len(responses)} responses for {len(requests)} requests"
        )
    for index, (request, response) in enumerate(zip(requests, responses, strict=True)):
        expected = _generation_identity(request)
        actual = _generation_identity(response)
        if actual != expected:
            raise RuntimeError(
                f"{backend} backend changed generation identity at index {index}: "
                f"expected {expected!r}, got {actual!r}"
            )


def _validate_runtime_resource(name: str, resource: ResourceConfig) -> _ResolvedRuntime:
    where = f"runtime {name!r}"
    if resource.type == "external":
        return _validate_external_runtime_resource(resource, where=where)
    if resource.type != "alphaapollo":
        raise ConfigError(
            f"{where}.type must be 'alphaapollo' or 'external', got {resource.type!r}"
        )
    options = _closed_options(
        resource.options,
        allowed={
            "backend",
            "model",
            "sampling",
            "max_turns",
            "tools",
            "image_history_messages",
        },
        required={"backend", "model"},
        where=f"{where}.options",
    )
    _non_empty_string(options["model"], f"{where}.options.model")
    max_turns = options.get("max_turns", 6)
    _positive_int(max_turns, f"{where}.options.max_turns")
    image_history_messages = options.get("image_history_messages")
    if image_history_messages is not None:
        _positive_int(image_history_messages, f"{where}.options.image_history_messages")
    _configured_runtime_tools(resource, where=where)
    sampling = _closed_options(
        options.get("sampling", {}),
        allowed={
            "temperature",
            "max_tokens",
            "top_p",
            "seed",
            "tool_choice",
            "provider_options",
        },
        required=set(),
        where=f"{where}.options.sampling",
    )
    temperature = sampling.get("temperature", 0.6)
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ConfigError(f"{where}.options.sampling.temperature must be finite and non-negative")
    top_p = sampling.get("top_p", 1.0)
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0.0 < top_p <= 1.0
    ):
        raise ConfigError(f"{where}.options.sampling.top_p must be in (0, 1]")
    max_tokens = _positive_int(
        sampling.get("max_tokens", 4096), f"{where}.options.sampling.max_tokens"
    )
    seed = sampling.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ConfigError(f"{where}.options.sampling.seed must be an int or null")
    tool_choice = sampling.get("tool_choice")
    if tool_choice is not None:
        _non_empty_string(tool_choice, f"{where}.options.sampling.tool_choice")
    provider_options = sampling.get("provider_options", {})
    if not isinstance(provider_options, Mapping):
        raise ConfigError(f"{where}.options.sampling.provider_options must be a mapping")
    backend = _validate_backend_options(options["backend"], where=f"{where}.options.backend")
    profile = backend.options.get("local_profile")
    if profile is not None:
        from types import SimpleNamespace

        from alphaapollo.reasoning.agents.model.local import bounded, validate_request

        try:
            if provider_options or tool_choice is not None:
                raise ValueError(
                    "local profile supports declared sampling fields only; "
                    "remove provider_options/tool_choice"
                )
            bounded(max_turns, profile["limits"]["turns"], "max_turns")
            validate_request(
                profile, options["model"], SimpleNamespace(max_tokens=max_tokens), provider_options
            )
            if options.get("tools") and profile.get("mode") not in {
                "read_only_tools",
                "scoped_tools",
                "approved_python",
            }:
                raise ValueError("local profile does not support tools")
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    options.update(max_turns=max_turns, image_history_messages=image_history_messages)
    options["sampling"] = {
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "seed": seed,
        "tool_choice": tool_choice,
        "provider_options": provider_options,
    }
    return _ResolvedRuntime(resource, _freeze_json_mapping(options, f"{where}.options"), backend)


def _validate_external_runtime_resource(
    resource: ResourceConfig, *, where: str
) -> _ResolvedRuntime:
    """Validate one external agent runtime without importing its session module."""

    options = _closed_options(
        resource.options,
        allowed={
            "agent",
            "model",
            "concurrency",
            "workspace_root",
            "workspace_binding_identity",
            "keep_workspaces",
            "candidate_file",
            "reuse_workspace",
            "post_termination_grace_s",
            "session",
            "tools",
            "reuse_session",
            "tool_result_feedback",
            "max_observation_stream_bytes",
            "environment_mode",
        },
        required={"agent", "model"},
        where=f"{where}.options",
    )
    agent = _non_empty_string(options["agent"], f"{where}.options.agent")
    if agent not in _external_agents():
        raise ConfigError(
            f"{where}.options.agent must be one of {sorted(_external_agents())}, got {agent!r}"
        )
    _non_empty_string(options["model"], f"{where}.options.model")
    if options.get("environment_mode", "tool_loop") not in ENVIRONMENT_MODES:
        raise ConfigError(f"{where}.options.environment_mode must be one of {ENVIRONMENT_MODES}")
    if (
        options.get("environment_mode") == "final_response_with_tools"
        and agent not in _MATH_TOOL_AGENTS
    ):
        raise ConfigError(
            f"{where} final_response_with_tools currently supports {_MATH_TOOL_AGENTS}"
        )
    _positive_int(options.get("concurrency", 1), f"{where}.options.concurrency")
    if "max_observation_stream_bytes" in options:
        _positive_int(
            options["max_observation_stream_bytes"],
            f"{where}.options.max_observation_stream_bytes",
        )
    workspace_root = options.get("workspace_root")
    if workspace_root is not None:
        _non_empty_string(workspace_root, f"{where}.options.workspace_root")
    candidate_file = options.get("candidate_file")
    if candidate_file is not None:
        _non_empty_string(candidate_file, f"{where}.options.candidate_file")
        if candidate_file in {".", ".."} or Path(candidate_file).name != candidate_file:
            raise ConfigError(f"{where}.options.candidate_file must be a workspace filename")
    if not isinstance(options.get("keep_workspaces", False), bool):
        raise ConfigError(f"{where}.options.keep_workspaces must be a bool")
    if not isinstance(options.get("reuse_workspace", False), bool):
        raise ConfigError(f"{where}.options.reuse_workspace must be a bool")
    grace = options.get("post_termination_grace_s", 30)
    if (
        isinstance(grace, bool)
        or not isinstance(grace, (int, float))
        or not 0 <= grace <= threading.TIMEOUT_MAX
        or not math.isfinite(grace)
    ):
        raise ConfigError(
            f"{where}.options.post_termination_grace_s must be a finite number "
            f"between 0 and {threading.TIMEOUT_MAX}"
        )
    if not isinstance(options.get("reuse_session", False), bool):
        raise ConfigError(f"{where}.options.reuse_session must be a bool")
    if options.get("reuse_session", False) and not options.get("reuse_workspace", False):
        raise ConfigError(f"{where}.options.reuse_session requires reuse_workspace")
    if options.get("reuse_session", False) and agent not in {"codex", "pi"}:
        raise ConfigError(f"{where}.options.reuse_session is supported for agents 'codex' and 'pi'")
    if not isinstance(options.get("session", {}), Mapping):
        raise ConfigError(f"{where}.options.session must be a mapping")
    from alphaapollo.tool_execution.tools.base import TOOL_RESULT_FEEDBACK_MODES

    tool_result_feedback = options.get("tool_result_feedback", "guided")
    if tool_result_feedback not in TOOL_RESULT_FEEDBACK_MODES:
        raise ConfigError(
            f"{where}.options.tool_result_feedback must be one of "
            f"{list(TOOL_RESULT_FEEDBACK_MODES)!r}"
        )
    _configured_runtime_tools(resource, where=where)
    options.update(
        concurrency=options.get("concurrency", 1),
        workspace_root=workspace_root,
        keep_workspaces=options.get("keep_workspaces", False),
        reuse_workspace=options.get("reuse_workspace", False),
        post_termination_grace_s=grace,
        reuse_session=options.get("reuse_session", False),
        environment_mode=options.get("environment_mode", "tool_loop"),
        tool_result_feedback=tool_result_feedback,
    )
    return _ResolvedRuntime(resource, _freeze_json_mapping(options, f"{where}.options"))


def _external_agents() -> tuple[str, ...]:
    from alphaapollo.reasoning.agents.external import available_agents

    return available_agents()


def _uses_pi_configured_default(options: Mapping[str, Any]) -> bool:
    """Return whether an external Pi Runtime delegates identity selection to Pi."""

    session = options.get("session", {})
    return (
        options.get("agent") == "pi"
        and isinstance(session, Mapping)
        and session.get("configured_default") is True
    )


def _probe_external_session(agent: str, options: Mapping[str, Any], *, where: str) -> None:
    from alphaapollo.reasoning.agents.external import session_factory

    try:
        session = session_factory(agent, _thaw_json(options))()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} cannot configure the {agent!r} session: {exc}") from exc
    lifecycle_resources._shutdown_resources((session,))


def _external_session_options(
    resource: ResourceConfig,
    tool_ids: Sequence[str],
    *,
    where: str,
    environment_backed: bool = False,
) -> dict[str, Any]:
    """Turn AlphaApollo tool grants into the MCP bridge that serves them.

    ``tools`` means the same thing for an external runtime as for a native one:
    these AlphaApollo tools, through the same catalog, policy, and sandbox. The
    difference is only how they reach the model, so the config stays symmetric
    and the bridge wiring is not something a recipe has to spell out.
    """

    from alphaapollo.reasoning.agents.external import session_defaults
    from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
        BRIDGE_SERVER_NAME,
        alphaapollo_bridge,
    )

    options = _thaw_json(resource.options)
    defaults = session_defaults(options["agent"]) if options["agent"] in _external_agents() else {}
    session = {**defaults, **options.get("session", {})}
    if options.get("candidate_file") is not None and environment_backed:
        raise ConfigError(f"{where}.options.candidate_file requires environment.type 'none'")
    if "tool_result_feedback" in options and not tool_ids:
        raise ConfigError(
            f"{where}.options.tool_result_feedback requires at least one AlphaApollo tool"
        )
    tool_result_feedback = options.get("tool_result_feedback", "guided")
    mode = options.get("environment_mode", "tool_loop")
    if "max_observation_stream_bytes" in options:
        _positive_int(
            options["max_observation_stream_bytes"],
            f"{where}.options.max_observation_stream_bytes",
        )
        if environment_backed or mode == "final_response_with_tools":
            raise ConfigError(
                f"{where}.options.max_observation_stream_bytes requires a direct MCP bridge; "
                "Runtime-owned projections must configure their owning Environment or tool socket"
            )
        if not tool_ids:
            raise ConfigError(
                f"{where}.options.max_observation_stream_bytes requires AlphaApollo tool grants"
            )
    if options["agent"] == "served" and not (environment_backed and mode == "tool_loop"):
        raise ConfigError(f"{where} agent 'served' requires an Environment-owned tool loop")
    if options.get("reuse_session", False):
        if options["agent"] not in {"codex", "pi"}:
            raise ConfigError(
                f"{where}.options.reuse_session is supported for agents 'codex' and 'pi'"
            )
        session["continuation"] = True
    if mode in FINAL_RESPONSE_MODES:
        agent = options["agent"]
        if not environment_backed:
            raise ConfigError(f"{where} final_response mode requires an Environment")
        if agent not in {"codex", "claude_code", "pi", "codex_via_pi"}:
            raise ConfigError(f"{where} final_response mode requires a registered non-fake session")
        if mode == "final_response" and tool_ids:
            raise ConfigError(
                f"{where} final_response mode keeps native tools; AlphaApollo tools are unsupported"
            )
        if mode == "final_response_with_tools":
            from alphaapollo.reasoning.agents.external.bridge.mcp_config import (
                resolve_bridge_tool_specs,
            )

            if agent not in _MATH_TOOL_AGENTS:
                raise ConfigError(
                    f"{where} final_response_with_tools currently supports {_MATH_TOOL_AGENTS}"
                )
            if not tool_ids:
                raise ConfigError(
                    f"{where} final_response_with_tools requires explicit public Apollo tools"
                )
            try:
                resolve_bridge_tool_specs(tool_ids)
            except KeyError as exc:
                raise ConfigError(
                    f"{where} final_response_with_tools requires explicit public Apollo tools"
                ) from exc
        if session.get("extra_args"):
            raise ConfigError(
                f"{where} final_response mode does not support session.extra_args; "
                "use declared session options to preserve model, prompt, and tool controls"
            )
        if agent == "codex":
            overrides = session.get("config_overrides", ())
            if isinstance(overrides, (str, bytes)) or not isinstance(overrides, Sequence):
                raise ConfigError(f"{where} final_response config_overrides must be a sequence")
            for override in overrides:
                key = override.partition("=")[0].strip() if isinstance(override, str) else ""
                if key not in {
                    "model_provider",
                    "model_reasoning_effort",
                    "model_reasoning_summary",
                } and not key.startswith("model_providers."):
                    raise ConfigError(
                        f"{where} final_response config_overrides only support provider routing "
                        "and reasoning settings; model and native instructions/tools are fixed"
                    )
        if mode == "final_response" and (
            (agent == "claude_code" and session.get("tools") is not None)
            or (
                agent in {"pi", "codex_via_pi"}
                and (session.get("tool_mode", "default") != "default" or session.get("tools"))
            )
        ):
            raise ConfigError(
                f"{where} final_response mode requires the native session tool defaults"
            )
        if mode == "final_response_with_tools" and agent == "claude_code":
            if session.get("safe_mode") is True:
                raise ConfigError(f"{where} safe_mode disables the required Apollo MCP server")
            if session.get("tools") not in (None, (), []):
                raise ConfigError(
                    f"{where} native tools must be empty in the Apollo Math tool mode"
                )
            session.setdefault("safe_mode", False)
            session.setdefault("permission_mode", "dontAsk")
            session["tools"] = ()
        elif mode == "final_response_with_tools" and agent == "pi":
            if session.get("tool_mode", "no_builtin") != "no_builtin" or session.get("tools"):
                raise ConfigError(
                    f"{where} tool_mode must be 'no_builtin' without native tool selections "
                    "in the Apollo Math tool mode"
                )
            session["tool_mode"] = "no_builtin"
        if session.get("model") not in (None, options["model"]):
            raise ConfigError(
                f"{where}.options.model and {where}.options.session.model must match "
                f"in final_response mode ({options['model']!r} != {session.get('model')!r})"
            )
        session["model"] = options["model"]
        if mode == "final_response":
            return session
    agent = options["agent"]
    runtime_model = options["model"]
    session_model = session.get("model")
    if session_model is not None and session_model != runtime_model:
        raise ConfigError(
            f"{where}.options.model and {where}.options.session.model must match for "
            f"agent {agent!r} ({runtime_model!r} != {session_model!r})"
        )
    if (
        agent != "fake"
        and not _uses_pi_configured_default(options)
        and runtime_model not in {"default", "Codex CLI default"}
    ):
        session["model"] = runtime_model
    if options["agent"] == "codex_app_server":
        if not environment_backed or not tool_ids:
            raise ConfigError(f"{where} codex_app_server requires Environment-owned tools")
        if options.get("reuse_workspace", False):
            raise ConfigError(f"{where} codex_app_server requires a fresh workspace per episode")
        if "tools" in session:
            raise ConfigError(f"{where} declare tools in options.tools, not options.session.tools")
        session["model"] = options["model"]
        session["tools"] = tuple(tool_ids)
        # This session dispatches dynamic calls through the Environment socket
        # directly. It must not also expose an MCP copy of the same tools.
        return session
    if options["agent"] == "codex_via_pi":
        session["model"] = runtime_model
    if environment_backed and mode == "tool_loop":
        agent = options["agent"]
        if agent == "claude_code":
            native_tools = session.get("tools")
            if native_tools not in (None, (), []):
                raise ConfigError(
                    f"{where}.options.session.tools must be empty when an Environment "
                    "owns external-agent tools"
                )
            session["tools"] = ()
            if tool_ids:
                # --safe-mode would drop the bridge; dontAsk denies anything
                # outside the exact Environment grant approved below.
                if session.get("safe_mode") is True:
                    raise ConfigError(f"{where} safe_mode disables the Environment's MCP bridge")
                session.setdefault("safe_mode", False)
                session.setdefault("permission_mode", "dontAsk")
        elif agent in {"pi", "codex_via_pi"}:
            # The Environment owns the complete tool surface, including image
            # delivery. Native tools or extra servers would expose host access
            # outside its grants; CLI arguments can override the isolation flags.
            for key in ("tools", "extra_args", "mcp_servers"):
                if session.get(key):
                    raise ConfigError(
                        f"{where}.options.session.{key} must be empty when an "
                        "Environment owns Pi's tools; use options.tools for grants"
                    )
            required_mode = "no_builtin" if tool_ids else "none"
            tool_mode = session.get("tool_mode", required_mode)
            if tool_mode != required_mode:
                raise ConfigError(
                    f"{where}.options.session.tool_mode must be {required_mode!r} when an "
                    "Environment owns external-agent tools"
                )
            session["tool_mode"] = tool_mode
            isolation = session.get("isolate_discovery", True)
            if isolation is not True:
                raise ConfigError(
                    f"{where}.options.session.isolate_discovery must be true when an "
                    "Environment owns Pi's tools"
                )
            session["isolate_discovery"] = True
        elif agent == "agy":
            # agy runs behind a deny-all hook and a filesystem sandbox; its only
            # built-in tool is view_file restricted to agy's saved images, and
            # the Environment bridge is its only MCP server, so no other server
            # or raw argument may be added.
            for key in ("extra_args", "mcp_servers", "mcp_tools"):
                if session.get(key):
                    raise ConfigError(
                        f"{where}.options.session.{key} must be empty when an "
                        "Environment owns agy's tools; use options.tools for grants"
                    )
            if not tool_ids:
                raise ConfigError(f"{where} agent 'agy' requires Environment-owned tools")
        elif agent == "codex":
            pass  # Native tool activity is recorded separately from Environment steps.
        elif agent == "served":
            # The outside agent reaches this Environment only through
            # bridge.served_relay; no Apollo-declared server or native tool exists.
            for key in ("tools", "extra_args", "mcp_servers"):
                if session.get(key):
                    raise ConfigError(
                        f"{where}.options.session.{key} must be empty for a served agent"
                    )
            return session
        elif agent == "fake":
            if tool_ids:
                raise ConfigError(
                    f"{where} cannot grant Environment-owned tools to the scripted fake agent"
                )
        else:
            raise ConfigError(
                f"{where} agent {agent!r} has no verified exclusive Environment tool mode"
            )
    if not tool_ids:
        return session
    declared = dict(session.get("mcp_servers") or {})
    if BRIDGE_SERVER_NAME in declared:
        raise ConfigError(
            f"{where}.options grants tools and also declares an "
            f"{BRIDGE_SERVER_NAME!r} MCP server; declare one or the other"
        )
    if mode == "final_response_with_tools":
        from alphaapollo.reasoning.agents.external.bridge.tool_socket import TOOL_SOCKET_NAME

        declared[BRIDGE_SERVER_NAME] = alphaapollo_bridge(
            tool_ids=tool_ids,
            tool_socket=TOOL_SOCKET_NAME,
            tool_result_feedback=tool_result_feedback,
        )
    elif environment_backed:
        from alphaapollo.reasoning.agents.external.bridge.environment_socket import (
            ENVIRONMENT_SOCKET_NAME,
        )

        declared[BRIDGE_SERVER_NAME] = alphaapollo_bridge(
            tool_ids=tool_ids,
            environment_socket=ENVIRONMENT_SOCKET_NAME,
            tool_result_feedback=tool_result_feedback,
        )
    else:
        from alphaapollo.domains.math.tools import math_bridge_limits
        from alphaapollo.tool_execution.tools.web import web_environment

        timeout_s, max_tool_calls = math_bridge_limits(tool_ids)
        bridge = alphaapollo_bridge(
            tool_ids=tool_ids,
            timeout_s=timeout_s,
            max_tool_calls=max_tool_calls,
            tool_result_feedback=tool_result_feedback,
            max_observation_stream_bytes=options.get("max_observation_stream_bytes"),
        )
        bridge["env"] = _merge_bridge_environment(
            bridge["env"],
            _math_bridge_environment(tool_ids),
        )
        try:
            bridge["env"] = _merge_bridge_environment(bridge["env"], web_environment(tool_ids))
        except ValueError as exc:
            raise ConfigError(f"{where} web tools: {exc}") from exc
        declared[BRIDGE_SERVER_NAME] = bridge
    if options["agent"] == "codex" or (
        options["agent"] == "claude_code"
        and (mode == "final_response_with_tools" or (environment_backed and mode == "tool_loop"))
    ):
        configured_approvals = session.get("mcp_auto_approve_tools")
        if configured_approvals is not None and not isinstance(configured_approvals, Mapping):
            raise ConfigError(f"{where}.options.session.mcp_auto_approve_tools must be a mapping")
        approvals = dict(configured_approvals or {})
        configured_bridge_tools = approvals.get(BRIDGE_SERVER_NAME)
        if configured_bridge_tools is not None:
            if isinstance(configured_bridge_tools, (str, bytes)) or not isinstance(
                configured_bridge_tools, Sequence
            ):
                raise ConfigError(
                    f"{where}.options.session.mcp_auto_approve_tools"
                    f".{BRIDGE_SERVER_NAME} must be a sequence"
                )
            if tuple(configured_bridge_tools) != tuple(tool_ids):
                raise ConfigError(
                    f"{where}.options.session.mcp_auto_approve_tools"
                    f".{BRIDGE_SERVER_NAME} must match the granted tool ids"
                )
        approvals[BRIDGE_SERVER_NAME] = list(tool_ids)
        session["mcp_auto_approve_tools"] = approvals
    session["mcp_servers"] = declared
    return session


def _math_bridge_environment(tool_ids: Sequence[str]) -> dict[str, str]:
    """Forward only deployment settings needed by optional host math tools."""

    from alphaapollo.domains.math.tools import math_bridge_environment_names

    names = math_bridge_environment_names(tool_ids)
    return {name: os.environ[name] for name in names if os.environ.get(name)}


def _merge_bridge_environment(
    required: Mapping[str, str],
    forwarded: Mapping[str, str],
) -> dict[str, str]:
    """Retain bridge boot settings while adding allowlisted tool settings."""

    merged = dict(required)
    for name, value in forwarded.items():
        if name == "PYTHONPATH" and name in merged:
            entries = (*value.split(os.pathsep), *merged[name].split(os.pathsep))
            merged[name] = os.pathsep.join(dict.fromkeys(entry for entry in entries if entry))
        else:
            merged[name] = value
    return merged


def _validate_backend_options(value: object, *, where: str) -> ResourceConfig:
    raw = _closed_options(
        value,
        allowed={"type", "options"},
        required={"type"},
        where=where,
    )
    backend_type = raw["type"]
    _non_empty_string(backend_type, f"{where}.type")
    if backend_type not in {"codex_subscription", "fake", "openai_compatible"}:
        raise ConfigError(
            f"{where}.type must be 'codex_subscription', 'fake', or "
            f"'openai_compatible', got {backend_type!r}"
        )
    if backend_type == "fake":
        options = _closed_options(
            raw.get("options", {}),
            allowed={"text", "verdict", "feedback"},
            required=set(),
            where=f"{where}.options",
        )
        text = options.get("text")
        if text is not None and not isinstance(text, str):
            raise ConfigError(f"{where}.options.text must be a string or null")
        verdict = options.get("verdict", "pass")
        _non_empty_string(verdict, f"{where}.options.verdict")
        if verdict not in {"pass", "fail", "inconclusive"}:
            raise ConfigError(f"{where}.options.verdict must be pass, fail, or inconclusive")
        feedback = options.get("feedback", "fake verifier accepted")
        _non_empty_string(feedback, f"{where}.options.feedback")
        options.update(text=text, verdict=verdict, feedback=feedback)
        return ResourceConfig(backend_type, options)
    if backend_type == "codex_subscription":
        options = _closed_options(
            raw.get("options", {}),
            allowed={"timeout_s", "max_retries", "max_concurrency", "reasoning_effort"},
            required=set(),
            where=f"{where}.options",
        )
        timeout = options.get("timeout_s", 1200.0)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ConfigError(f"{where}.options.timeout_s must be finite and positive")
        retries = options.get("max_retries", 0)
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ConfigError(f"{where}.options.max_retries must be a non-negative int")
        max_concurrency = _positive_int(
            options.get("max_concurrency", 1), f"{where}.options.max_concurrency"
        )
        reasoning_effort = options.get("reasoning_effort", "medium")
        if reasoning_effort not in {
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
            "ultra",
        }:
            raise ConfigError(f"{where}.options.reasoning_effort is invalid")
        options.update(
            timeout_s=timeout,
            max_retries=retries,
            max_concurrency=max_concurrency,
            reasoning_effort=reasoning_effort,
        )
        return ResourceConfig(backend_type, options)
    options = _closed_options(
        raw.get("options", {}),
        allowed={
            "base_url",
            "api_key",
            "max_retries",
            "timeout",
            "return_token_ids",
            "context_limit",
            "max_concurrency",
            "local_profile",
            "stream",
            "transient_retries",
        },
        required={"base_url"},
        where=f"{where}.options",
    )
    _non_empty_string(options["base_url"], f"{where}.options.base_url")
    _non_empty_string(options.get("api_key", "EMPTY"), f"{where}.options.api_key")
    max_retries = options.get("max_retries", 3)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ConfigError(f"{where}.options.max_retries must be a non-negative int")
    timeout = options.get("timeout", 300)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout must be finite and positive")
    context_limit = options.get("context_limit")
    if context_limit is not None:
        _positive_int(context_limit, f"{where}.options.context_limit")
    return_token_ids = options.get("return_token_ids", False)
    if not isinstance(return_token_ids, bool):
        raise ConfigError(f"{where}.options.return_token_ids must be a bool")
    stream = options.get("stream", False)
    if type(stream) is not bool or (stream and (return_token_ids or max_retries != 0)):
        raise ConfigError(
            "stream must be boolean and requires return_token_ids=false, max_retries=0"
        )
    # Recorded, clock-bounded retries replace the SDK's hidden ones when those are
    # off; a stream is never retried because a partial generation may exist.
    transient_retries = options.get(
        "transient_retries", 3 if max_retries == 0 and not stream else 0
    )
    if (
        isinstance(transient_retries, bool)
        or not isinstance(transient_retries, int)
        or transient_retries < 0
        or (stream and transient_retries)
    ):
        raise ConfigError(
            f"{where}.options.transient_retries must be a non-negative int, 0 for a stream"
        )
    max_concurrency = options.get("max_concurrency", 1)
    if (
        isinstance(max_concurrency, bool)
        or not isinstance(max_concurrency, int)
        or max_concurrency < 1
    ):
        raise ConfigError(f"{where}.options.max_concurrency must be a positive int")
    if return_token_ids and _canonical_openai_backend_type() is None:
        raise ConfigError(
            f"{where}.options.return_token_ids=true requires the canonical "
            "OpenAICompatibleGenerationBackend from #189; the legacy backend cannot "
            "return token-native generation data"
        )

    options.update(
        api_key=options.get("api_key", "EMPTY"),
        max_retries=max_retries,
        timeout=timeout,
        return_token_ids=return_token_ids,
        max_concurrency=max_concurrency,
        transient_retries=transient_retries,
    )
    if "local_profile" in options:
        from alphaapollo.reasoning.agents.model.local import validate_transport

        try:
            validate_transport(options["local_profile"], options)
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    return ResourceConfig(backend_type, options)


def _needed_runtime_keys(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> set[str]:
    roles = {role.id: role for role in config.workflow.roles}
    needed = {roles[step.role].target for step in config.workflow.steps if step.kind == "agent"}
    needed.update(spec.runtime_key for spec in verifier_specs.values() if spec is not None)
    return needed


def _validate_external_runtime_role_models(
    config: Any,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> None:
    """Reject explicit role/verifier models that conflict with an external Runtime.

    External runtimes fix their model at composition time (no per-task model
    switching). Omitting ``role.model`` inherits ``runtimes.<name>.options.model``;
    when both sides explicitly specify a model, they must match literally.
    """

    workflow = config.workflow
    if workflow is None:
        return
    role_kinds = {step.role: step.kind for step in workflow.steps}
    for role in workflow.roles:
        if role.model is None:
            continue
        kind = role_kinds[role.id]
        if kind == "agent":
            runtime_name = role.target
            verifier_name = None
        else:
            spec = verifier_specs.get(role.target)
            if spec is None:
                continue
            runtime_name = spec.runtime_key
            verifier_name = role.target
        resource = config.runtimes[runtime_name]
        if resource.type != "external":
            continue
        runtime_model = resource.options["model"]
        if role.model != runtime_model:
            if verifier_name is None:
                raise ConfigError(
                    f"workflow.roles.{role.id}.model ({role.model!r}) and "
                    f"runtimes.{runtime_name}.options.model ({runtime_model!r}) "
                    f"must match for external runtime {runtime_name!r}"
                )
            raise ConfigError(
                f"workflow.roles.{role.id}.model ({role.model!r}) for agent verifier "
                f"verifiers.{verifier_name} (options.runtime={runtime_name!r}) and "
                f"runtimes.{runtime_name}.options.model ({runtime_model!r}) "
                f"must match for external runtime {runtime_name!r}"
            )


def _runtime_tool_ids(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
    runtime_name: str,
) -> tuple[str, ...]:
    """Return the ordered union of native tools granted through one Runtime."""

    roles = {role.id: role for role in config.workflow.roles}
    selected = list(_configured_runtime_tools(config.runtimes[runtime_name]))
    for step in config.workflow.steps:
        role = roles[step.role]
        if step.kind == "agent":
            effective_runtime = role.target
        else:
            spec = verifier_specs[role.target]
            effective_runtime = None if spec is None else spec.runtime_key
        if effective_runtime != runtime_name:
            continue
        role_tools = _expand_tool_ids(
            role.tools,
            where=f"role {role.id!r}.tools",
        )
        for tool_id in role_tools:
            if tool_id not in selected:
                selected.append(tool_id)
    return tuple(selected)


def _configured_runtime_tools(
    resource: ResourceConfig,
    *,
    where: str = "runtime",
) -> tuple[str, ...]:
    tools = _thaw_json(resource.options).get("tools", ())
    if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
        raise ConfigError(f"{where}.options.tools must be a sequence of tool ids")
    normalized: list[str] = []
    for index, tool_id in enumerate(tools):
        _non_empty_string(tool_id, f"{where}.options.tools[{index}]")
        normalized.append(tool_id)
    if len(set(normalized)) != len(normalized):
        raise ConfigError(f"{where}.options.tools contains duplicate entries")
    return _expand_tool_ids(
        normalized,
        where=f"{where}.options.tools",
    )


def _expand_tool_ids(tool_ids: Sequence[str], *, where: str) -> tuple[str, ...]:
    """Resolve Math preset names before any schema, routing, or prompt consumer."""

    from alphaapollo.domains.math.tools import expand_math_tool_ids

    try:
        return expand_math_tool_ids(tool_ids)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


def _effective_workflow_config(
    config: RunConfig,
    verifier_specs: Mapping[str, verifier_resources._AgentVerifierSpec | None],
) -> WorkflowConfig:
    """Apply runtime tool grants to only the roles executed by that runtime."""

    role_kinds = {step.role: step.kind for step in config.workflow.steps}
    roles: list[RoleConfig] = []
    for role in config.workflow.roles:
        if role_kinds[role.id] == "agent":
            runtime_name = role.target
        else:
            spec = verifier_specs[role.target]
            runtime_name = None if spec is None else spec.runtime_key
        configured = (
            () if runtime_name is None else _configured_runtime_tools(config.runtimes[runtime_name])
        )
        declared = _expand_tool_ids(
            role.tools,
            where=f"role {role.id!r}.tools",
        )
        roles.append(replace(role, tools=tuple(dict.fromkeys((*declared, *configured)))))
    return replace(config.workflow, roles=tuple(roles))


def _build_runtime(
    resolved: _ResolvedRuntime,
    *,
    environment_factory: Any,
    verifier_formats: Mapping[str, str],
    tools: Sequence[Mapping[str, Any]],
    event_observer=None,
    execution_control=None,
    generation_factory=None,
    scheduling=None,
) -> tuple[object, object | None]:
    options = _thaw_json(resolved.options)
    if resolved.resource.type == "external":
        return (
            _build_external_runtime(
                resolved,
                environment_factory=environment_factory,
            ),
            None,
        )
    assert resolved.backend is not None
    backend = _build_backend(
        resolved.backend,
        verifier_formats=verifier_formats,
        **({"event_observer": event_observer} if event_observer is not None else {}),
        **({"execution_control": execution_control} if execution_control is not None else {}),
        **({"managed": True} if generation_factory is not None else {}),
    )
    sampling = options["sampling"]
    try:
        if generation_factory is not None:
            backend = generation_factory(backend)
        runtime = AlphaApolloAgentRuntime(
            backend,
            model=options["model"],
            environment_factory=environment_factory,
            temperature=float(sampling["temperature"]),
            max_tokens=sampling["max_tokens"],
            top_p=float(sampling["top_p"]),
            max_turns=options["max_turns"],
            seed=sampling["seed"],
            tools=tools,
            tool_choice=sampling["tool_choice"],
            provider_options=sampling["provider_options"],
            image_history_messages=options["image_history_messages"],
            **({"event_observer": event_observer} if event_observer is not None else {}),
            **({"execution_control": execution_control} if execution_control is not None else {}),
            **(
                {
                    "scheduling": scheduling,
                    "generation_dispatcher": (
                        backend.dispatcher if scheduling.mode == "independent" else None
                    ),
                }
                if scheduling is not None
                else {}
            ),
        )
    except BaseException:
        lifecycle_resources._shutdown_resources((backend,))
        raise
    return runtime, backend


def _build_external_runtime(
    spec: _ResolvedRuntime,
    *,
    environment_factory: Any = None,
) -> object:
    from alphaapollo.reasoning.agents.external import session_factory
    from alphaapollo.reasoning.agents.external.bridge.tool_socket import open_runtime_tool_socket
    from alphaapollo.reasoning.agents.external_agent_runtime import ExternalAgentRuntime

    options = spec.options
    assert spec.session_options is not None
    agent = options["agent"]
    tool_factory = None
    if options.get("environment_mode") == "final_response_with_tools":
        tool_factory = partial(open_runtime_tool_socket, spec.tool_ids)
    return ExternalAgentRuntime(
        session_factory(agent, _thaw_json(spec.session_options)),
        agent=agent,
        model=options["model"],
        workspace_root=options["workspace_root"],
        keep_workspaces=options["keep_workspaces"],
        candidate_file=options.get("candidate_file"),
        reuse_workspace=options["reuse_workspace"],
        concurrency=options["concurrency"],
        environment_factory=environment_factory,
        post_termination_grace_s=options["post_termination_grace_s"],
        reuse_session=options["reuse_session"],
        environment_mode=options["environment_mode"],
        tool_bridge_factory=tool_factory,
    )


def _build_backend(
    value: object,
    *,
    verifier_formats: Mapping[str, str],
    event_observer=None,
    execution_control=None,
    managed=False,
) -> object:
    spec = (
        value
        if isinstance(value, ResourceConfig)
        else _validate_backend_options(value, where="generation backend")
    )
    backend_type = spec.type
    options = spec.options
    if backend_type == "fake":
        return _FakeBackend(
            verifier_formats=verifier_formats,
            text=options["text"],
            verdict=options["verdict"],
            feedback=options["feedback"],
        )
    if backend_type == "codex_subscription":
        from alphaapollo.reasoning.agents.model import CodexSubscriptionGenerationBackend

        return _OwnedGenerationBackend(
            CodexSubscriptionGenerationBackend(
                timeout_s=float(options["timeout_s"]),
                max_retries=options["max_retries"],
                max_concurrency=options["max_concurrency"],
                reasoning_effort=options["reasoning_effort"],
            )
        )
    canonical_backend_type = _canonical_openai_backend_type()
    backend = canonical_backend_type(
        base_url=options["base_url"],
        api_key=options["api_key"],
        max_retries=options["max_retries"],
        timeout=float(options["timeout"]),
        return_token_ids=options["return_token_ids"],
        **(
            {"context_limit": options["context_limit"]}
            if options.get("context_limit") is not None
            else {}
        ),
        max_concurrency=options["max_concurrency"],
        **({"local_profile": options["local_profile"]} if "local_profile" in options else {}),
        **({"stream": options["stream"]} if "stream" in options else {}),
        **({"event_observer": event_observer} if event_observer is not None else {}),
        **({"execution_control": execution_control} if execution_control is not None else {}),
    )
    if managed:
        return backend
    return _OwnedGenerationBackend(
        backend,
        transient_retries=options.get("transient_retries", 0),
        execution_control=execution_control,
    )


def _canonical_openai_backend_type() -> Any:
    from alphaapollo.reasoning.agents.model import OpenAICompatibleGenerationBackend

    return OpenAICompatibleGenerationBackend


def _message_content(messages: object, role: str) -> str:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        return ""
    for message in messages:
        if isinstance(message, Mapping) and message.get("role") == role:
            content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""


def _last_message_content(messages: object, role: str) -> str:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        return ""
    for message in reversed(messages):
        if isinstance(message, Mapping) and message.get("role") == role:
            content = message.get("content", "")
            return content if isinstance(content, str) else str(content)
    return ""
