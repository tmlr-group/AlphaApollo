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

"""Validate, construct, and release configured Workflow runtime resources.

The registry is closed: configuration selects named implementations but never
imports Python objects or evaluates executable expressions.

Validation, construction, and release stay in one module because they are one
lifecycle: what a config is allowed to declare is exactly what this module knows
how to build and, on any failure, how to shut down.  Splitting the checks away
from the constructor is how an accepted option ends up with nothing building it.
Read it by section:

1. adapters   -- the owned Environment/backend wrappers and the offline fake
2. validation -- cross-resource checks; the only thing that decides "is this legal"
3. building   -- config -> live Runtime, Verifier, Environment factory
4. lifecycle  -- ``ExecutionResources``, ordered shutdown, and the entry points
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import signal
import socket
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from alphaapollo.common.generation.vla.adapters._openpi import (
        OpenPIAdapterFactory,
        OpenPIAdapterIdentity,
    )

from alphaapollo.common.execution.process_group import signal_process_group
from alphaapollo.reasoning.robotics.evaluator import RunScopedVLAAdapter
from alphaapollo.reasoning.robotics.manifests import validate_location_free_identity
from alphaapollo.reasoning.robotics.methods.agentic import (
    EVALUATION_TOOL_IDS,
    PERCEPTION_TOOL_IDS,
    validate_evaluation_tool_ids,
)
from alphaapollo.reasoning.robotics.profile import (
    PROFILE_OWNED_OPTION_KEYS as _PROFILE_OWNED_OPTION_KEYS,
)
from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
from alphaapollo.reasoning.runtime.evidence import (
    generation_provenance_record as _generation_provenance_record,
)
from alphaapollo.reasoning.runtime.evidence import (
    json_value as _json_value,
)
from alphaapollo.reasoning.runtime.evidence import (
    wire_generation_tool_call as _wire_generation_tool_call,
)
from alphaapollo.reasoning.verification import (
    AgentVerifier,
    AgentVerifierConfig,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    create_custom_verifier,
    get_custom_verifier_factory,
)
from alphaapollo.workflows.config import (
    ConfigError,
    MemoryConfig,
    ResourceConfig,
    RoleConfig,
    RunConfig,
    WorkflowConfig,
    _jsonable,
    _thaw_json,
)
from alphaapollo.workflows.memory.episode import build_robotics_episode_memory
from alphaapollo.workflows.records import Workflow

if TYPE_CHECKING:
    from alphaapollo.reasoning.runtime.external.cli import CliRunner

__all__ = [
    "ExecutionResources",
    "PROFILE_OWNED_OPTION_KEYS",
    "RobotEvaluationResources",
    "compose_resources",
    "compose_robotics_evaluation_resources",
    "validate_composition_config",
]

# Compatibility export; semantic ownership remains in Reasoning.
PROFILE_OWNED_OPTION_KEYS = _PROFILE_OWNED_OPTION_KEYS

_CODEX_ROBOTICS_AGENT = "codex"
_CODEX_ROBOTICS_MODEL = "gpt-5.6-luna"
_CODEX_ROBOTICS_REASONING_EFFORT = "low"
_CODEX_ROBOTICS_MAX_TURNS = 60
_CODEX_ROBOTICS_MAX_VLA_ACTIONS = 25
_CODEX_ROBOTICS_ENVIRONMENT_TOOL_TIMEOUT_S = 720.0
_CODEX_ROBOTICS_POST_TERMINATION_GRACE_S = 30.0
_CODEX_ROBOTICS_SESSION_TIMEOUT_S = 900.0
_CODEX_ROBOTICS_PROVIDER_TIMEOUT_S = 300.0
_CODEX_ROBOTICS_MAX_OUTPUT_BYTES = 64 * 1024 * 1024
_CODEX_ROBOTICS_PROFILE = "mcp-only-app-server-v1"
_CODEX_ROBOTICS_AUTH_MODES = frozenset({"api_key", "subscription"})
_CODEX_ROBOTICS_API_KEY_ENDPOINT_IDENTITY = "openai-responses-v1"
_CODEX_ROBOTICS_PROVIDER_KEY_ENV = "CODEX_API_KEY"
_CODEX_ROBOTICS_SUBSCRIPTION_CREDENTIAL_SOURCE = "codex_auth_file"
_CODEX_ROBOTICS_SUBSCRIPTION_PROTOCOL = "chatgptAuthTokens"
_CODEX_ROBOTICS_TOOL_IDS = EVALUATION_TOOL_IDS
_CODEX_ROBOTICS_PERCEPTION_PROVIDER = "sam3-hf"
_CODEX_ROBOTICS_PERCEPTION_MODEL = "facebook/sam3"
_CODEX_ROBOTICS_PERCEPTION_TIMEOUT_S = 30.0
_CODEX_TASK_SOCKET_PUBLIC_PATH = Path("/workspace/.alphaapollo-task.sock")

_PI_CONFIGURED_DEFAULT_LABEL = "pi-configured-default"
_PI_CONFIGURED_DEFAULT_TOOLS = ("vla_act", "finish")


# ---- 1. Owned adapters and the offline fake backend -----------------------


@dataclass(frozen=True, slots=True)
class _TextInit:
    observation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class _TextTransition:
    observation: str
    reward: float
    done: bool
    success: bool | None
    response_format_valid: bool
    env_action_valid: bool
    termination_reason: str | None
    metadata: dict[str, Any] = field(default_factory=dict)


class _TextOnlyEnvironment:
    """Portable no-tool Environment used by the offline composition test path."""

    def __init__(self) -> None:
        self._closed = False

    def init(self, _context: object) -> _TextInit:
        if self._closed:
            raise RuntimeError("text-only Environment is closed")
        return _TextInit()

    def step(self, _action: object) -> _TextTransition:
        if self._closed:
            raise RuntimeError("text-only Environment is closed")
        return _TextTransition(
            observation="",
            reward=0.0,
            done=True,
            success=None,
            response_format_valid=True,
            env_action_valid=True,
            termination_reason="model_output",
        )

    def project_response(self, response: object) -> str:
        """Project a text-only Generation response without teaching Runtime its shape."""

        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        return content

    def continuation_messages(
        self, _response: object, transition: object
    ) -> tuple[Mapping[str, Any], ...]:
        if not bool(getattr(transition, "done", False)):
            raise RuntimeError("text-only Environment returned a non-terminal transition")
        return ()

    def terminate(self, _reason: str = "workflow_shutdown") -> None:
        return None

    def close(self) -> None:
        self._closed = True


class _OwnedEnvironment:
    """Make Runtime-owned Environment cleanup observable and idempotent."""

    def __init__(self, environment: object) -> None:
        self._environment = environment
        self._closed = False

    def init(self, context: object) -> object:
        return self._environment.init(context)  # type: ignore[attr-defined, no-any-return]

    def step(self, action: object) -> object:
        return self._environment.step(action)  # type: ignore[attr-defined, no-any-return]

    def project_response(self, response: object) -> object:
        projector = getattr(self._environment, "project_response", None)
        if callable(projector):
            return projector(response)
        return _provider_response_action(response)

    def continuation_messages(
        self, response: object, transition: object
    ) -> tuple[Mapping[str, Any], ...]:
        continuation = getattr(self._environment, "continuation_messages", None)
        if callable(continuation):
            messages = continuation(response, transition)
            return _validate_continuation_messages(messages)
        return _default_continuation_messages(response, transition)

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        if self._closed:
            return
        terminate = getattr(self._environment, "terminate", None)
        if callable(terminate):
            terminate(reason)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._environment, "close", None)
        if callable(close):
            close()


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


class _OwnedGenerationBackend:
    """Own a canonical GenerationBackend and its transport client lifecycle."""

    def __init__(self, backend: object) -> None:
        self._backend = backend
        self._closed = False

    @property
    def capabilities(self) -> object:
        return self._backend.capabilities  # type: ignore[attr-defined]

    def generate_batch(self, requests: Sequence[object]) -> object:
        if self._closed:
            raise RuntimeError("OpenAI-compatible backend is closed")
        return self._backend.generate_batch(requests)  # type: ignore[attr-defined]

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        terminate = getattr(self._backend, "terminate", None)
        if callable(terminate):
            _terminate_resource(terminate, reason=reason)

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


def _provider_response_action(response: object) -> dict[str, Any]:
    """Losslessly project #185's response into #175's provider-response ingress."""

    message = _generation_response_message(response)
    action: dict[str, Any] = {
        "id": getattr(response, "request_id", None),
        "choices": [
            {
                "message": message,
                "finish_reason": getattr(response, "finish_reason", None),
            }
        ],
        "usage": dict(getattr(response, "usage", {}) or {}),
        "backend_metadata": dict(getattr(response, "backend_metadata", {}) or {}),
    }
    for name in (
        "prompt_token_ids",
        "response_token_ids",
        "response_logprobs",
        "provenance",
    ):
        value = getattr(response, name, None)
        if value is not None:
            action[name] = (
                _generation_provenance_record(value) if name == "provenance" else _json_value(value)
            )
    return action


def _generation_response_message(response: object) -> dict[str, Any]:
    content = getattr(response, "content", None)
    if not isinstance(content, str):
        raise TypeError("Generation response content must be a string")
    message: dict[str, Any] = {"role": "assistant", "content": content}
    reasoning = getattr(response, "reasoning_content", None)
    if isinstance(reasoning, str):
        message["reasoning_content"] = reasoning
    raw_calls = getattr(response, "tool_calls", ()) or ()
    if isinstance(raw_calls, (str, bytes)) or not isinstance(raw_calls, Sequence):
        raise TypeError("Generation response tool_calls must be a sequence")
    if raw_calls:
        message["tool_calls"] = [_wire_generation_tool_call(call) for call in raw_calls]
    return message


def _default_continuation_messages(
    response: object, transition: object
) -> tuple[Mapping[str, Any], ...]:
    if bool(getattr(transition, "done", False)):
        return ()
    observation = str(getattr(transition, "observation", "") or "")
    assistant = _generation_response_message(response)
    calls = assistant.get("tool_calls", [])
    metadata = getattr(transition, "metadata", {}) or {}
    request = metadata.get("tool_request") if isinstance(metadata, Mapping) else None
    call_id = request.get("call_id") if isinstance(request, Mapping) else None
    matching = [call for call in calls if call.get("id") == call_id]
    if len(matching) == 1 and isinstance(call_id, str) and call_id:
        assistant["tool_calls"] = matching
        return (
            assistant,
            {"role": "tool", "tool_call_id": call_id, "content": observation},
        )
    assistant.pop("tool_calls", None)
    return (assistant, {"role": "user", "content": observation})


def _validate_continuation_messages(value: object) -> tuple[Mapping[str, Any], ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("Environment continuation_messages must return a sequence")
    messages: list[Mapping[str, Any]] = []
    for message in value:
        if not isinstance(message, Mapping):
            raise TypeError("Environment continuation messages must be mappings")
        messages.append(dict(message))
    return tuple(messages)


# ---- 2. Cross-resource validation -----------------------------------------


@dataclass(frozen=True, slots=True)
class _AgentVerifierSpec:
    role: RoleConfig
    runtime_key: str
    config: AgentVerifierConfig


def _validate_composition_config(
    config: RunConfig,
    *,
    external_runners: dict[str, CliRunner | None] | None = None,
) -> dict[str, _AgentVerifierSpec | None]:
    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    if config.execution.mode == "robotics_evaluation":
        resolved_external_runners: dict[str, CliRunner | None] = {}
        _validate_robotics_evaluation_config(
            config,
            external_runners=resolved_external_runners,
        )
        if external_runners is not None:
            external_runners.update(resolved_external_runners)
        return {}
    resolved_external_runners: dict[str, CliRunner | None] = {}
    for name, resource in config.runtimes.items():
        runner = _validate_runtime_resource(name, resource)
        if resource.type == "external":
            resolved_external_runners[name] = runner
    _validate_environment_resource(config.environment)
    for name, resource in config.verifiers.items():
        _validate_verifier_resource(name, resource, config)

    roles = {role.id: role for role in config.workflow.roles}
    by_target: dict[str, list[RoleConfig]] = {}
    for step in config.workflow.steps:
        if step.kind == "verifier":
            role = roles[step.role]
            by_target.setdefault(role.target, []).append(role)

    resolved: dict[str, _AgentVerifierSpec | None] = {}
    for target, target_roles in by_target.items():
        resource = config.verifiers[target]
        unique_roles = list(dict.fromkeys(target_roles))
        first = unique_roles[0]
        expected_signature = _verifier_role_signature(first)
        for role in unique_roles[1:]:
            if _verifier_role_signature(role) != expected_signature:
                raise ConfigError(
                    f"verifier target {target!r} is shared by conflicting role configurations"
                )
        if resource.type in {"custom", "lean4"}:
            for role in unique_roles:
                _validate_non_agent_verifier_role(role, verifier_type=resource.type)
            resolved[target] = None
            continue
        system_prompt = _validate_agent_verifier_role(first)
        options = _thaw_json(resource.options)
        runtime_key = options["runtime"]
        runtime_model = dict(config.runtimes[runtime_key].options)["model"]
        try:
            verifier_config = AgentVerifierConfig(
                system_prompt=system_prompt,
                input_template=first.input_template or "",
                role=first.id,
                model=first.model or runtime_model,
                tools=first.tools,
                output_format=first.output_format or "",
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                f"verifier role {first.id!r} cannot configure AgentVerifier: {exc}"
            ) from exc
        resolved[target] = _AgentVerifierSpec(
            role=first,
            runtime_key=runtime_key,
            config=verifier_config,
        )
    # This is a semantic fake-backend ambiguity, so classify it as a config
    # error before run_workflow creates a backend.
    _fake_verifier_formats(resolved)
    _validate_environment_requirement(config, resolved)
    _validate_tool_composition(
        config,
        resolved,
        external_runners=resolved_external_runners,
    )
    if external_runners is not None:
        external_runners.update(resolved_external_runners)
    return resolved


def _validate_environment_requirement(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
) -> None:
    """Reject a missing Environment for a native Runtime.

    External runtimes may retain their self-owned tool loop under
    ``environment.type: none`` or route an exclusive bridge through the
    configured Runtime-owned Environment.
    """

    needed = _needed_runtime_keys(config, verifier_specs)
    alphaapollo_runtimes = sorted(
        name for name in needed if config.runtimes[name].type == "alphaapollo"
    )
    if config.environment.type == "none":
        if alphaapollo_runtimes:
            raise ConfigError(
                "environment.type 'none' requires every referenced runtime to own its loop; "
                f"these need an Environment: {alphaapollo_runtimes}"
            )
        return


def _validate_agent_verifier_role(role: RoleConfig) -> str:
    where = f"agent verifier role {role.id!r}"
    system_prompt = _non_empty_string(role.system_prompt, f"{where}.system_prompt")
    if role.input_template is None or not role.input_template.strip():
        raise ConfigError(f"{where}.input_template must be a non-empty string")
    if role.output_format not in {"json", "verdict-line"}:
        raise ConfigError(
            f"{where}.output_format must be 'json' or 'verdict-line', got {role.output_format!r}"
        )
    return system_prompt


def _validate_non_agent_verifier_role(role: RoleConfig, *, verifier_type: str) -> None:
    """Reject AgentVerifier-only role fields for a non-agent Verifier."""

    configured: list[str] = []
    if role.system_prompt is not None:
        configured.append("system_prompt")
    if role.model is not None:
        configured.append("model")
    if role.input_template is not None:
        configured.append("input_template")
    if role.output_format is not None:
        configured.append("output_format")
    if role.tools:
        configured.append("tools")
    if configured:
        raise ConfigError(
            f"{verifier_type} verifier role {role.id!r} cannot configure "
            "AgentVerifier-only fields: "
            f"{configured}"
        )


def _validate_runtime_resource(name: str, resource: ResourceConfig) -> CliRunner | None:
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
    _positive_int(sampling.get("max_tokens", 4096), f"{where}.options.sampling.max_tokens")
    seed = sampling.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ConfigError(f"{where}.options.sampling.seed must be an int or null")
    tool_choice = sampling.get("tool_choice")
    if tool_choice is not None:
        _non_empty_string(tool_choice, f"{where}.options.sampling.tool_choice")
    provider_options = sampling.get("provider_options", {})
    if not isinstance(provider_options, Mapping):
        raise ConfigError(f"{where}.options.sampling.provider_options must be a mapping")
    _validate_backend_options(options["backend"], where=f"{where}.options.backend")
    return None


def _validate_external_runtime_resource(
    resource: ResourceConfig,
    *,
    where: str,
) -> CliRunner | None:
    """Validate one external runtime and resolve its launcher without starting it."""

    options = _closed_options(
        resource.options,
        allowed={
            "agent",
            "model",
            "concurrency",
            "workspace_root",
            "keep_workspaces",
            "reuse_workspace",
            "post_termination_grace_s",
            "launcher",
            "session",
            "tools",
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
    _positive_int(options.get("concurrency", 1), f"{where}.options.concurrency")
    workspace_root = options.get("workspace_root")
    if workspace_root is not None:
        _non_empty_string(workspace_root, f"{where}.options.workspace_root")
    if not isinstance(options.get("keep_workspaces", False), bool):
        raise ConfigError(f"{where}.options.keep_workspaces must be a bool")
    if not isinstance(options.get("reuse_workspace", False), bool):
        raise ConfigError(f"{where}.options.reuse_workspace must be a bool")
    grace = options.get("post_termination_grace_s", 30.0)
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
    if not isinstance(options.get("session", {}), Mapping):
        raise ConfigError(f"{where}.options.session must be a mapping")
    runner = _build_external_cli_runner(
        options.get("launcher"),
        where=f"{where}.options.launcher",
    )
    _configured_runtime_tools(resource, where=where)
    # The session itself is bound in _validate_tool_composition, where the tool
    # grants that shape it are finally known.
    return runner


def _build_external_cli_runner(value: object, *, where: str) -> CliRunner | None:
    """Resolve one closed launcher document and retain its configuration path."""

    from alphaapollo.reasoning.runtime.external.launchers import build_cli_runner

    try:
        return build_cli_runner(_thaw_json(value))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} cannot configure an external CLI launcher: {exc}") from exc


def _external_agents() -> tuple[str, ...]:
    from alphaapollo.reasoning.runtime.external import available_agents

    return available_agents()


def _uses_pi_configured_default(options: Mapping[str, Any]) -> bool:
    """Return whether an external Pi Runtime delegates identity selection to Pi."""

    session = options.get("session", {})
    return (
        options.get("agent") == "pi"
        and isinstance(session, Mapping)
        and session.get("configured_default") is True
    )


def _probe_external_session(
    agent: str,
    options: Mapping[str, Any],
    *,
    runner: CliRunner | None,
    where: str,
) -> None:
    from alphaapollo.reasoning.runtime.external import session_factory

    try:
        session = session_factory(agent, _thaw_json(options), runner=runner)()
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} cannot configure the {agent!r} session: {exc}") from exc
    _shutdown_resources((session,))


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

    from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
        BRIDGE_SERVER_NAME,
        alphaapollo_bridge,
    )

    options = _thaw_json(resource.options)
    session = dict(options.get("session", {}))
    if options["agent"] == "codex_via_pi":
        runtime_model = options["model"]
        session_model = session.get("model")
        if session_model is not None and session_model != runtime_model:
            raise ConfigError(
                f"{where}.options.model and {where}.options.session.model must match for "
                "agent 'codex_via_pi'"
            )
        session["model"] = runtime_model
    if environment_backed:
        agent = options["agent"]
        if agent == "codex":
            if session.get("profile") != _CODEX_ROBOTICS_PROFILE:
                raise ConfigError(
                    f"{where} cannot use an Environment because Codex cannot disable all "
                    "native execution tools; use environment.type 'none', agent "
                    f"'codex_via_pi', or the reviewed app-server profile "
                    f"{_CODEX_ROBOTICS_PROFILE!r}"
                )
            if "mcp_servers" in session:
                raise ConfigError(
                    f"{where}.options.session.mcp_servers is owned by the strict Codex profile"
                )
            session["model"] = options["model"]
            # The Runtime binds the authenticated per-Episode task socket after
            # Environment initialization. The app-server session constructs the
            # sole MCP declaration from that capability; a legacy stdio bridge
            # here would create a second authority and reopen the checkout.
            return session
        if agent == "claude_code":
            native_tools = session.get("tools")
            if native_tools not in (None, (), []):
                raise ConfigError(
                    f"{where}.options.session.tools must be empty when an Environment "
                    "owns external-agent tools"
                )
            session["tools"] = ()
        elif agent in {"pi", "codex_via_pi"}:
            required_mode = "no_builtin" if tool_ids else "none"
            mode = session.get("tool_mode", required_mode)
            if mode != required_mode:
                raise ConfigError(
                    f"{where}.options.session.tool_mode must be {required_mode!r} when an "
                    "Environment owns external-agent tools"
                )
            session["tool_mode"] = mode
            isolation = session.get("isolate_discovery", True)
            if isolation is not True:
                raise ConfigError(
                    f"{where}.options.session.isolate_discovery must be true when an "
                    "Environment owns Pi's tools"
                )
            session["isolate_discovery"] = True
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
    if environment_backed:
        from alphaapollo.reasoning.runtime.external.bridge.environment_socket import (
            ENVIRONMENT_SOCKET_NAME,
        )

        declared[BRIDGE_SERVER_NAME] = alphaapollo_bridge(
            tool_ids=tool_ids,
            environment_socket=ENVIRONMENT_SOCKET_NAME,
        )
    else:
        declared[BRIDGE_SERVER_NAME] = alphaapollo_bridge(tool_ids=tool_ids)
    session["mcp_servers"] = declared
    return session


def _validate_backend_options(value: object, *, where: str) -> None:
    raw = _closed_options(
        value,
        allowed={"type", "options"},
        required={"type"},
        where=where,
    )
    backend_type = raw["type"]
    _non_empty_string(backend_type, f"{where}.type")
    if backend_type not in {"fake", "openai_compatible"}:
        raise ConfigError(
            f"{where}.type must be 'fake' or 'openai_compatible', got {backend_type!r}"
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
        _non_empty_string(
            options.get("feedback", "fake verifier accepted"), f"{where}.options.feedback"
        )
        return
    options = _closed_options(
        raw.get("options", {}),
        allowed={"base_url", "api_key", "max_retries", "timeout", "return_token_ids"},
        required={"base_url"},
        where=f"{where}.options",
    )
    _non_empty_string(options["base_url"], f"{where}.options.base_url")
    _non_empty_string(options.get("api_key", "EMPTY"), f"{where}.options.api_key")
    max_retries = options.get("max_retries", 3)
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ConfigError(f"{where}.options.max_retries must be a non-negative int")
    timeout = options.get("timeout", 300.0)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout must be finite and positive")
    return_token_ids = options.get("return_token_ids", False)
    if not isinstance(return_token_ids, bool):
        raise ConfigError(f"{where}.options.return_token_ids must be a bool")
    if return_token_ids and _canonical_openai_backend_type() is None:
        raise ConfigError(
            f"{where}.options.return_token_ids=true requires the canonical "
            "OpenAICompatibleGenerationBackend from #189; the legacy backend cannot "
            "return token-native generation data"
        )


def _validate_environment_resource(resource: ResourceConfig) -> None:
    if resource.type in {"text_only", "none"}:
        _closed_options(
            resource.options,
            allowed=set(),
            required=set(),
            where="environment.options",
        )
        return
    if resource.type == "circle_packing":
        options = _closed_options(
            resource.options,
            allowed={"sandbox_image", "timeout_s"},
            required=set(),
            where="environment.options",
        )
        _non_empty_string(
            options.get("sandbox_image", "alphaapollo-circle-packing:py311"),
            "environment.options.sandbox_image",
        )
        timeout = options.get("timeout_s", 600.0)
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ConfigError("environment.options.timeout_s must be finite and positive")
        return
    if resource.type == "robotics":
        _validate_robotics_environment_options(resource.options)
        return
    if resource.type != "default":
        raise ConfigError(
            "environment.type must be 'circle_packing', 'default', 'robotics', "
            "'text_only', or 'none', "
            f"got {resource.type!r}"
        )
    options = _closed_options(
        resource.options,
        allowed={
            "max_steps",
            "max_tool_calls",
            "tool_timeout_s",
            "execution_mode",
            "feedback_mode",
            "enable_python_code",
        },
        required=set(),
        where="environment.options",
    )
    max_steps = options.get("max_steps")
    if max_steps is not None:
        _positive_int(max_steps, "environment.options.max_steps")
    max_tool_calls = options.get("max_tool_calls")
    if max_tool_calls is not None:
        _positive_int(max_tool_calls, "environment.options.max_tool_calls")
    timeout = options.get("tool_timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError("environment.options.tool_timeout_s must be finite and positive")
    _non_empty_string(
        options.get("execution_mode", "default"), "environment.options.execution_mode"
    )
    feedback_mode = options.get("feedback_mode", "differentiated")
    _non_empty_string(feedback_mode, "environment.options.feedback_mode")
    if feedback_mode not in {"differentiated", "generic", "missing"}:
        raise ConfigError(
            "environment.options.feedback_mode must be differentiated, generic, or missing"
        )
    enable_python_code = options.get("enable_python_code", False)
    if not isinstance(enable_python_code, bool):
        raise ConfigError("environment.options.enable_python_code must be a bool")


def _validate_verifier_resource(name: str, resource: ResourceConfig, config: RunConfig) -> None:
    where = f"verifier {name!r}"
    if resource.type == "agent":
        options = _closed_options(
            resource.options,
            allowed={"runtime"},
            required={"runtime"},
            where=f"{where}.options",
        )
        runtime = options["runtime"]
        _non_empty_string(runtime, f"{where}.options.runtime")
        if runtime not in config.runtimes:
            raise ConfigError(f"{where} references unknown runtime {runtime!r}")
        return
    if resource.type == "custom":
        options = _closed_options(
            resource.options,
            allowed={"name", "config"},
            required={"name"},
            where=f"{where}.options",
        )
        registered_name = _non_empty_string(options["name"], f"{where}.options.name")
        custom_config = options.get("config", {})
        if not isinstance(custom_config, Mapping):
            raise ConfigError(f"{where}.options.config must be a mapping")
        try:
            get_custom_verifier_factory(registered_name)
        except ValueError as exc:
            raise ConfigError(f"{where}.options.name is invalid: {exc}") from exc
        return
    if resource.type != "lean4":
        raise ConfigError(
            f"{where}.type must be 'agent', 'custom', or 'lean4', got {resource.type!r}"
        )
    options = _closed_options(
        resource.options,
        allowed={"image", "command", "workdir", "timeout_s", "checker_id", "placeholder"},
        required=set(),
        where=f"{where}.options",
    )
    for key, default in (
        ("image", "alphaapollo-lean:v4.24.0"),
        ("workdir", "/workspace"),
        ("checker_id", "reasoning.lean4.kernel"),
        ("placeholder", "{{proof}}"),
    ):
        _non_empty_string(options.get(key, default), f"{where}.options.{key}")
    command = options.get("command", ("lake", "env", "lean"))
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or not command:
        raise ConfigError(f"{where}.options.command must be a non-empty string sequence")
    for item in command:
        _non_empty_string(item, f"{where}.options.command item")
    timeout = options.get("timeout_s", 30.0)
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout_s must be finite and positive")


def _closed_options(
    value: object,
    *,
    allowed: set[str],
    required: set[str],
    where: str,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where} must be a mapping")
    raw = dict(value)
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{where} contains unknown keys: {unknown}")
    missing = sorted(required - set(raw))
    if missing:
        raise ConfigError(f"{where} is missing required keys: {missing}")
    return raw


def _non_empty_string(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty string")
    return value


def _positive_int(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{where} must be a positive int")
    return value


def _verifier_role_signature(role: RoleConfig) -> tuple[object, ...]:
    return (
        role.id,
        role.system_prompt,
        role.model,
        role.tools,
        role.input_template,
        role.output_format,
    )


def _needed_runtime_keys(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
) -> set[str]:
    roles = {role.id: role for role in config.workflow.roles}
    needed = {roles[step.role].target for step in config.workflow.steps if step.kind == "agent"}
    needed.update(spec.runtime_key for spec in verifier_specs.values() if spec is not None)
    return needed


def _fake_verifier_formats(
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
) -> dict[str, dict[str, str]]:
    by_runtime: dict[str, dict[str, str]] = {}
    for spec in verifier_specs.values():
        if spec is None:
            continue
        formats = by_runtime.setdefault(spec.runtime_key, {})
        previous = formats.get(spec.config.system_prompt)
        if previous is not None and previous != spec.config.output_format:
            raise ConfigError(
                "fake backend cannot disambiguate identical verifier system prompts with "
                "different output formats"
            )
        formats[spec.config.system_prompt] = str(spec.config.output_format)
    return by_runtime


def _runtime_tool_ids(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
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
        for tool_id in role.tools:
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
    return tuple(normalized)


def _effective_workflow_config(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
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
        roles.append(replace(role, tools=tuple(dict.fromkeys((*role.tools, *configured)))))
    return replace(config.workflow, roles=tuple(roles))


def _runtime_tool_schemas(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
    runtime_name: str,
) -> tuple[Mapping[str, Any], ...]:
    """Resolve Workflow tool grants through Common's canonical catalog."""

    from alphaapollo.common.execution.tools import ToolCatalog, list_tool_specs

    if config.environment.type == "robotics":
        from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

        catalog = ToolCatalog((*list_tool_specs(include_internal=True), *ROBOTICS_TOOL_SPECS))
    else:
        catalog = ToolCatalog()
    schemas: list[Mapping[str, Any]] = []
    for tool_id in _runtime_tool_ids(config, verifier_specs, runtime_name):
        try:
            spec = catalog.get(tool_id)
        except KeyError as exc:
            raise ConfigError(
                f"runtime {runtime_name!r} references unknown tool {tool_id!r}"
            ) from exc
        if not spec.model_visible:
            raise ConfigError(
                f"runtime {runtime_name!r} tool {tool_id!r} is not a native model tool"
            )
        schemas.append(spec.to_openai_tool())
    return tuple(schemas)


def _validate_tool_composition(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
    *,
    external_runners: Mapping[str, CliRunner | None],
) -> None:
    runtime_names = _needed_runtime_keys(config, verifier_specs)
    native_names = [name for name in runtime_names if config.runtimes[name].type != "external"]
    schemas_by_runtime = {
        name: _runtime_tool_schemas(config, verifier_specs, name) for name in runtime_names
    }
    if config.environment.type in {"circle_packing", "text_only"} and any(
        schemas_by_runtime[name] for name in runtime_names
    ):
        raise ConfigError("tools require environment.type='default'")
    if config.environment.type == "robotics":
        from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

        allowed = {spec.tool_id for spec in ROBOTICS_TOOL_SPECS}
        for name in runtime_names:
            unsupported = sorted(set(_runtime_tool_ids(config, verifier_specs, name)) - allowed)
            if unsupported:
                raise ConfigError(
                    f"runtime {name!r} grants non-robotics tools to RobotEnvironment: {unsupported}"
                )
    for name in native_names:
        sampling = dict(_thaw_json(config.runtimes[name].options).get("sampling", {}))
        if sampling.get("tool_choice") is not None and not schemas_by_runtime[name]:
            raise ConfigError(f"runtime {name!r}.options.sampling.tool_choice requires role tools")
    for name in runtime_names:
        resource = config.runtimes[name]
        if resource.type != "external":
            continue
        where = f"runtimes.{name}"
        # Session keywords belong to the selected agent, and a bridged session
        # is shaped by the grants resolved above, so bind it here: a typo or an
        # agent that cannot serve the requested tools is a configuration error,
        # not a TypeError at the first subprocess.
        _probe_external_session(
            _thaw_json(resource.options)["agent"],
            _external_session_options(
                resource,
                _runtime_tool_ids(config, verifier_specs, name),
                where=where,
                environment_backed=config.environment.type != "none",
            ),
            runner=external_runners[name],
            where=f"{where}.options.session",
        )


# ---- 3. Construction ------------------------------------------------------


def _build_runtime(
    name: str,
    resource: ResourceConfig,
    *,
    environment_factory: Any,
    verifier_formats: Mapping[str, str],
    tools: Sequence[Mapping[str, Any]],
    tool_ids: Sequence[str] = (),
    external_runner: CliRunner | None = None,
    external_session_overrides: Mapping[str, Any] | None = None,
) -> tuple[object, object | None]:
    options = _thaw_json(resource.options)
    if resource.type == "external":
        return (
            _build_external_runtime(
                resource,
                options,
                tool_ids,
                environment_factory=environment_factory,
                runner=external_runner,
                session_overrides=external_session_overrides,
                where=f"runtimes.{name}",
            ),
            None,
        )
    backend = _build_backend(options["backend"], verifier_formats=verifier_formats)
    sampling = dict(options.get("sampling", {}))
    try:
        runtime = AlphaApolloAgentRuntime(
            backend,
            model=options["model"],
            environment_factory=environment_factory,
            temperature=float(sampling.get("temperature", 0.6)),
            max_tokens=sampling.get("max_tokens", 4096),
            top_p=float(sampling.get("top_p", 1.0)),
            max_turns=options.get("max_turns", 6),
            seed=sampling.get("seed"),
            tools=tools,
            tool_choice=sampling.get("tool_choice"),
            provider_options=sampling.get("provider_options", {}),
            image_history_messages=options.get("image_history_messages"),
        )
    except BaseException:
        _shutdown_resources((backend,))
        raise
    return runtime, backend


def _build_external_runtime(
    resource: ResourceConfig,
    options: Mapping[str, Any],
    tool_ids: Sequence[str],
    *,
    environment_factory: Any = None,
    runner: CliRunner | None = None,
    session_overrides: Mapping[str, Any] | None = None,
    where: str,
) -> object:
    from alphaapollo.reasoning.runtime.external import session_factory
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

    agent = options["agent"]
    strict_task_socket = (
        environment_factory is not None
        and agent == _CODEX_ROBOTICS_AGENT
        and isinstance(options.get("session"), Mapping)
        and options["session"].get("profile") == _CODEX_ROBOTICS_PROFILE
    )
    session_options = _external_session_options(
        resource,
        tool_ids,
        where=where,
        environment_backed=environment_factory is not None,
    )
    if session_overrides is not None:
        if not strict_task_socket or not isinstance(session_overrides, Mapping):
            raise TypeError("external session overrides require the reviewed task-socket profile")
        overlap = set(session_options) & set(session_overrides)
        if overlap:
            raise ValueError(
                f"external session overrides cannot replace configured fields: {sorted(overlap)}"
            )
        session_options.update(_thaw_json(session_overrides))
    return ExternalAgentRuntime(
        session_factory(
            agent,
            session_options,
            runner=runner,
        ),
        agent=agent,
        model=options["model"],
        workspace_root=options.get("workspace_root"),
        keep_workspaces=options.get("keep_workspaces", False),
        reuse_workspace=options.get("reuse_workspace", False),
        concurrency=options.get("concurrency", 1),
        environment_factory=environment_factory,
        environment_capability_transport=("mcp_task_socket" if strict_task_socket else "legacy"),
        environment_tool_ids=(tool_ids if strict_task_socket else ()),
        environment_task_socket_public_path=(
            _CODEX_TASK_SOCKET_PUBLIC_PATH if strict_task_socket else None
        ),
        post_termination_grace_s=options.get("post_termination_grace_s", 30.0),
    )


def _build_backend(value: object, *, verifier_formats: Mapping[str, str]) -> object:
    raw = _thaw_json(value)  # semantic validation has already required a mapping
    backend_type = raw["type"]
    options = dict(raw.get("options", {}))
    if backend_type == "fake":
        return _FakeBackend(
            verifier_formats=verifier_formats,
            text=options.get("text"),
            verdict=options.get("verdict", "pass"),
            feedback=options.get("feedback", "fake verifier accepted"),
        )
    canonical_backend_type = _canonical_openai_backend_type()
    return _OwnedGenerationBackend(
        canonical_backend_type(
            base_url=options["base_url"],
            api_key=options.get("api_key", "EMPTY"),
            max_retries=options.get("max_retries", 3),
            timeout=float(options.get("timeout", 300.0)),
            return_token_ids=options.get("return_token_ids", False),
        )
    )


def _canonical_openai_backend_type() -> Any:
    from alphaapollo.common.generation import OpenAICompatibleGenerationBackend

    return OpenAICompatibleGenerationBackend


def _environment_factory(resource: ResourceConfig) -> Any:
    options = _thaw_json(resource.options)

    def create(task: object) -> _OwnedEnvironment:
        if resource.type == "none":
            raise ConfigError(
                "environment.type 'none' was selected, but a runtime asked for an Environment"
            )
        if resource.type == "text_only":
            environment: object = _TextOnlyEnvironment()
        elif resource.type == "circle_packing":
            from alphaapollo.common.environment.circle_packing import CirclePackingEnvironment

            environment = CirclePackingEnvironment(
                sandbox_image=options.get("sandbox_image", "alphaapollo-circle-packing:py311"),
                timeout_s=options.get("timeout_s", 600.0),
            )
        elif resource.type == "robotics":
            environment = _robotics_environment(task, options)
        else:
            from alphaapollo.common.environment.default import (
                DefaultEnvironment,
                TextOnlyToolBridge,
            )
            from alphaapollo.common.execution.tools import INTERNAL_PYTHON_TOOL_ID

            allowed_tools = list(getattr(task, "tools", ()) or ())
            if options.get("enable_python_code", False):
                allowed_tools.append(INTERNAL_PYTHON_TOOL_ID)
            allowed_tools = list(dict.fromkeys(allowed_tools))
            if allowed_tools:
                from alphaapollo.common.environment.default import GatewayToolBridge
                from alphaapollo.common.execution import ExecutionRuntime, ToolGateway

                tool_bridge = GatewayToolBridge(
                    ToolGateway(runtime=ExecutionRuntime()),
                    max_tool_calls=options.get("max_tool_calls"),
                    allowed_tool_ids=allowed_tools,
                )
            else:
                tool_bridge = TextOnlyToolBridge()

            # ``DefaultEnvironment.grader_id`` is deliberately not wired here.
            # It makes the Environment produce reward from the gold answer, which
            # puts gold inside the process running the model -- a training
            # affordance, and the opposite of what this package guarantees. So
            # ``_validate_environment_resource`` does not list ``grader_id`` among
            # the accepted ``environment.options`` at all, with or without a
            # ``scoring`` block, and passing it through here would be reading a key
            # that composition has already refused. Granting it later is a
            # deliberate change that has to answer the leak question first.
            environment = DefaultEnvironment(
                tool_bridge=tool_bridge,
                max_steps=options.get("max_steps"),
                tool_timeout_s=options.get("tool_timeout_s"),
                execution_mode=options.get("execution_mode", "default"),
                feedback_mode=options.get("feedback_mode", "differentiated"),
            )
        wrapped = _OwnedEnvironment(environment)
        return wrapped

    return create


def _build_verifier(
    resource: ResourceConfig,
    spec: _AgentVerifierSpec | None,
    runtimes: Mapping[str, object],
) -> tuple[object, tuple[object, ...]]:
    if resource.type == "agent":
        assert spec is not None
        return AgentVerifier(runtimes[spec.runtime_key], spec.config), ()  # type: ignore[arg-type]
    options = _thaw_json(resource.options)
    if resource.type == "custom":
        return create_custom_verifier(options["name"], options.get("config", {})), ()
    runner = SandboxLean4Runner(
        image=options.get("image", "alphaapollo-lean:v4.24.0"),
        command=tuple(options.get("command", ("lake", "env", "lean"))),
        workdir=options.get("workdir", "/workspace"),
        timeout_s=float(options.get("timeout_s", 30.0)),
    )
    manager = getattr(runner, "_sandbox_manager", None)
    dependencies = (runner,) if manager is None else (manager, runner)
    try:
        source_builder = TemplateLean4SourceBuilder(
            placeholder=options.get("placeholder", "{{proof}}")
        )
        verifier = Lean4Verifier(
            runner,
            source_builder=source_builder,
            checker_id=options.get("checker_id", "reasoning.lean4.kernel"),
        )
        return verifier, dependencies
    except BaseException:
        _shutdown_resources(dependencies)
        raise


def _shutdown_resources(resources: Sequence[object]) -> BaseException | None:
    first_error: BaseException | None = None
    seen: set[int] = set()
    for resource in reversed(tuple(resources)):
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))
        for method_name in ("terminate", "close"):
            method = getattr(resource, method_name, None)
            if not callable(method):
                continue
            try:
                if method_name == "terminate":
                    _terminate_resource(method)
                else:
                    method()
            except BaseException as exc:
                first_error = first_error or exc
    return first_error


def _terminate_resource(method: Any, *, reason: str = "workflow_shutdown") -> None:
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        method(reason)
        return
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    if positional or has_varargs:
        method(reason)
    else:
        method()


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


# ---- 4. Lifecycle and entry points ----------------------------------------


@dataclass(slots=True)
class ExecutionResources:
    """One fully constructed and lifecycle-owned Workflow execution context."""

    workflow: Workflow
    runtimes: Mapping[str, object]
    verifiers: Mapping[str, object]
    _owned: tuple[object, ...]
    _closed: bool = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error = _shutdown_resources(self._owned)
        if error is not None:
            raise error

    def __enter__(self) -> ExecutionResources:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        try:
            self.close()
        except BaseException:
            if exc is None:
                raise
        return False


def validate_composition_config(config: RunConfig) -> None:
    """Validate all cross-resource contracts without retaining private specs."""

    _validate_composition_config(config)


def compose_resources(config: RunConfig) -> ExecutionResources:
    """Resolve one validated config into owned Runtime and Verifier registries."""

    if config.execution.mode != "workflow":
        raise ConfigError("compose_resources is defined only for Workflow execution")
    # Resolve launchers once so the validation probe and the retained session
    # factory cannot diverge on configuration or runner identity.
    external_runners: dict[str, CliRunner | None] = {}
    verifier_specs = _validate_composition_config(
        config,
        external_runners=external_runners,
    )
    workflow = Workflow.from_config(_effective_workflow_config(config, verifier_specs))
    owned: list[object] = []
    try:
        environment_factory = _environment_factory(config.environment)
        needed_runtime_keys = _needed_runtime_keys(config, verifier_specs)
        runtimes: dict[str, object] = {}
        verifier_formats = _fake_verifier_formats(verifier_specs)
        for name in sorted(needed_runtime_keys):
            runtime, backend = _build_runtime(
                name,
                config.runtimes[name],
                environment_factory=(
                    None if config.environment.type == "none" else environment_factory
                ),
                verifier_formats=verifier_formats.get(name, {}),
                tools=_runtime_tool_schemas(config, verifier_specs, name),
                tool_ids=_runtime_tool_ids(config, verifier_specs, name),
                external_runner=external_runners.get(name),
            )
            owned.extend((backend, runtime))
            runtimes[name] = runtime

        verifiers: dict[str, object] = {}
        for name, spec in verifier_specs.items():
            resource = config.verifiers[name]
            verifier, dependencies = _build_verifier(resource, spec, runtimes)
            owned.extend(dependencies)
            owned.append(verifier)
            verifiers[name] = verifier
    except BaseException:
        _shutdown_resources(owned)
        raise
    return ExecutionResources(
        workflow=workflow,
        runtimes=runtimes,
        verifiers=verifiers,
        _owned=tuple(owned),
    )


# ---- Robotics evaluation resource composition -------------------------------


def _validate_evaluation_profile_ownership(config: RunConfig) -> None:
    """Reject Profile-owned values outside the Profile before any constructor runs."""

    conflicts: list[str] = []

    def visit(value: object, path: str, *, runtime_options: bool = False) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                child = f"{path}.{key}"
                # Agent sampling seed is model randomness, not the Profile's
                # NumPy/Simulator seed. Keep the semantic path distinction
                # instead of banning every mapping key spelled ``seed``.
                if key in _PROFILE_OWNED_OPTION_KEYS and not (
                    runtime_options and path.endswith(".sampling") and key == "seed"
                ):
                    conflicts.append(child)
                visit(item, child, runtime_options=runtime_options)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            for index, item in enumerate(value):
                visit(item, f"{path}[{index}]", runtime_options=runtime_options)

    visit(_thaw_json(config.environment.options), "environment.options")
    for name, resource in config.runtimes.items():
        visit(
            _thaw_json(resource.options),
            f"runtimes.{name}.options",
            runtime_options=True,
        )
    for name in ("deployment", "driver"):
        resource = getattr(config, name)
        if resource is not None:
            visit(_thaw_json(resource.options), f"{name}.options")
    if conflicts:
        raise ConfigError(
            "evaluation Profile is the only authority for benchmark semantics; remove "
            f"conflicting fields: {sorted(conflicts)}"
        )


def _openpi_adapter_for_benchmark(
    benchmark: str,
) -> tuple[OpenPIAdapterIdentity, OpenPIAdapterFactory]:
    """The pinned OpenPI adapter (identity, class) a benchmark evaluates with."""

    from alphaapollo.common.generation.vla import (
        LIBERO_OPENPI_ADAPTER_IDENTITY,
        ROBOCASA_OPENPI_ADAPTER_IDENTITY,
        LiberoOpenPIAdapter,
        RoboCasaOpenPIAdapter,
    )

    selected = {
        "libero": (LIBERO_OPENPI_ADAPTER_IDENTITY, LiberoOpenPIAdapter),
        "liberopro": (LIBERO_OPENPI_ADAPTER_IDENTITY, LiberoOpenPIAdapter),
        "robocasa": (ROBOCASA_OPENPI_ADAPTER_IDENTITY, RoboCasaOpenPIAdapter),
    }.get(benchmark)
    if selected is None:
        raise ConfigError(
            f"robotics evaluation has no pinned OpenPI adapter for benchmark {benchmark!r}"
        )
    return selected


def _validate_robotics_evaluation_config(
    config: RunConfig,
    *,
    external_runners: dict[str, CliRunner | None] | None = None,
) -> None:
    _validate_evaluation_profile_ownership(config)
    profile = config.evaluation_profile
    assert profile is not None
    if config.execution.scope == "formal" and not profile.formal_suite_names:
        raise ConfigError(
            "formal robotics evaluation requires at least one Profile Suite with formal_score=true"
        )
    official_resolution = {
        "libero": (256, 256),
        "liberopro": (256, 256),
        # RoboCasa365's official eval render resolution: the reference-fork
        # eval builds envs through the GR00T-convention gym wrapper, which
        # hardcodes 256x256 (UPSTREAM.md records the adjudication).
        "robocasa": (256, 256),
    }.get(profile.benchmark)
    if official_resolution is None:
        raise ConfigError(
            f"robotics evaluation has no official render resolution for benchmark "
            f"{profile.benchmark!r}"
        )
    if (profile.camera_height, profile.camera_width) != official_resolution:
        raise ConfigError(
            "robotics evaluation cannot enact a custom render resolution; "
            f"evaluation_profile.camera_height and camera_width for benchmark "
            f"{profile.benchmark!r} must both be {official_resolution[0]}"
        )
    if config.environment.type != "robotics":
        raise ConfigError("robotics_evaluation requires environment.type='robotics'")
    options = _closed_options(
        config.environment.options,
        allowed={"backend", "artifact_root"},
        required={"backend"},
        where="environment.options",
    )
    _validate_robotics_backend(options["backend"], artifact_root=options.get("artifact_root"))
    assert config.driver is not None
    driver_type = config.driver.type
    backend = _nested_resource(options["backend"], where="environment.options.backend")
    if driver_type == "fake":
        _fake_evaluation_method_spec(config.driver)
        if backend.type != "fake":
            raise ConfigError("fake robotics evaluation requires a fake Backend")
        if config.execution.scope != "diagnostic":
            raise ConfigError("fake robotics evaluation can only request diagnostic scope")
        return

    if backend.type not in {"libero", "robocasa"}:
        raise ConfigError(
            f"robotics evaluation {driver_type} driver requires a LIBERO or RoboCasa "
            f"Backend, got {backend.type!r}"
        )
    if profile.invalid_episode_retries != 0:
        raise ConfigError(
            "real robotics evaluation requires "
            "evaluation_profile.invalid_episode_retries=0 because the current Backend "
            "cannot replay the same seeded task environment for an invalid retry"
        )
    adapter_identity = _openpi_adapter_for_benchmark(profile.benchmark)[0]
    if profile.prediction_horizon != adapter_identity.native_action_chunk_size:
        raise ConfigError(
            "evaluation_profile.prediction_horizon must match the "
            f"{profile.benchmark!r} OpenPI adapter native chunk size "
            f"{adapter_identity.native_action_chunk_size}"
        )
    if options.get("artifact_root") is None:
        raise ConfigError("real robotics evaluation requires environment.options.artifact_root")
    if config.execution.concurrency != 1:
        raise ConfigError("real robotics evaluation requires execution.concurrency=1")
    if config.execution.resume:
        raise ConfigError("real robotics evaluation requires execution.resume=false")
    coverage = config.execution.coverage
    assert coverage is not None
    if config.execution.scope == "formal" and (
        coverage.suites != profile.formal_suite_names
        or coverage.tasks != "all"
        or coverage.rollouts != "all"
    ):
        raise ConfigError(
            "formal robotics evaluation requires the complete formal Profile Suite, Task, and "
            "rollout coverage"
        )
    if config.deployment is None:
        raise ConfigError(f"robotics evaluation {driver_type} driver requires deployment")
    _openpi_deployment_spec(config.deployment, adapter_identity=adapter_identity)

    if driver_type == "direct":
        _closed_options(
            config.driver.options,
            allowed=set(),
            required=set(),
            where="driver.options",
        )
        return

    if driver_type != "agent":  # RunConfig normally rejects this first.
        raise ConfigError("robotics evaluation driver.type must be fake, direct, or agent")
    driver_options = _closed_options(
        config.driver.options,
        allowed={
            "runtime",
            "system_prompt",
            "max_turns",
            "max_vla_actions",
            "tool_timeout_s",
            "perception",
        },
        required={"runtime", "system_prompt"},
        where="driver.options",
    )
    runtime_name = _non_empty_string_value(driver_options["runtime"], "driver.options.runtime")
    _non_empty_string(driver_options["system_prompt"], "driver.options.system_prompt")
    max_vla_actions = driver_options.get("max_vla_actions", 25)
    _positive_int(max_vla_actions, "driver.options.max_vla_actions")
    if max_vla_actions > 100:
        raise ConfigError("driver.options.max_vla_actions must be <= 100")
    tool_timeout = driver_options.get("tool_timeout_s")
    if tool_timeout is not None:
        _positive_finite_number(tool_timeout, "driver.options.tool_timeout_s")
    driver_max_turns = driver_options.get("max_turns")
    if driver_max_turns is not None:
        _positive_int(driver_max_turns, "driver.options.max_turns")

    runtime = config.runtimes[runtime_name]
    if runtime.type not in {"alphaapollo", "external"}:
        raise ConfigError("robotics Agent runtime.type must be 'alphaapollo' or 'external'")
    if runtime.type != "external" and driver_max_turns is not None:
        raise ConfigError(
            "driver.options.max_turns is reserved for a frozen external-agent condition; "
            "AlphaApollo runtimes own their turn limit"
        )
    external_runner = _validate_runtime_resource(runtime_name, runtime)
    runtime_options = _thaw_json(runtime.options)
    tools = _configured_runtime_tools(runtime, where=f"runtime {runtime_name!r}")
    try:
        granted = validate_evaluation_tool_ids(tools)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"runtime {runtime_name!r}.options.tools is invalid: {exc}") from exc
    # Perception is an Agent-method capability, not a shared evaluation
    # service, so it is configured on the driver. Cross-check both directions
    # here rather than at construction: a grant with no provider would
    # otherwise fail at the first call, mid-episode.
    perception = driver_options.get("perception")
    granted_perception = sorted(set(granted) & frozenset(PERCEPTION_TOOL_IDS))
    if granted_perception and perception is None:
        raise ConfigError(
            f"runtime {runtime_name!r}.options.tools grants {granted_perception}, which "
            "requires driver.options.perception"
        )
    if perception is not None:
        if not granted_perception:
            raise ConfigError(
                "driver.options.perception is configured but no perception tool is granted; "
                f"add one of {sorted(frozenset(PERCEPTION_TOOL_IDS))} to runtime "
                f"{runtime_name!r}.options.tools or remove the provider"
            )
        _validate_robotics_provider(
            perception,
            kind="perception",
            where="driver.options.perception",
            require_model=True,
        )
    if runtime.type == "external" and runtime_options["agent"] == "pi":
        if config.execution.scope != "diagnostic":
            raise ConfigError("configured-default Pi robotics runs are diagnostic-only")
        if driver_max_turns is not None:
            raise ConfigError("configured-default Pi robotics cannot set driver.options.max_turns")
        if not _uses_pi_configured_default(runtime_options):
            raise ConfigError(
                "external Pi robotics currently requires session.configured_default=true"
            )
        if runtime_options["model"] != _PI_CONFIGURED_DEFAULT_LABEL:
            raise ConfigError(
                "configured-default Pi robotics requires model 'pi-configured-default'"
            )
        if runtime_options.get("concurrency", 1) != 1:
            raise ConfigError("configured-default Pi robotics runtime concurrency must be 1")
        if external_runner is not None:
            raise ConfigError(
                "configured-default Pi robotics requires the host launcher used by its preflight"
            )
        if runtime_options.get("workspace_root") is not None:
            raise ConfigError("configured-default Pi robotics cannot set a custom workspace_root")
        if runtime_options.get("keep_workspaces", False):
            raise ConfigError("configured-default Pi robotics cannot keep task workspaces")
        if runtime_options.get("reuse_workspace", False):
            raise ConfigError("configured-default Pi robotics cannot reuse task workspaces")
        if granted != _PI_CONFIGURED_DEFAULT_TOOLS:
            raise ConfigError(
                "configured-default Pi robotics requires exactly the tools ['vla_act', 'finish']"
            )
        if config.memory is not None:
            raise ConfigError("configured-default Pi robotics cannot configure Agent memory")
        coverage = config.execution.coverage
        assert coverage is not None
        if (
            not isinstance(coverage.tasks, tuple)
            or len(coverage.tasks) != 1
            or not isinstance(coverage.rollouts, tuple)
            or len(coverage.rollouts) != 1
        ):
            raise ConfigError(
                "configured-default Pi robotics requires exactly one task and one rollout"
            )
        session = _closed_options(
            runtime_options.get("session", {}),
            allowed={"configured_default", "image_history_messages", "timeout_s"},
            required={"configured_default", "image_history_messages", "timeout_s"},
            where=f"runtime {runtime_name!r}.options.session",
        )
        if session["configured_default"] is not True:
            raise ConfigError(
                "configured-default Pi robotics requires session.configured_default=true"
            )
        _positive_finite_number(
            session["timeout_s"],
            f"runtime {runtime_name!r}.options.session.timeout_s",
        )
        _positive_int(
            session["image_history_messages"],
            f"runtime {runtime_name!r}.options.session.image_history_messages",
        )
        if session["image_history_messages"] != 2:
            raise ConfigError(
                "configured-default Pi robotics requires session.image_history_messages=2"
            )
        return
    sampling = runtime_options.get("sampling", {})
    if isinstance(sampling, Mapping) and sampling.get("provider_options"):
        raise ConfigError(
            "robotics Agent runtime sampling.provider_options must be empty so the resolved "
            "method identity cannot omit provider-specific result-affecting fields"
        )
    if runtime.type == "external":
        if runtime_options["agent"] != _CODEX_ROBOTICS_AGENT:
            raise ConfigError(
                "external robotics evaluation requires the reviewed agent 'codex' "
                "or configured-default agent 'pi'"
            )
        _validate_codex_robotics_runtime(
            config,
            runtime_name=runtime_name,
            runtime_options=runtime_options,
            driver_options=driver_options,
            tools=tools,
            runner=external_runner,
        )
        if external_runners is not None:
            external_runners[runtime_name] = external_runner


def _validate_codex_robotics_runtime(
    config: RunConfig,
    *,
    runtime_name: str,
    runtime_options: Mapping[str, Any],
    driver_options: Mapping[str, Any],
    tools: Sequence[str],
    runner: CliRunner | None,
) -> None:
    """Validate the one reviewed native-Codex robotics condition.

    This is deliberately a frozen evaluation profile, not a general Codex
    configuration surface. In particular, the provider URL and credential are
    host-only inputs and the Bubblewrap child receives no forwarded environment
    variables or path-selected runtime assets.
    """

    where = f"runtime {runtime_name!r}"
    if config.execution.scope != "diagnostic":
        raise ConfigError("external Codex robotics runs are diagnostic-only")
    if config.memory is not None:
        raise ConfigError("external Codex robotics cannot configure Agent memory")
    if runtime_options["agent"] != _CODEX_ROBOTICS_AGENT:
        raise ConfigError("external robotics evaluation requires agent 'codex' or 'pi'")
    if runtime_options["model"] != _CODEX_ROBOTICS_MODEL:
        raise ConfigError(f"external Codex robotics requires model {_CODEX_ROBOTICS_MODEL!r}")
    if runtime_options.get("concurrency", 1) != 1:
        raise ConfigError("external Codex robotics runtime concurrency must be 1")
    if runtime_options.get("post_termination_grace_s") != (
        _CODEX_ROBOTICS_POST_TERMINATION_GRACE_S
    ):
        raise ConfigError(
            "external Codex robotics requires post_termination_grace_s="
            f"{int(_CODEX_ROBOTICS_POST_TERMINATION_GRACE_S)}"
        )
    if runtime_options.get("workspace_root") is not None:
        raise ConfigError("external Codex robotics cannot set a custom workspace_root")
    if runtime_options.get("keep_workspaces", False):
        raise ConfigError("external Codex robotics cannot keep task workspaces")
    if runtime_options.get("reuse_workspace", False):
        raise ConfigError("external Codex robotics cannot reuse task workspaces")
    if driver_options.get("max_turns") != _CODEX_ROBOTICS_MAX_TURNS:
        raise ConfigError(
            f"external Codex robotics requires driver.options.max_turns={_CODEX_ROBOTICS_MAX_TURNS}"
        )
    if driver_options.get("max_vla_actions") != _CODEX_ROBOTICS_MAX_VLA_ACTIONS:
        raise ConfigError(
            "external Codex robotics requires driver.options.max_vla_actions="
            f"{_CODEX_ROBOTICS_MAX_VLA_ACTIONS}"
        )
    if driver_options.get("tool_timeout_s") != _CODEX_ROBOTICS_ENVIRONMENT_TOOL_TIMEOUT_S:
        raise ConfigError(
            "external Codex robotics requires driver.options.tool_timeout_s="
            f"{int(_CODEX_ROBOTICS_ENVIRONMENT_TOOL_TIMEOUT_S)}"
        )
    if tuple(tools) != _CODEX_ROBOTICS_TOOL_IDS:
        raise ConfigError(
            f"{where}.options.tools must exactly match the reviewed Codex robotics grant "
            f"{list(_CODEX_ROBOTICS_TOOL_IDS)}"
        )
    _validate_codex_robotics_perception(driver_options.get("perception"))

    from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import BubblewrapCliRunner

    launcher = runtime_options.get("launcher")
    if not isinstance(launcher, Mapping) or launcher.get("type") != "bubblewrap":
        raise ConfigError("external Codex robotics requires launcher.type='bubblewrap'")
    launcher_options = launcher.get("options", {})
    if not isinstance(launcher_options, Mapping):
        raise ConfigError("external Codex robotics requires launcher.options to be a mapping")
    if launcher_options.get("network", "none") != "none":
        raise ConfigError("external Codex robotics requires launcher.options.network='none'")
    if tuple(launcher_options.get("pass_env", ())) != ():
        raise ConfigError("external Codex robotics cannot forward host environment variables")
    if dict(launcher_options.get("runtime_assets", {})) != {}:
        raise ConfigError(
            "external Codex robotics runtime assets come only from the verified release manifest"
        )
    if launcher_options.get("max_output_bytes") != _CODEX_ROBOTICS_MAX_OUTPUT_BYTES:
        raise ConfigError(
            "external Codex robotics requires launcher.options.max_output_bytes="
            f"{_CODEX_ROBOTICS_MAX_OUTPUT_BYTES}"
        )
    if not isinstance(runner, BubblewrapCliRunner) or not runner.strict:
        raise ConfigError("external Codex robotics requires a strict Bubblewrap runner")

    session = _closed_options(
        runtime_options.get("session", {}),
        allowed={
            "profile",
            "auth_mode",
            "timeout_s",
            "reasoning_effort",
            "release_manifest",
            "release_root",
            "provider",
        },
        required={
            "profile",
            "auth_mode",
            "timeout_s",
            "reasoning_effort",
            "release_manifest",
            "release_root",
            "provider",
        },
        where=f"{where}.options.session",
    )
    if session["profile"] != _CODEX_ROBOTICS_PROFILE:
        raise ConfigError(
            f"external Codex robotics requires session.profile={_CODEX_ROBOTICS_PROFILE!r}"
        )
    auth_mode = session["auth_mode"]
    if not isinstance(auth_mode, str) or auth_mode not in _CODEX_ROBOTICS_AUTH_MODES:
        raise ConfigError(
            "external Codex robotics requires session.auth_mode to be exactly "
            "'api_key' or 'subscription'"
        )
    if (
        _positive_finite_number(session["timeout_s"], f"{where}.options.session.timeout_s")
        != _CODEX_ROBOTICS_SESSION_TIMEOUT_S
    ):
        raise ConfigError(
            "external Codex robotics requires session.timeout_s="
            f"{int(_CODEX_ROBOTICS_SESSION_TIMEOUT_S)}"
        )
    if session["reasoning_effort"] != _CODEX_ROBOTICS_REASONING_EFFORT:
        raise ConfigError(
            "external Codex robotics requires session.reasoning_effort="
            f"{_CODEX_ROBOTICS_REASONING_EFFORT!r}"
        )
    _absolute_non_root_path(
        session["release_manifest"],
        where=f"{where}.options.session.release_manifest",
    )
    _absolute_non_root_path(
        session["release_root"],
        where=f"{where}.options.session.release_root",
    )
    _validate_codex_provider(
        session["provider"],
        auth_mode=auth_mode,
        where=f"{where}.options.session.provider",
    )


def _absolute_non_root_path(value: object, *, where: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be a non-empty absolute path")
    path = Path(value)
    if not path.is_absolute() or path == Path(path.anchor):
        raise ConfigError(f"{where} must be a non-root absolute path")
    return path


def _validate_codex_provider(value: object, *, auth_mode: object, where: str) -> None:
    if auth_mode == "api_key":
        provider = _closed_options(
            value,
            allowed={"base_url", "api_key_env", "endpoint_identity", "request_timeout_s"},
            required={"base_url", "api_key_env", "endpoint_identity", "request_timeout_s"},
            where=where,
        )
    elif auth_mode == "subscription":
        provider = _closed_options(
            value,
            allowed={
                "credential_source",
                "auth_file",
                "endpoint_identity",
                "request_timeout_s",
            },
            required={
                "credential_source",
                "auth_file",
                "endpoint_identity",
                "request_timeout_s",
            },
            where=where,
        )
    else:
        raise ConfigError(
            "external Codex robotics requires session.auth_mode to be exactly "
            "'api_key' or 'subscription'"
        )
    if (
        _positive_finite_number(
            provider["request_timeout_s"],
            f"{where}.request_timeout_s",
        )
        != _CODEX_ROBOTICS_PROVIDER_TIMEOUT_S
    ):
        raise ConfigError(
            f"{where}.request_timeout_s must be {int(_CODEX_ROBOTICS_PROVIDER_TIMEOUT_S)}"
        )
    if auth_mode == "api_key":
        _validate_codex_api_key_provider(provider, where=where)
    else:
        _validate_codex_subscription_provider(provider, where=where)


def _validate_codex_api_key_provider(provider: Mapping[str, Any], *, where: str) -> None:
    base_url = provider["base_url"]
    try:
        parsed = urlsplit(base_url) if isinstance(base_url, str) else None
        port = None if parsed is None else parsed.port
    except ValueError as exc:
        raise ConfigError(f"{where}.base_url must be an HTTP(S) URL without credentials") from exc
    if (
        parsed is None
        or parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or (port is not None and port <= 0)
        or parsed.path.rstrip("/") != "/v1"
        or parsed.query
        or parsed.fragment
        or (parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "::1", "localhost"})
    ):
        raise ConfigError(
            f"{where}.base_url must be an HTTPS /v1 URL (or an HTTP loopback /v1 URL) "
            "without credentials"
        )
    if provider["api_key_env"] != _CODEX_ROBOTICS_PROVIDER_KEY_ENV:
        raise ConfigError(f"{where}.api_key_env must be {_CODEX_ROBOTICS_PROVIDER_KEY_ENV!r}")
    api_key = os.environ.get(_CODEX_ROBOTICS_PROVIDER_KEY_ENV)
    if api_key is None or not api_key.strip():
        raise ConfigError(
            "external Codex robotics requires non-empty host environment variable "
            f"{_CODEX_ROBOTICS_PROVIDER_KEY_ENV}"
        )
    if provider["endpoint_identity"] != _CODEX_ROBOTICS_API_KEY_ENDPOINT_IDENTITY:
        raise ConfigError(
            f"{where}.endpoint_identity must be {_CODEX_ROBOTICS_API_KEY_ENDPOINT_IDENTITY!r}"
        )


def _validate_codex_subscription_provider(
    provider: Mapping[str, Any],
    *,
    where: str,
) -> None:
    from alphaapollo.reasoning.runtime.external.agents._codex.subscription import (
        CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY,
        SubscriptionCredentialError,
        probe_subscription_auth_file,
    )

    if provider["credential_source"] != _CODEX_ROBOTICS_SUBSCRIPTION_CREDENTIAL_SOURCE:
        raise ConfigError(
            f"{where}.credential_source must be {_CODEX_ROBOTICS_SUBSCRIPTION_CREDENTIAL_SOURCE!r}"
        )
    if provider["endpoint_identity"] != CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY:
        raise ConfigError(
            f"{where}.endpoint_identity must be {CHATGPT_SUBSCRIPTION_ENDPOINT_IDENTITY!r}"
        )
    auth_file = _absolute_non_root_path(provider["auth_file"], where=f"{where}.auth_file")
    try:
        probe_subscription_auth_file(auth_file)
    except (OSError, SubscriptionCredentialError, TypeError, ValueError):
        raise ConfigError(
            "external Codex subscription could not validate its secure host auth file"
        ) from None


def _validate_codex_robotics_perception(perception: object) -> None:
    """Require the frozen SAM3 identity without persisting its endpoint."""

    resource = _nested_resource(perception, where="driver.options.perception")
    options = _thaw_json(resource.options)
    endpoint = options.get("endpoint")
    try:
        parsed = urlsplit(endpoint) if isinstance(endpoint, str) else None
        port = None if parsed is None else parsed.port
    except ValueError as exc:
        raise ConfigError(
            "external Codex robotics requires driver.options.perception.options.endpoint "
            "to be an HTTP(S) URL without embedded credentials"
        ) from exc
    if (
        resource.type != "mcp"
        or parsed is None
        or parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or (port is not None and port <= 0)
        or parsed.query
        or parsed.fragment
    ):
        raise ConfigError(
            "external Codex robotics requires driver.options.perception.options.endpoint "
            "to be an HTTP(S) URL without embedded credentials"
        )
    expected = {
        "type": "mcp",
        "provider": _CODEX_ROBOTICS_PERCEPTION_PROVIDER,
        "model": _CODEX_ROBOTICS_PERCEPTION_MODEL,
        "identity_verified": False,
        "config": {
            "segment_tool_name": "segment",
            "detect_tool_name": "detect_objects",
            "timeout_s": _CODEX_ROBOTICS_PERCEPTION_TIMEOUT_S,
        },
    }
    if _robotics_perception_identity(perception) != expected:
        raise ConfigError("external Codex robotics requires the reviewed SAM3 perception identity")


def _preflight_codex_robotics_runtime(
    runtime_options: Mapping[str, Any],
    *,
    runner: CliRunner | None,
) -> dict[str, Any]:
    """Resolve only location-free Codex identity before any robot service starts."""

    from alphaapollo.reasoning.runtime.external.agents._codex.release import (
        CodexReleaseError,
        verify_codex_release,
    )
    from alphaapollo.reasoning.runtime.external.launchers.bubblewrap import (
        BubblewrapCliRunner,
        BubblewrapLauncherError,
    )

    if not isinstance(runner, BubblewrapCliRunner):
        raise ConfigError("external Codex robotics requires a Bubblewrap runner")
    session = dict(runtime_options["session"])
    release = None
    try:
        launcher_identity = runner.preflight()
        release = verify_codex_release(
            Path(session["release_manifest"]),
            release_root=Path(session["release_root"]),
        )
        release_identity = {
            "manifest_sha256": release.manifest_sha256,
            "upstream_version": release.upstream_version,
            "upstream_revision": release.upstream_revision,
            "upstream_source_sha256": release.upstream_source_sha256,
            "patch_identity": release.patch_identity,
            "patch_sha256": release.patch_sha256,
            "entrypoint": release.entrypoint_identity,
            "platform": {
                "os": release.platform_os,
                "architecture": release.platform_architecture,
                "libc": release.platform_libc,
            },
            "artifacts": {
                artifact.role: {
                    "sha256": artifact.sha256,
                    "mode": artifact.mode,
                }
                for artifact in release.artifacts
            },
            "expected_version": release.expected_version,
            "expected_user_agent": release.expected_user_agent,
            "verification": {
                "closed_manifest": True,
                "artifact_sha256": True,
                "artifact_mode": True,
                "immutable_artifact_snapshot": True,
                "entrypoint_provenance_schema": True,
                "platform": True,
                "pinned_file_descriptors": True,
            },
        }
        identity = {
            "launcher": {
                "type": "bubblewrap",
                "version": launcher_identity.version_string,
                "executable_sha256": launcher_identity.executable_sha256,
                "network": "none",
                "nested_user_namespaces": False,
                "empty_home": True,
                "workspace_policy": "fresh-episode-only",
                "max_output_bytes": runner.max_output_bytes,
                "provider_credential_in_sandbox": False,
            },
            "release": release_identity,
        }
        validate_location_free_identity(
            identity,
            path="$.method.generation_backend.config",
        )
        return identity
    except (CodexReleaseError, BubblewrapLauncherError, OSError, ValueError) as exc:
        raise ConfigError(
            "external Codex robotics could not verify its reviewed release and sandbox"
        ) from exc
    finally:
        if release is not None:
            release.close()


def _positive_finite_number(value: object, where: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ConfigError(f"{where} must be finite and positive")
    return float(value)


@dataclass(frozen=True, slots=True)
class _OpenPIDeploymentSpec:
    lifecycle: str
    host: str
    port: int
    startup_timeout_s: float
    infer_timeout_s: float
    expected: Mapping[str, Any]
    checkpoint: str | None = None
    shutdown_timeout_s: float | None = None
    api_key_env: str | None = None


def _openpi_deployment_spec(
    resource: ResourceConfig, *, adapter_identity: OpenPIAdapterIdentity
) -> _OpenPIDeploymentSpec:
    if resource.type != "openpi":
        raise ConfigError("deployment.type must be 'openpi'")
    raw = _closed_options(
        resource.options,
        allowed={
            "lifecycle",
            "host",
            "port",
            "checkpoint",
            "startup_timeout_s",
            "infer_timeout_s",
            "shutdown_timeout_s",
            "api_key_env",
            "expected",
        },
        required={
            "lifecycle",
            "host",
            "port",
            "startup_timeout_s",
            "infer_timeout_s",
            "expected",
        },
        where="deployment.options",
    )
    lifecycle = raw["lifecycle"]
    if lifecycle not in {"managed", "external"}:
        raise ConfigError("deployment.options.lifecycle must be 'managed' or 'external'")
    host = _non_empty_string_value(raw["host"], "deployment.options.host")
    if any(character.isspace() for character in host):
        raise ConfigError("deployment.options.host cannot contain whitespace")
    port = raw["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ConfigError("deployment.options.port must be an integer from 1 to 65535")
    startup = _positive_finite_number(
        raw["startup_timeout_s"], "deployment.options.startup_timeout_s"
    )
    inference = _positive_finite_number(
        raw["infer_timeout_s"], "deployment.options.infer_timeout_s"
    )
    expected = _closed_options(
        raw["expected"],
        allowed={
            "openpi_source_revision",
            "policy_config",
            "checkpoint_identity",
            "model_type",
        },
        required={"openpi_source_revision", "policy_config", "checkpoint_identity"},
        where="deployment.options.expected",
    )
    for key in ("openpi_source_revision", "policy_config", "checkpoint_identity"):
        _non_empty_string(expected[key], f"deployment.options.expected.{key}")
    try:
        validate_location_free_identity(expected, path="deployment.options.expected")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    required_identity = {
        "openpi_source_revision": adapter_identity.openpi_source_revision,
        "policy_config": adapter_identity.policy_config,
        "model_type": adapter_identity.model_type,
    }
    for key, required in required_identity.items():
        if key in expected and expected[key] != required:
            raise ConfigError(
                f"deployment.options.expected.{key} must match the adapter identity {required!r}"
            )

    api_key_env = raw.get("api_key_env")
    if api_key_env is not None:
        api_key_env = _non_empty_string_value(api_key_env, "deployment.options.api_key_env")
        if "=" in api_key_env or not api_key_env.replace("_", "a").isalnum():
            raise ConfigError("deployment.options.api_key_env must name an environment variable")

    checkpoint = raw.get("checkpoint")
    shutdown: float | None = None
    if lifecycle == "managed":
        from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY

        if adapter_identity != LIBERO_OPENPI_ADAPTER_IDENTITY:
            raise ConfigError(
                "managed OpenPI deployment only supports the pinned LIBERO adapter; "
                "use deployment.options.lifecycle='external' for this adapter"
            )
        checkpoint = _non_empty_string_value(checkpoint, "deployment.options.checkpoint")
        shutdown = _positive_finite_number(
            raw.get("shutdown_timeout_s"), "deployment.options.shutdown_timeout_s"
        )
        _validate_checkpoint_locator(checkpoint)
    else:
        forbidden = [key for key in ("checkpoint", "shutdown_timeout_s") if key in raw]
        if forbidden:
            raise ConfigError(
                f"external OpenPI deployment rejects managed-only fields: {forbidden}"
            )
    return _OpenPIDeploymentSpec(
        lifecycle=lifecycle,
        host=host,
        port=port,
        startup_timeout_s=startup,
        infer_timeout_s=inference,
        expected=expected,
        checkpoint=checkpoint,
        shutdown_timeout_s=shutdown,
        api_key_env=api_key_env,
    )


def _validate_checkpoint_locator(value: str) -> None:
    if "://" in value:
        authority_and_path = value.split("://", 1)[1]
        authority = authority_and_path.split("/", 1)[0]
        if "@" in authority or "?" in value or "#" in value:
            raise ConfigError(
                "deployment.options.checkpoint remote URI must use ambient credentials "
                "and omit userinfo, query, and fragment"
            )
        return
    if not Path(value).expanduser().is_dir():
        raise ConfigError("deployment.options.checkpoint local path must be an existing directory")


def _fake_evaluation_method_spec(resource: ResourceConfig) -> tuple[str, object]:
    """Parse and validate the fake method once at the composition boundary."""

    from alphaapollo.common.execution.robotics import RobotAction
    from alphaapollo.reasoning.robotics import DriverDecision

    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"actions", "stop_reason", "usage", "identity"},
        required={"identity"},
        where="driver.options",
    )
    identity = _non_empty_string_value(options["identity"], "driver.options.identity")
    raw_actions = options.get("actions", ())
    if isinstance(raw_actions, (str, bytes)) or not isinstance(raw_actions, Sequence):
        raise ConfigError("driver.options.actions must be a sequence")
    try:
        actions = tuple(
            RobotAction(
                kind=_non_empty_string_value(
                    item.get("kind"), f"driver.options.actions[{index}].kind"
                ),
                arguments=item.get("arguments", {}),
                provenance=item.get("provenance", {"provider": "fake-driver"}),
            )
            for index, item in enumerate(raw_actions)
            if isinstance(item, Mapping)
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options.actions: {exc}") from exc
    if len(actions) != len(raw_actions):
        raise ConfigError("driver.options.actions entries must be mappings")
    try:
        decision = DriverDecision(
            actions=actions,
            stop_reason=options.get("stop_reason"),
            usage=options.get("usage", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"invalid driver.options: {exc}") from exc
    return identity, decision


class _FakeEvaluationMethod:
    def __init__(self, decision: object) -> None:
        self._decision = decision

    def decide(self, _request: object) -> object:
        return self._decision

    def close(self) -> None:
        return None


_OPENPI_SERVICE_ROOT = Path(__file__).resolve().parents[2] / "examples/robotics/services"
_MANAGED_OPENPI_LAUNCHER = _OPENPI_SERVICE_ROOT / "serve_openpi_server.sh"
_MANAGED_OPENPI_RUNTIME = _OPENPI_SERVICE_ROOT / "_openpi_runtime.sh"
_MANAGED_OPENPI_SERVER = _OPENPI_SERVICE_ROOT / "openpi_policy_server.py"


@dataclass(slots=True)
class _ManagedOpenPIProcess:
    process: subprocess.Popen[Any]
    shutdown_timeout_s: float
    code_identity: Mapping[str, str]
    _closed: bool = False

    def raise_if_exited(self) -> None:
        returncode = self.process.poll()
        if returncode is not None:
            raise RuntimeError(
                f"managed OpenPI process exited before readiness (exit code {returncode})"
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process.poll() is not None:
            return
        signal_process_group(self.process, signal.SIGTERM)
        try:
            self.process.wait(timeout=self.shutdown_timeout_s)
        except subprocess.TimeoutExpired:
            signal_process_group(self.process, signal.SIGKILL)
            try:
                self.process.wait(timeout=self.shutdown_timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("owned OpenPI process group did not stop after SIGKILL") from exc


@dataclass(slots=True)
class RobotEvaluationResources:
    """Lifecycle-owned Backend and method for robotics evaluation."""

    driver: object
    method: Mapping[str, Any]
    adapter_identity: Mapping[str, Any]
    deployment_identity: Mapping[str, Any]
    backend_identity: Mapping[str, Any]
    checkpoint_identity_verified: bool
    _backend_factory: Callable[[], object]
    _owned: list[object]
    _fatal_adapter: RunScopedVLAAdapter | None = None
    _backend: object | None = None
    _closed: bool = False

    @property
    def backend(self) -> object:
        return self.activate_backend()

    @property
    def evaluation_method(self) -> object:
        """Return the Reasoning method under its canonical vocabulary."""

        return self.driver

    @property
    def fatal_error(self) -> BaseException | None:
        return None if self._fatal_adapter is None else self._fatal_adapter.fatal_error

    def activate_backend(self) -> object:
        if self._closed:
            raise RuntimeError("robotics evaluation resources are closed")
        if self._backend is None:
            self._backend = self._backend_factory()
            self._owned.append(self._backend)
        return self._backend

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        error = _shutdown_resources(self._owned)
        if error is not None:
            raise error

    def __enter__(self) -> RobotEvaluationResources:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        try:
            self.close()
        except BaseException:
            if exc is None:
                raise
        return False


def compose_robotics_evaluation_resources(
    config: RunConfig,
    *,
    root: Path | None = None,
) -> RobotEvaluationResources:
    """Acquire one run-scoped robotics method without resetting the simulator.

    ``root`` is the run root the caller resolved, which a ``workdir`` argument
    can move off ``output.directory``. Only memory reads it, and only so its
    journal stays with the run whose Episodes it describes.
    """

    external_runners: dict[str, CliRunner | None] = {}
    _validate_robotics_evaluation_config(
        config,
        external_runners=external_runners,
    )
    backend_resource = _nested_resource(
        config.environment.options["backend"], where="environment.options.backend"
    )
    assert config.driver is not None
    pi_configured_default = False
    pi_runner_version: str | None = None
    codex_preflight_identity: Mapping[str, Any] | None = None
    if config.driver.type == "agent":
        driver_options = _thaw_json(config.driver.options)
        runtime_name = driver_options["runtime"]
        runtime_resource = config.runtimes[runtime_name]
        if runtime_resource.type == "external":
            runtime_options = _thaw_json(runtime_resource.options)
            pi_configured_default = _uses_pi_configured_default(runtime_options)
            if pi_configured_default:
                from alphaapollo.reasoning.runtime.external.agents.pi import (
                    probe_pi_cli_version,
                    probe_pi_configured_default,
                )

                try:
                    pi_runner_version = probe_pi_cli_version()
                    validate_location_free_identity(
                        pi_runner_version,
                        path="$.method.generation_backend.runner_version",
                    )
                    default_identity = probe_pi_configured_default()
                    if default_identity.provider == "openai-codex":
                        raise ValueError("Pi's configured default provider cannot be openai-codex")
                except (RuntimeError, ValueError) as exc:
                    raise ConfigError(
                        "external Pi robotics could not validate Pi's configured default"
                    ) from exc
            elif runtime_options["agent"] == _CODEX_ROBOTICS_AGENT:
                codex_preflight_identity = _preflight_codex_robotics_runtime(
                    runtime_options,
                    runner=external_runners.get(runtime_name),
                )
    if config.driver.type == "fake":
        fixture_identity, decision = _fake_evaluation_method_spec(config.driver)
        evaluation_method = _FakeEvaluationMethod(decision)
        decision_identity = {
            "actions": [action.to_dict() for action in decision.actions],
            "stop_reason": (None if decision.stop_reason is None else decision.stop_reason.value),
            "usage": dict(decision.usage),
        }
        backend_options = _thaw_json(backend_resource.options)
        return RobotEvaluationResources(
            driver=evaluation_method,
            method={
                "driver": "fake",
                "fixture": fixture_identity,
                "decision_sha256": hashlib.sha256(
                    json.dumps(
                        decision_identity,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            },
            adapter_identity={"type": "fake"},
            deployment_identity={"type": "none"},
            backend_identity={
                "type": "fake",
                "config_sha256": hashlib.sha256(
                    json.dumps(
                        backend_options,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            },
            checkpoint_identity_verified=False,
            _backend_factory=lambda: _fake_robot_backend(config.environment.options["backend"]),
            _owned=[evaluation_method],
        )

    assert config.deployment is not None and config.evaluation_profile is not None
    adapter_identity, adapter_class = _openpi_adapter_for_benchmark(
        config.evaluation_profile.benchmark
    )
    deployment = _openpi_deployment_spec(config.deployment, adapter_identity=adapter_identity)
    owned: list[object] = []
    try:
        api_key = _deployment_api_key(deployment)
        managed = _start_managed_openpi(deployment)
        if managed is not None:
            owned.append(managed)
        from alphaapollo.common.execution.workspace import ArtifactStore
        from alphaapollo.common.generation.vla import OpenPIClientPolicy

        policy_options: dict[str, Any] = {
            "host": deployment.host,
            "port": deployment.port,
            "api_key": api_key,
            "expected": deployment.expected,
            # The client's own default accepts only the LIBERO fork pin; a
            # RoboCasa deployment speaks the robocasa-benchmark fork, so the
            # accepted set is the selected adapter's pin (which
            # _openpi_deployment_spec already forced expected to match).
            "accepted_source_revisions": (adapter_identity.openpi_source_revision,),
            "startup_timeout_s": deployment.startup_timeout_s,
            "infer_timeout_s": deployment.infer_timeout_s,
        }
        if managed is not None:
            policy_options["startup_probe"] = managed.raise_if_exited
        policy = OpenPIClientPolicy(
            **policy_options,
        )
        owned.append(policy)
        store = ArtifactStore(Path(str(config.environment.options["artifact_root"])))
        adapter = adapter_class(policy=policy, load_artifact=store.get)
        fatal_adapter = RunScopedVLAAdapter(adapter, close_policy=policy.close)
        profile = config.evaluation_profile
        deployment_identity, verified = _resolved_openpi_identity(policy, deployment, managed)
        if config.execution.scope == "formal" and not verified:
            raise ConfigError(
                "formal robotics evaluation requires a content-verified OpenPI checkpoint; "
                "the current handshake reports checkpoint_identity_verified=false"
            )
        backend_identity = {
            "type": backend_resource.type,
            "benchmark_revision": profile.benchmark_revision,
            "camera_height": profile.camera_height,
            "camera_width": profile.camera_width,
            "environment_version": backend_resource.options.get("environment_version"),
            "enable_depth": backend_resource.options.get("enable_depth", False),
        }
        if backend_resource.type == "libero":
            backend_factory = lambda: _libero_robot_backend(  # noqa: E731
                config.environment.options["backend"],
                artifact_store=store,
                camera_height=profile.camera_height,
                camera_width=profile.camera_width,
            )
        elif backend_resource.type == "robocasa":
            backend_factory = lambda: _robocasa_robot_backend(  # noqa: E731
                config.environment.options["backend"],
                artifact_store=store,
                camera_height=profile.camera_height,
                camera_width=profile.camera_width,
            )
        else:
            raise ConfigError(
                "robotics evaluation composes LIBERO and RoboCasa backends only, "
                f"got {backend_resource.type!r}"
            )

        if config.driver.type == "direct":
            from alphaapollo.reasoning.robotics import DirectEvaluationMethod

            evaluation_method = DirectEvaluationMethod(fatal_adapter)
            method: Mapping[str, Any] = {"driver": "direct"}
        else:
            from alphaapollo.common.execution.tools import ToolCatalog
            from alphaapollo.reasoning.robotics import (
                AgenticEvaluationMethod,
                RuntimeAgentEpisodeRunner,
            )

            options = _thaw_json(config.driver.options)
            runtime_name = options["runtime"]
            runtime_resource = config.runtimes[runtime_name]
            runtime_options = _thaw_json(runtime_resource.options)
            is_external_codex = (
                runtime_resource.type == "external"
                and runtime_options["agent"] == _CODEX_ROBOTICS_AGENT
            )
            if pi_configured_default:
                runtime_max_turns = None
            elif is_external_codex:
                runtime_max_turns = int(options["max_turns"])
            else:
                runtime_max_turns = int(runtime_options.get("max_turns", 6))
            granted_tools = validate_evaluation_tool_ids(
                _configured_runtime_tools(runtime_resource, where=f"runtime {runtime_name!r}")
            )
            # The provider owns a transport, so it is built before the runner
            # and registered for shutdown with the rest of the run's resources.
            perception_provider = None
            if options.get("perception") is not None:
                perception_provider = _robotics_perception_provider(
                    options["perception"], where="driver.options.perception"
                )
                owned.append(perception_provider)
            bridge = RuntimeAgentEpisodeRunner(
                adapter=fatal_adapter,
                load_artifact=store.get,
                system_prompt=options["system_prompt"],
                prediction_horizon=profile.prediction_horizon,
                replan_steps=profile.replan_steps,
                max_vla_actions=int(options.get("max_vla_actions", 25)),
                tool_timeout_s=(
                    None
                    if options.get("tool_timeout_s") is None
                    else float(options["tool_timeout_s"])
                ),
                runtime_max_turns=runtime_max_turns,
                quarantine=fatal_adapter.quarantine,
                memory=build_robotics_episode_memory(config, root=root),
                tool_ids=granted_tools,
                perception_provider=perception_provider,
            )
            # Same tuple the Environment publishes, so the schema the model is
            # given is the schema the handler enforces.
            tool_specs = bridge.tool_specs()
            catalog = ToolCatalog(tool_specs)
            codex_mcp_schema_sha256: str | None = None
            if is_external_codex:
                from alphaapollo.reasoning.runtime.external.bridge.mcp_config import (
                    mcp_tool_schema_sha256,
                )

                codex_mcp_schema_sha256 = mcp_tool_schema_sha256(
                    tuple(
                        {
                            "name": spec.tool_id,
                            "description": spec.description,
                            "inputSchema": spec.parameters,
                        }
                        for spec in tool_specs
                    )
                )
            runtime, owned_generation_backend = _build_runtime(
                runtime_name,
                runtime_resource,
                environment_factory=bridge.environment_factory,
                verifier_formats={},
                tools=tuple(spec.to_openai_tool() for spec in catalog.list_specs()),
                tool_ids=granted_tools,
                external_runner=external_runners.get(runtime_name),
                external_session_overrides=(
                    {
                        "expected_manifest_sha256": codex_preflight_identity["release"][
                            "manifest_sha256"
                        ],
                        "expected_launcher_version": codex_preflight_identity["launcher"][
                            "version"
                        ],
                        "expected_launcher_sha256": codex_preflight_identity["launcher"][
                            "executable_sha256"
                        ],
                    }
                    if is_external_codex and codex_preflight_identity is not None
                    else None
                ),
            )
            if owned_generation_backend is not None:
                owned.append(owned_generation_backend)
            owned.append(runtime)
            bridge.bind_runtime(runtime)
            evaluation_method = AgenticEvaluationMethod(bridge)
            sampling = dict(runtime_options.get("sampling", {}))
            if runtime_resource.type == "external":
                session = dict(runtime_options.get("session", {}))
                if pi_configured_default:
                    if pi_runner_version is None:
                        raise RuntimeError("external Pi runner version was not resolved")
                    generation_identity = {
                        "type": "external",
                        "agent": "pi",
                        "runner": "pi",
                        "runner_version": pi_runner_version,
                        "identity_verified": False,
                        "model_selection": "pi_configured_default",
                        "requested_model_label": runtime_options["model"],
                        "config": {
                            "session_timeout_s": session["timeout_s"],
                            "post_termination_grace_s": runtime_options.get(
                                "post_termination_grace_s", 30
                            ),
                            "reasoning": "provider_default",
                        },
                    }
                    image_history_messages = session["image_history_messages"]
                    sampling_identity = {
                        "temperature": None,
                        "max_tokens": None,
                        "top_p": None,
                        "seed": None,
                        "tool_choice": None,
                        "reasoning": "provider_default",
                    }
                else:
                    if codex_preflight_identity is None:
                        raise RuntimeError("external Codex identity was not resolved")
                    if codex_mcp_schema_sha256 is None:
                        raise RuntimeError("external Codex MCP schema identity was not resolved")
                    provider = session["provider"]
                    codex_auth_identity = {"auth_mode": session["auth_mode"]}
                    if session["auth_mode"] == "subscription":
                        codex_auth_identity["codex_auth_protocol"] = (
                            _CODEX_ROBOTICS_SUBSCRIPTION_PROTOCOL
                        )
                    generation_identity = {
                        "type": "external",
                        "agent": _CODEX_ROBOTICS_AGENT,
                        "runner": "codex_app_server",
                        "runner_version": codex_preflight_identity["release"]["expected_version"],
                        "identity_verified": True,
                        "model_selection": "fixed",
                        "requested_model_label": runtime_options["model"],
                        "config": {
                            "profile": session["profile"],
                            **codex_auth_identity,
                            "session_timeout_s": session["timeout_s"],
                            "post_termination_grace_s": runtime_options.get(
                                "post_termination_grace_s", 30
                            ),
                            "reasoning": session["reasoning_effort"],
                            "provider": {
                                "endpoint_identity": provider["endpoint_identity"],
                                "request_timeout_s": provider["request_timeout_s"],
                                "request_retries": 0,
                            },
                            "mcp_schema_sha256": codex_mcp_schema_sha256,
                            **codex_preflight_identity,
                        },
                    }
                    image_history_messages = None
                    sampling_identity = {
                        "temperature": None,
                        "max_tokens": None,
                        "top_p": None,
                        "seed": None,
                        "tool_choice": "auto",
                        "reasoning": session["reasoning_effort"],
                    }
            else:
                generation_backend_config = runtime_options["backend"]
                generation_options = generation_backend_config.get("options", {})
                if generation_backend_config["type"] == "openai_compatible":
                    generation_identity = {
                        "type": "openai_compatible",
                        "model": runtime_options["model"],
                        "identity_verified": False,
                        "config": {
                            "max_retries": generation_options.get("max_retries", 3),
                            "timeout": generation_options.get("timeout", 300),
                            "return_token_ids": generation_options.get("return_token_ids", False),
                        },
                    }
                else:
                    generation_identity = {
                        "type": "fake",
                        "model": runtime_options["model"],
                        "identity_verified": True,
                        "config": {
                            "fixture_sha256": hashlib.sha256(
                                json.dumps(
                                    generation_options,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ).encode("utf-8")
                            ).hexdigest(),
                        },
                    }
                image_history_messages = runtime_options.get("image_history_messages")
                sampling_identity = {
                    "temperature": sampling.get("temperature", 0.6),
                    "max_tokens": sampling.get("max_tokens", 4096),
                    "top_p": sampling.get("top_p", 1.0),
                    "seed": sampling.get("seed"),
                    "tool_choice": sampling.get("tool_choice"),
                }
            method = {
                "driver": "agent",
                "runtime_type": runtime_resource.type,
                "model": runtime_options["model"],
                "system_prompt_digest": hashlib.sha256(
                    options["system_prompt"].encode("utf-8")
                ).hexdigest(),
                "tools": list(granted_tools),
                "max_turns": runtime_max_turns,
                "max_vla_actions": int(options.get("max_vla_actions", 25)),
                "tool_timeout_s": options.get("tool_timeout_s"),
                "image_history_messages": image_history_messages,
                "sampling": sampling_identity,
                "generation_backend": generation_identity,
            }
            if pi_configured_default:
                method.update(
                    agent="pi",
                    runner="pi",
                    model_selection="pi_configured_default",
                    requested_model_label=runtime_options["model"],
                    identity_verified=False,
                    session_timeout_s=session["timeout_s"],
                )
            elif is_external_codex:
                method.update(
                    agent=_CODEX_ROBOTICS_AGENT,
                    runner="codex_app_server",
                    model_selection="fixed",
                    requested_model_label=runtime_options["model"],
                    identity_verified=True,
                    session_timeout_s=session["timeout_s"],
                    tool_schema_sha256=codex_mcp_schema_sha256,
                    release_manifest_sha256=codex_preflight_identity["release"]["manifest_sha256"],
                    **codex_auth_identity,
                )
            # Memory changes what the model is shown, so two runs differing only
            # in it are not the same method. The key is added only when memory
            # is configured: before this route could reach memory at all, the
            # absent representation was no key, and every memory-off identity
            # has to keep it.
            # Perception changes what the model can see, so two runs differing
            # only in which service answered are not the same method. Recorded
            # location- and credential-free: the endpoint says where the run
            # happened, not what it was.
            perception_identity = _robotics_perception_identity(options.get("perception"))
            if perception_identity is not None:
                method["perception"] = perception_identity
            memory_identity = _robotics_memory_identity(config.memory)
            if memory_identity is not None:
                method["memory"] = memory_identity
        owned.append(evaluation_method)
        return RobotEvaluationResources(
            driver=evaluation_method,
            method=method,
            adapter_identity=adapter_identity.to_dict(),
            deployment_identity=deployment_identity,
            backend_identity=backend_identity,
            checkpoint_identity_verified=verified,
            _backend_factory=backend_factory,
            _owned=owned,
            _fatal_adapter=fatal_adapter,
        )
    except BaseException:
        _shutdown_resources(owned)
        raise


def _deployment_api_key(deployment: _OpenPIDeploymentSpec) -> str | None:
    if deployment.api_key_env is None:
        return None
    value = os.environ.get(deployment.api_key_env)
    if value is None or not value:
        raise ConfigError(
            f"deployment.options.api_key_env references unset environment variable "
            f"{deployment.api_key_env!r}"
        )
    return value


def _start_managed_openpi(
    deployment: _OpenPIDeploymentSpec,
) -> _ManagedOpenPIProcess | None:
    if deployment.lifecycle == "external":
        return None
    code_identity = _managed_openpi_code_identity()
    _require_port_available(deployment.host, deployment.port)
    assert deployment.checkpoint is not None and deployment.shutdown_timeout_s is not None
    process = subprocess.Popen(  # noqa: S603 - fixed repository launcher and argv
        [
            str(_MANAGED_OPENPI_LAUNCHER),
            "--checkpoint",
            deployment.checkpoint,
            "--checkpoint-identity",
            str(deployment.expected["checkpoint_identity"]),
            "--host",
            deployment.host,
            "--port",
            str(deployment.port),
        ],
        start_new_session=True,
    )
    return _ManagedOpenPIProcess(
        process=process,
        shutdown_timeout_s=deployment.shutdown_timeout_s,
        code_identity=code_identity,
    )


def _managed_openpi_code_identity() -> dict[str, str]:
    identity: dict[str, str] = {}
    for label, path in (
        ("launcher_content_sha256", _MANAGED_OPENPI_LAUNCHER),
        ("runtime_content_sha256", _MANAGED_OPENPI_RUNTIME),
        ("server_content_sha256", _MANAGED_OPENPI_SERVER),
    ):
        if not path.is_file():
            raise ConfigError(f"fixed OpenPI service file is missing: {path}")
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"could not read fixed OpenPI service file {path}: {exc}") from exc
        identity[label] = hashlib.sha256(content).hexdigest()
    return identity


def _require_port_available(host: str, port: int) -> None:
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ConfigError(f"cannot resolve managed OpenPI host {host!r}: {exc}") from exc
    last_error: OSError | None = None
    for family, socket_type, protocol, _canonical, address in addresses:
        probe = socket.socket(family, socket_type, protocol)
        try:
            probe.bind(address)
            return
        except OSError as exc:
            last_error = exc
        finally:
            probe.close()
    raise ConfigError(
        f"managed OpenPI endpoint {host}:{port} is unavailable or already in use: {last_error}"
    )


def _resolved_openpi_identity(
    policy: object,
    deployment: _OpenPIDeploymentSpec,
    managed: _ManagedOpenPIProcess | None,
) -> tuple[dict[str, Any], bool]:
    provenance = getattr(policy, "provenance", None)
    if not isinstance(provenance, Mapping):
        raise RuntimeError("OpenPI policy did not expose handshake provenance")
    server_reported = provenance.get("server_reported")
    if not isinstance(server_reported, Mapping):
        raise RuntimeError("OpenPI policy provenance omitted server_reported metadata")
    observed = server_reported.get("alphaapollo")
    if not isinstance(observed, Mapping):
        raise RuntimeError("OpenPI server metadata omitted the alphaapollo identity")
    verified = observed.get("checkpoint_identity_verified") is True
    identity = {
        "type": "openpi",
        "lifecycle": deployment.lifecycle,
        "infer_timeout_s": deployment.infer_timeout_s,
        "expected": dict(deployment.expected),
        "observed": dict(observed),
        "client": provenance.get("client"),
    }
    if deployment.lifecycle == "managed":
        if managed is None:
            raise RuntimeError("managed OpenPI deployment did not retain its owned process")
        identity["managed_service_code"] = dict(managed.code_identity)
    return identity, verified


def _non_empty_string_value(value: object, where: str) -> str:
    _non_empty_string(value, where)
    assert isinstance(value, str)
    return value


# ---- Robotics resource composition (issue #252 places this in resources.py) ----


class _ScriptedVLAProvider:
    def __init__(
        self,
        actions: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-vla",
        model: str | None = None,
    ) -> None:
        from alphaapollo.common.execution.robotics import RobotAction

        try:
            self._actions = tuple(RobotAction(**_thaw_json(action)) for action in actions)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"environment fake VLA actions are invalid: {exc}") from exc
        if not self._actions:
            raise ConfigError("environment fake VLA actions must not be empty")
        self._provider = _non_empty_string(provider, "environment fake VLA provider")
        self._model = model
        if model is not None:
            _non_empty_string(model, "environment fake VLA model")

    def predict(self, request: object) -> object:
        from alphaapollo.common.execution.tools.robotics import VLARequest
        from alphaapollo.common.generation.vla import VLAResult

        if not isinstance(request, VLARequest):
            raise TypeError("fake VLA provider expects VLARequest")
        return VLAResult(
            actions=self._actions[: request.max_actions],
            provider=self._provider,
            model=self._model,
        )

    def close(self) -> None:
        return None


class _ScriptedPerceptionProvider:
    def __init__(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        provider: str = "fake-perception",
        model: str | None = None,
    ) -> None:
        if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
            raise ConfigError("environment fake perception items must be a sequence")
        if any(not isinstance(item, Mapping) for item in items):
            raise ConfigError("environment fake perception items must contain mappings")
        self._items = tuple(dict(item) for item in items)
        self._provider = _non_empty_string(provider, "environment fake perception provider")
        self._model = model
        if model is not None:
            _non_empty_string(model, "environment fake perception model")

    def inspect(self, request: object) -> object:
        from alphaapollo.common.execution.tools.robotics import (
            PerceptionRequest,
            PerceptionResult,
        )

        if not isinstance(request, PerceptionRequest):
            raise TypeError("fake perception provider expects PerceptionRequest")
        return PerceptionResult(
            items=self._items,
            provider=self._provider,
            model=self._model,
        )

    def close(self) -> None:
        return None


def _validate_robotics_environment_options(value: object) -> None:
    options = _closed_options(
        value,
        allowed={
            "backend",
            "providers",
            "artifact_root",
            "max_turns",
            "max_episode_steps",
            "simulator_seed",
            "tool_timeout_s",
            "feedback_mode",
        },
        required={"backend", "providers"},
        where="environment.options",
    )
    for name in ("max_turns", "max_episode_steps"):
        if options.get(name) is not None:
            _positive_int(options[name], f"environment.options.{name}")
    simulator_seed = options.get("simulator_seed")
    if simulator_seed is not None and (
        isinstance(simulator_seed, bool)
        or not isinstance(simulator_seed, int)
        or simulator_seed < 0
    ):
        raise ConfigError("environment.options.simulator_seed must be a non-negative integer")
    timeout = options.get("tool_timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError("environment.options.tool_timeout_s must be finite and positive")
    feedback_mode = options.get("feedback_mode", "differentiated")
    if feedback_mode not in {"differentiated", "generic", "missing"}:
        raise ConfigError(
            "environment.options.feedback_mode must be differentiated, generic, or missing"
        )
    artifact_root = options.get("artifact_root")
    if artifact_root is not None:
        _non_empty_string(artifact_root, "environment.options.artifact_root")
    _validate_robotics_backend(options["backend"], artifact_root=artifact_root)
    providers = _closed_options(
        options["providers"],
        allowed={"vla", "perception"},
        required={"vla", "perception"},
        where="environment.options.providers",
    )
    _validate_robotics_provider(providers["vla"], kind="vla")
    _validate_robotics_provider(providers["perception"], kind="perception")


def _validate_robotics_backend(value: object, *, artifact_root: object) -> None:
    """Validate a configured robotics backend without opening transports."""

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type == "fake":
        _fake_robot_backend_spec(value)
        return
    if resource.type not in {"libero", "remote", "robocasa"}:
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or "
            f"'robocasa', got {resource.type!r}"
        )
    if artifact_root is None:
        raise ConfigError(
            f"environment.options.artifact_root is required for a {resource.type} backend"
        )
    if resource.type == "robocasa":
        _validate_robocasa_backend_options(resource.options)
        return
    if resource.type == "libero":
        _validate_libero_backend_options(resource.options)
        return
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "timeout_s"},
        required={"endpoint"},
        where="environment.options.backend.options",
    )
    _non_empty_string(options["endpoint"], "environment.options.backend.options.endpoint")
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(
            "environment.options.backend.options.timeout_s must be finite and positive"
        )


def _validate_enable_depth(options: Mapping[str, Any]) -> None:
    """Reject a non-bool ``enable_depth`` before a backend renders anything.

    The option gates live metric depth, which the geometry tools need. Accepting
    a truthy non-bool here would let a config read as enabling depth while the
    backend received something it never promised to honour.
    """

    if "enable_depth" not in options:
        return
    if not isinstance(options["enable_depth"], bool):
        raise ConfigError("environment.options.backend.options.enable_depth must be a boolean")


def _validate_robocasa_backend_options(value: object) -> None:
    """Validate the in-process RoboCasa simulator options without importing robocasa."""

    options = _closed_options(
        value,
        allowed={"camera_height", "camera_width", "environment_version", "enable_depth"},
        required=set(),
        where="environment.options.backend.options",
    )
    if "environment_version" in options:
        _non_empty_string(
            options["environment_version"],
            "environment.options.backend.options.environment_version",
        )
    _validate_enable_depth(options)
    for name in ("camera_height", "camera_width"):
        if name in options:
            candidate = options[name]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
                raise ConfigError(
                    f"environment.options.backend.options.{name} must be a positive integer"
                )


def _validate_libero_backend_options(value: object) -> None:
    """Validate the in-process LIBERO simulator options without importing LIBERO."""

    if isinstance(value, Mapping):
        migrations = {
            "max_episode_steps": "environment.options.max_episode_steps",
            "settle_steps": "the selected evaluation Profile/evaluator",
            "image_orientation": "the VLA adapter",
        }
        for name, owner in migrations.items():
            if name in value:
                raise ConfigError(
                    "environment.options.backend.options."
                    f"{name} is no longer owned by LiberoBackend; configure it in {owner}"
                )

    options = _closed_options(
        value,
        allowed={
            "camera_height",
            "camera_width",
            "environment_version",
            "record_dir",
            "record_fps",
            "enable_depth",
        },
        required=set(),
        where="environment.options.backend.options",
    )
    _validate_enable_depth(options)
    for name in ("camera_height", "camera_width", "record_fps"):
        if name in options:
            candidate = options[name]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
                raise ConfigError(
                    f"environment.options.backend.options.{name} must be a positive integer"
                )
    if "environment_version" in options:
        _non_empty_string(
            options["environment_version"],
            "environment.options.backend.options.environment_version",
        )
    if "record_dir" in options:
        _non_empty_string(
            options["record_dir"],
            "environment.options.backend.options.record_dir",
        )


def _nested_resource(value: object, *, where: str) -> ResourceConfig:
    raw = _closed_options(
        value,
        allowed={"type", "options"},
        required={"type"},
        where=where,
    )
    resource_type = _non_empty_string(raw["type"], f"{where}.type")
    options = raw.get("options", {})
    if not isinstance(options, Mapping):
        raise ConfigError(f"{where}.options must be a mapping")
    return ResourceConfig(type=resource_type, options=options)


def _robot_observation(value: object, *, where: str) -> object:
    from alphaapollo.common.execution.robotics import RobotObservation

    raw = _closed_options(
        value,
        allowed={"state", "artifact_refs", "timestamp", "backend_metadata"},
        required={"state"},
        where=where,
    )
    try:
        return RobotObservation(
            state=raw["state"],
            artifact_refs=tuple(raw.get("artifact_refs", ())),
            timestamp=raw.get("timestamp", ""),
            backend_metadata=raw.get("backend_metadata", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


def _robot_transition(value: object, *, where: str) -> object:
    from alphaapollo.common.execution.robotics import RobotTransition

    raw = _closed_options(
        value,
        allowed={
            "observation",
            "steps_used",
            "terminated",
            "truncated",
            "success",
            "termination_reason",
            "info",
        },
        required={"observation", "steps_used", "terminated", "truncated", "success"},
        where=where,
    )
    try:
        return RobotTransition(
            observation=_robot_observation(raw["observation"], where=f"{where}.observation"),
            steps_used=raw["steps_used"],
            terminated=raw["terminated"],
            truncated=raw["truncated"],
            success=raw["success"],
            termination_reason=raw.get("termination_reason"),
            info=raw.get("info", {}),
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


def _fake_robot_backend_spec(value: object) -> tuple[object, tuple[object, ...], object]:
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "fake":
        raise ConfigError("environment.options.backend.type currently must be 'fake'")
    # The frozen options carry tuples where the config declared arrays; the
    # observation records require JSON values, so thaw before building them
    # (any realistic proprio vector otherwise fails composition).
    options = _closed_options(
        _thaw_json(resource.options),
        allowed={"initial_observation", "transitions", "reset_info"},
        required={"initial_observation"},
        where="environment.options.backend.options",
    )
    transitions = options.get("transitions", ())
    if isinstance(transitions, (str, bytes)) or not isinstance(transitions, Sequence):
        raise ConfigError("environment.options.backend.options.transitions must be a sequence")
    observation = _robot_observation(
        options["initial_observation"],
        where="environment.options.backend.options.initial_observation",
    )
    parsed_transitions = tuple(
        _robot_transition(
            transition,
            where=f"environment.options.backend.options.transitions[{index}]",
        )
        for index, transition in enumerate(transitions)
    )
    return observation, parsed_transitions, options.get("reset_info", {})


def _fake_robot_backend(value: object) -> object:
    from alphaapollo.common.execution.robotics.backends import FakeBackend

    observation, transitions, reset_info = _fake_robot_backend_spec(value)
    return FakeBackend(
        initial_observation=observation,
        transitions=transitions,
        reset_info=reset_info,
    )


def _libero_robot_backend(
    value: object,
    *,
    artifact_store: object,
    camera_height: int | None = None,
    camera_width: int | None = None,
) -> object:
    """Build the in-process LIBERO simulator backend at the composition boundary."""

    from alphaapollo.common.execution.robotics.backends import LiberoBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "libero":
        raise ConfigError("environment.options.backend.type must be 'libero'")
    _validate_libero_backend_options(resource.options)
    options = dict(resource.options)
    return LiberoBackend(
        artifact_store=artifact_store,
        camera_height=(
            options.get("camera_height", 256) if camera_height is None else camera_height
        ),
        camera_width=(options.get("camera_width", 256) if camera_width is None else camera_width),
        environment_version=options.get("environment_version"),
        record_dir=options.get("record_dir"),
        record_fps=options.get("record_fps", 20),
        enable_depth=options.get("enable_depth", False),
    )


def _robocasa_robot_backend(
    value: object,
    *,
    artifact_store: object,
    camera_height: int | None = None,
    camera_width: int | None = None,
) -> object:
    """Build the in-process RoboCasa simulator backend at the composition boundary."""

    from alphaapollo.common.execution.robotics.backends import RoboCasaBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "robocasa":
        raise ConfigError("environment.options.backend.type must be 'robocasa'")
    _validate_robocasa_backend_options(resource.options)
    options = dict(resource.options)
    # Evaluation composition passes the Profile's pinned resolution through
    # the keyword arguments; direct and agent-path callers default to the
    # adjudicated official eval resolution (UPSTREAM.md), mirroring LIBERO.
    return RoboCasaBackend(
        artifact_store=artifact_store,
        camera_height=(
            options.get("camera_height", 256) if camera_height is None else camera_height
        ),
        camera_width=(options.get("camera_width", 256) if camera_width is None else camera_width),
        environment_version=options.get("environment_version"),
        enable_depth=options.get("enable_depth", False),
    )


def _remote_robot_backend(
    value: object,
) -> object:
    """Build the generic remote backend over the canonical HTTP RPC transport."""

    from alphaapollo.common.execution.robotics.backends import (
        HttpRobotRpcTransport,
        RemoteBackend,
    )

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "remote":
        raise ConfigError("environment.options.backend.type must be 'remote'")
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "timeout_s"},
        required={"endpoint"},
        where="environment.options.backend.options",
    )
    endpoint = options["endpoint"]
    _non_empty_string(endpoint, "environment.options.backend.options.endpoint")
    timeout = options.get("timeout_s")
    transport = HttpRobotRpcTransport(
        endpoint,
        default_timeout_s=30.0 if timeout is None else float(timeout),
    )
    try:
        return RemoteBackend(
            transport,
            timeout_s=None if timeout is None else float(timeout),
        )
    except BaseException:
        transport.close()
        raise


def _fake_vla_provider(value: object) -> _ScriptedVLAProvider:
    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type != "fake":
        raise ConfigError("environment.options.providers.vla.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"actions", "provider", "model"},
        required={"actions"},
        where="environment.options.providers.vla.options",
    )
    actions = options["actions"]
    if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
        raise ConfigError("environment.options.providers.vla.options.actions must be a sequence")
    if any(not isinstance(action, Mapping) for action in actions):
        raise ConfigError("environment fake VLA actions must contain mappings")
    return _ScriptedVLAProvider(
        actions,
        provider=options.get("provider", "fake-vla"),
        model=options.get("model"),
    )


def _fake_perception_provider(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
) -> _ScriptedPerceptionProvider:
    resource = _nested_resource(value, where=where)
    if resource.type != "fake":
        raise ConfigError(f"{where}.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"items", "provider", "model"},
        required=set(),
        where=f"{where}.options",
    )
    return _ScriptedPerceptionProvider(
        options.get("items", ()),
        provider=options.get("provider", "fake-perception"),
        model=options.get("model"),
    )


def _validate_robotics_provider(
    value: object,
    *,
    kind: str,
    where: str | None = None,
    require_model: bool = False,
) -> None:
    where = where or f"environment.options.providers.{kind}"
    resource = _nested_resource(value, where=where)
    if resource.type == "fake":
        if kind == "vla":
            _fake_vla_provider(value)
        else:
            _fake_perception_provider(value, where=where)
        return
    if resource.type != "mcp":
        raise ConfigError(f"{where}.type must be 'fake' or 'mcp', got {resource.type!r}")
    if kind == "vla":
        allowed = {"endpoint", "provider", "model", "tool_name", "timeout_s"}
        required = {"endpoint", "provider"}
    else:
        allowed = {
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
        }
        required = {"endpoint", "provider"}
    if require_model:
        required.add("model")
    options = _closed_options(
        resource.options,
        allowed=allowed,
        required=required,
        where=f"{where}.options",
    )
    for name in ("endpoint", "provider"):
        _non_empty_string(
            options[name],
            f"{where}.options.{name}",
        )
    if require_model or options.get("model") is not None:
        _non_empty_string(
            options["model"],
            f"{where}.options.model",
        )
    for name in ("tool_name", "segment_tool_name", "detect_tool_name"):
        if options.get(name) is not None:
            _non_empty_string(
                options[name],
                f"{where}.options.{name}",
            )
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(f"{where}.options.timeout_s must be finite and positive")


def _mcp_vla_provider(value: object) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPVLAProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type != "mcp":
        raise ConfigError("environment.options.providers.vla.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={"endpoint", "provider", "model", "tool_name", "timeout_s"},
        required={"endpoint", "provider"},
        where="environment.options.providers.vla.options",
    )
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = 30.0
    client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=timeout)
    try:
        return MCPVLAProvider(
            client,
            provider=options["provider"],
            model=options.get("model"),
            tool_name=options.get("tool_name", "vla_act"),
        )
    except BaseException:
        client.close()
        raise


def _mcp_perception_provider(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPPerceptionProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where=where)
    if resource.type != "mcp":
        raise ConfigError(f"{where}.type must be 'mcp'")
    options = _closed_options(
        resource.options,
        allowed={
            "endpoint",
            "provider",
            "model",
            "segment_tool_name",
            "detect_tool_name",
            "timeout_s",
        },
        required={"endpoint", "provider"},
        where=f"{where}.options",
    )
    timeout = options.get("timeout_s")
    if timeout is None:
        timeout = 30.0
    client = StreamableHTTPMCPClient(options["endpoint"], default_timeout_s=timeout)
    try:
        return MCPPerceptionProvider(
            client,
            provider=options["provider"],
            model=options.get("model"),
            segment_tool_name=options.get("segment_tool_name", "segment"),
            detect_tool_name=options.get("detect_tool_name", "detect_objects"),
        )
    except BaseException:
        client.close()
        raise


def _robotics_vla_provider(value: object) -> object:
    resource = _nested_resource(value, where="environment.options.providers.vla")
    if resource.type == "fake":
        return _fake_vla_provider(value)
    if resource.type == "mcp":
        return _mcp_vla_provider(value)
    raise ConfigError(f"unsupported VLA provider type {resource.type!r}")


def _robotics_perception_provider(
    value: object,
    *,
    where: str = "environment.options.providers.perception",
) -> object:
    resource = _nested_resource(value, where=where)
    if resource.type == "fake":
        return _fake_perception_provider(value, where=where)
    if resource.type == "mcp":
        return _mcp_perception_provider(value, where=where)
    raise ConfigError(f"unsupported perception provider type {resource.type!r}")


_ROBOT_TASK_ENVELOPE_FIELDS = frozenset(
    {"instruction", "benchmark", "environment_version", "backend_metadata"}
)


def _robotics_nonnegative_int(value: object, *, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{where} must be a non-negative int")
    return value


def _robotics_perception_identity(perception: object) -> dict[str, Any] | None:
    """Return the behavior-relevant perception identity for the run manifest.

    ``None`` when the Agent was granted no perception, so a perception-off
    method identity carries no perception key at all -- the absent
    representation stays what it was before this route could reach perception.

    Everything recorded here changes what the model is shown: which service
    type answered, the operator's public name for it, the model it claims to
    serve, the remote tool names actually called, and the deadline that decides
    whether a slow answer arrives at all. The endpoint is deliberately absent:
    it says where the run happened, not what it was, and the manifest is
    published evidence. ``identity_verified`` is false because nothing here is
    a content attestation of the served weights.
    """

    if perception is None:
        return None
    _validate_robotics_provider(
        perception,
        kind="perception",
        where="driver.options.perception",
        require_model=True,
    )
    resource = _nested_resource(perception, where="driver.options.perception")
    options = _thaw_json(resource.options)
    identity: dict[str, Any] = {
        "type": resource.type,
        "provider": options.get("provider"),
        "model": options.get("model"),
        "identity_verified": False,
        "config": {
            "segment_tool_name": options.get("segment_tool_name", "segment"),
            "detect_tool_name": options.get("detect_tool_name", "detect_objects"),
            "timeout_s": options.get("timeout_s"),
        },
    }
    if resource.type == "fake":
        # A fixture has no served model, so its identity is its content.
        identity["config"]["fixture_sha256"] = hashlib.sha256(
            json.dumps(options, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        identity["identity_verified"] = True
    return identity


def _robotics_memory_identity(memory: object) -> dict[str, Any] | None:
    """Return the behavior-relevant memory identity for the run manifest.

    ``None`` when memory is absent, so a memory-off method identity carries no
    memory key at all. Persistent backend configuration is reduced to a digest:
    it holds credentials and machine-local paths, and the manifest is published
    evidence, but two different stores are still two different identities.
    """

    if memory is None:
        return None
    if not isinstance(memory, MemoryConfig):
        raise ConfigError("run.memory must be a MemoryConfig")
    identity: dict[str, Any] = {
        "adapter": memory.adapter,
        "mode": memory.mode,
        "profile": memory.profile,
        "top_k": memory.top_k,
        "cross_run": memory.cross_run,
        "persistent_backend": memory.persistent_backend,
    }
    if memory.persistent_config is not None:
        identity["persistent_config_digest"] = hashlib.sha256(
            json.dumps(_jsonable(memory.persistent_config), sort_keys=True).encode("utf-8")
        ).hexdigest()
    return identity


def _public_robot_instruction(task: object) -> str:
    """Return the task instruction the Environment validates against.

    Memory is an agent-facing context layer: the executor appends recalled
    evidence to ``AgentTask.prompt`` and keeps the unaugmented public
    instruction in ``metadata['environment_user_prompt']`` for exactly this
    purpose, so enabling memory never reads as a changed task definition. Same
    key and same fallback as ``invoke_environment_init``.
    """

    metadata = getattr(task, "metadata", None)
    public = metadata.get("environment_user_prompt") if isinstance(metadata, Mapping) else None
    if public is None:
        public = getattr(task, "prompt", None)
    return _non_empty_string(public, "robotics task.prompt")


def _bind_robot_episode(task: object, options: Mapping[str, Any], backend: object) -> object:
    """Consume private prepared-task data and return one public episode handle."""

    from alphaapollo.common.execution.robotics import (
        BackendRobotEpisode,
        EpisodeResetContext,
        RobotTask,
    )

    task_payload = getattr(task, "task_payload", None)
    if not isinstance(task_payload, Mapping):
        raise ConfigError("robotics task_payload must be a mapping")
    nested = task_payload.get("backend_metadata", {})
    if nested is None:
        nested = {}
    if not isinstance(nested, Mapping):
        raise ConfigError("robotics task_payload.backend_metadata must be a mapping")
    flat = {
        key: value for key, value in task_payload.items() if key not in _ROBOT_TASK_ENVELOPE_FIELDS
    }
    duplicate_fields = sorted(set(nested).intersection(flat), key=repr)
    if duplicate_fields:
        raise ConfigError(
            "robotics task payload metadata fields must not appear both flat and inside "
            f"backend_metadata: {duplicate_fields}"
        )
    backend_metadata = {**dict(nested), **flat}
    initial_state_index = backend_metadata.pop("initial_state_index", None)
    payload_simulator_seed = backend_metadata.pop("simulator_seed", None)

    instruction = _public_robot_instruction(task)
    payload_instruction = task_payload.get("instruction")
    if (
        payload_instruction is not None
        and _non_empty_string(payload_instruction, "robotics task_payload.instruction")
        != instruction
    ):
        raise ConfigError("robotics task_payload.instruction must match task.prompt")
    benchmark = _non_empty_string(
        task_payload.get("benchmark"), "robotics task_payload.benchmark"
    ).strip()
    benchmark_key = benchmark.lower()
    # No Backend owns a horizon on the merged contract (LIBERO rejects the
    # field outright). The prepared value is not discarded:
    # _resolve_robot_horizon honors it as the RobotEnvironment horizon, the
    # sole enforcement owner.
    backend_metadata.pop("max_episode_steps", None)

    # Simulator identity is evaluator-owned: it comes only from the prepared
    # payload or explicit environment configuration, never from the runtime's
    # model-sampling seed (#83d650c).
    payload_seed = _robotics_nonnegative_int(
        payload_simulator_seed,
        where="robotics task_payload.simulator_seed",
    )
    configured_seed = _robotics_nonnegative_int(
        options.get("simulator_seed"),
        where="environment.options.simulator_seed",
    )
    if payload_seed is not None and configured_seed is not None and payload_seed != configured_seed:
        raise ConfigError(
            "robotics task_payload.simulator_seed conflicts with environment.options.simulator_seed"
        )
    simulator_seed = payload_seed if payload_seed is not None else configured_seed
    if simulator_seed is None:
        raise ConfigError(
            "robotics simulator seed is required in task_payload or environment options"
        )

    if initial_state_index is None:
        if benchmark_key in {"libero", "liberopro"}:
            raise ConfigError("LIBERO task_payload.initial_state_index is required")
        initial_state_index = 0
    initial_state_index = _robotics_nonnegative_int(
        initial_state_index,
        where="robotics task_payload.initial_state_index",
    )
    assert initial_state_index is not None
    task_id = _non_empty_string(getattr(task, "task_id", None), "robotics task.task_id")
    environment_version = _non_empty_string(
        task_payload.get("environment_version"),
        "robotics task_payload.environment_version",
    ).strip()
    public_metadata = getattr(task, "metadata", {})
    if not isinstance(public_metadata, Mapping):
        raise ConfigError("robotics task.metadata must be a mapping")
    episode_id = str(public_metadata.get("session_id", task_id))
    return BackendRobotEpisode(
        backend=backend,
        task=RobotTask(
            task_id=task_id,
            benchmark=benchmark,
            instruction=instruction,
            environment_version=environment_version,
            backend_metadata=backend_metadata,
        ),
        reset_context=EpisodeResetContext(
            episode_id=episode_id,
            initial_state_index=initial_state_index,
            simulator_seed=simulator_seed,
        ),
    )


def _resolve_robot_horizon(
    task_payload: Mapping[str, Any],
    options: Mapping[str, Any],
) -> int | None:
    """Resolve the episode horizon from the run options and prepared payload.

    A prepared payload may pin ``max_episode_steps``. Since the merged #329
    contract removed every Backend-owned horizon, ``RobotEnvironment`` is the
    sole enforcement owner for every benchmark:
    the prepared value must reach it rather than being silently dropped, and
    a conflicting explicit run configuration fails closed, mirroring
    ``simulator_seed``.
    """

    configured = options.get("max_episode_steps")
    # The loader normalizes prepared fields under backend_metadata; direct
    # payloads may carry the horizon flat. Accept either, refuse both.
    flat_value = task_payload.get("max_episode_steps")
    nested = task_payload.get("backend_metadata")
    nested_value = nested.get("max_episode_steps") if isinstance(nested, Mapping) else None
    if flat_value is not None and nested_value is not None:
        raise ConfigError(
            "robotics task_payload.max_episode_steps must not appear both flat and "
            "inside backend_metadata"
        )
    payload_value = flat_value if flat_value is not None else nested_value
    if payload_value is None:
        return configured
    if isinstance(payload_value, bool) or not isinstance(payload_value, int) or payload_value < 1:
        raise ConfigError("robotics task_payload.max_episode_steps must be a positive integer")
    if configured is not None and configured != payload_value:
        raise ConfigError(
            "robotics task_payload.max_episode_steps conflicts with "
            "environment.options.max_episode_steps"
        )
    return payload_value


def _robotics_environment(task: object, options: Mapping[str, Any]) -> object:
    from alphaapollo.common.environment.default import ExecutorToolBridge
    from alphaapollo.common.environment.robotics import RobotEnvironment
    from alphaapollo.common.execution.tools import ToolCatalog
    from alphaapollo.common.execution.tools.robotics import (
        ROBOTICS_TOOL_SPECS,
        RoboticsToolExecutor,
        build_robotics_tool_executors,
    )
    from alphaapollo.common.execution.workspace import ArtifactStore

    artifact_root = options.get("artifact_root")
    artifact_store = None
    if artifact_root is not None:
        artifact_store = ArtifactStore(Path(str(artifact_root)))
    backend_resource = _nested_resource(options["backend"], where="environment.options.backend")
    if backend_resource.type == "fake":
        backend = _fake_robot_backend(options["backend"])
    elif backend_resource.type == "libero":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a LIBERO backend")
        backend = _libero_robot_backend(options["backend"], artifact_store=artifact_store)
    elif backend_resource.type == "robocasa":
        if artifact_store is None:
            raise ConfigError(
                "environment.options.artifact_root is required for a RoboCasa backend"
            )
        backend = _robocasa_robot_backend(options["backend"], artifact_store=artifact_store)
    elif backend_resource.type == "remote":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a remote backend")
        backend = _remote_robot_backend(options["backend"])
    else:  # validation normally catches this; keep the factory defensive for direct callers.
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or "
            f"'robocasa', got {backend_resource.type!r}"
        )
    resources: list[object] = [backend]
    try:
        episode = _bind_robot_episode(task, options, backend)
        resources = [episode]
        providers = dict(options["providers"])
        vla_provider = _robotics_vla_provider(providers["vla"])
        resources.append(vla_provider)
        perception_provider = _robotics_perception_provider(providers["perception"])
        resources.append(perception_provider)
        executor = RoboticsToolExecutor(
            build_robotics_tool_executors(
                vla_provider=vla_provider,
                perception_provider=perception_provider,
                episode=episode,
            )
        )
        resources = [episode, executor]
        allowed_tools = tuple(getattr(task, "tools", ()) or ())
        bridge = ExecutorToolBridge(
            executor,
            allowed_tool_ids=allowed_tools,
        )
        task_payload = getattr(task, "task_payload", {})
        assert isinstance(task_payload, Mapping)
        return RobotEnvironment(
            episode=episode,
            # The public task instruction, not the agent-facing prompt: memory
            # recall is appended to AgentTask.prompt, and init() checks this
            # value against the EnvironmentContext user_prompt the runtime
            # takes from the same metadata key.
            instruction=_public_robot_instruction(task),
            task_id=_non_empty_string(getattr(task, "task_id", None), "robotics task.task_id"),
            benchmark=_non_empty_string(
                task_payload.get("benchmark"), "robotics task_payload.benchmark"
            ),
            tool_bridge=bridge,
            # Argument validation stays a precondition of execution; the
            # environment resolves requests through the catalog before
            # dispatch, keeping the shared bridge robotics-free.
            catalog=ToolCatalog(ROBOTICS_TOOL_SPECS),
            max_turns=options.get("max_turns"),
            max_episode_steps=_resolve_robot_horizon(task_payload, options),
            tool_timeout_s=options.get("tool_timeout_s"),
            feedback_mode=options.get("feedback_mode", "differentiated"),
            load_artifact=None if artifact_store is None else artifact_store.get,
        )
    except BaseException:
        _shutdown_resources(resources)
        raise
