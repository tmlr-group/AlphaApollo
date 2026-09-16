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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from alphaapollo.common.environment.base import EnvironmentInitResult, EnvironmentTransition
from alphaapollo.reasoning.runtime import AlphaApolloAgentRuntime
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
    ResourceConfig,
    RoleConfig,
    RunConfig,
    WorkflowConfig,
    _thaw_json,
)
from alphaapollo.workflows.data import (
    _generation_provenance_record,
    _json_value,
    _wire_generation_tool_call,
)
from alphaapollo.workflows.records import Workflow

__all__ = ["ExecutionResources", "compose_resources", "validate_composition_config"]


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


class _MathDiffEnvironment:
    """Materialize one SkyDiscover SEARCH/REPLACE mutation before evaluation."""

    def __init__(self, environment: object, projection: Mapping[str, object]) -> None:
        parent = projection.get("parent_solution")
        parent_program_id = projection.get("parent_program_id")
        max_solution_length = projection.get("max_solution_length")
        if not isinstance(parent, str) or not parent.strip():
            raise ConfigError("Math diff projection requires a non-empty parent solution")
        if not isinstance(parent_program_id, str) or not parent_program_id.strip():
            raise ConfigError("Math diff projection requires a parent program id")
        if (
            isinstance(max_solution_length, bool)
            or not isinstance(max_solution_length, int)
            or max_solution_length < 1
        ):
            raise ConfigError("Math diff projection requires a positive max_solution_length")
        self._environment = environment
        self._parent = parent
        self._parent_program_id = parent_program_id
        self._max_solution_length = max_solution_length
        self._materialized_action: str | None = None
        self._mutation_error: str | None = None
        self._changes_summary: str | None = None
        self._raw_response_sha256: str | None = None
        self._diff_block_count = 0
        self._matched_diff_block_count = 0

    def init(self, context: object) -> EnvironmentInitResult:
        initial = self._environment.init(context)  # type: ignore[attr-defined]
        if not isinstance(initial, EnvironmentInitResult) or not isinstance(
            initial.observation, str
        ):
            raise TypeError("Math diff environment requires a text EnvironmentInitResult")
        # The wrapped evaluator consumes a complete program; the agent produces
        # a mutation. Scope its standalone format instruction to that boundary.
        return replace(
            initial,
            observation=(
                "This Math workflow submits mutations to AlphaApollo. The following "
                "contract describes the materialized program consumed by the evaluator, "
                "not the format of your response.\n\n"
                f"<canonical_evaluator_contract>\n{initial.observation}\n"
                "</canonical_evaluator_contract>\n\n"
                "Return only SEARCH/REPLACE blocks that apply exactly to the selected "
                "parent in the SkyDiscover context. AlphaApollo applies your blocks "
                "and wraps the resulting program for the evaluator. Do not return a "
                "complete program or <program> block in your response."
            ),
        )

    def project_response(self, response: object) -> str:
        content = getattr(response, "content", None)
        if not isinstance(content, str):
            raise TypeError("Generation response content must be a string")
        self._materialized_action = None
        self._mutation_error = None
        self._changes_summary = None
        self._diff_block_count = 0
        self._matched_diff_block_count = 0
        self._raw_response_sha256 = hashlib.sha256(content.encode("utf-8")).hexdigest()
        apply_diff, extract_diffs, format_diff_summary = _load_math_diff_tools()

        diffs = extract_diffs(content)
        self._diff_block_count = len(diffs)
        if not diffs:
            self._mutation_error = "No valid SEARCH/REPLACE blocks found in response"
            self._materialized_action = None
            return ""
        self._changes_summary = format_diff_summary(diffs)
        self._matched_diff_block_count = _matched_math_diff_block_count(self._parent, diffs)
        if self._matched_diff_block_count != self._diff_block_count:
            unmatched = self._matched_diff_block_count + 1
            self._mutation_error = (
                f"Diff SEARCH block {unmatched} of {self._diff_block_count} did not match "
                "the selected parent after preceding replacements"
            )
            self._materialized_action = None
            return ""
        child = apply_diff(self._parent, content)
        if child == self._parent:
            self._mutation_error = (
                "Diff SEARCH blocks did not match the selected parent; no changes were applied"
            )
            self._materialized_action = None
            return ""
        if len(child) > self._max_solution_length:
            self._mutation_error = (
                f"Materialized solution length {len(child)} exceeds the configured maximum "
                f"of {self._max_solution_length}"
            )
            self._materialized_action = None
            return ""
        self._materialized_action = f"<program>\n{child}\n</program>"
        return self._materialized_action

    def step(self, action: object) -> object:
        metadata = {
            "math_mutation_mode": "search_replace",
            "math_parent_program_id": self._parent_program_id,
            "math_parent_sha256": hashlib.sha256(self._parent.encode("utf-8")).hexdigest(),
            "math_raw_response_sha256": self._raw_response_sha256,
            "math_changes_summary": self._changes_summary,
            "math_mutation_error": self._mutation_error,
            "math_diff_block_count": self._diff_block_count,
            "math_matched_diff_block_count": self._matched_diff_block_count,
        }
        if self._mutation_error is not None:
            return EnvironmentTransition(
                observation=self._mutation_error,
                reward=0.0,
                done=True,
                success=False,
                response_format_valid=False,
                env_action_valid=False,
                termination_reason="invalid_diff",
                metadata=metadata,
                executed_action=None,
            )
        transition = self._environment.step(action)  # type: ignore[attr-defined]
        if not hasattr(transition, "metadata"):
            raise TypeError("Math diff Environment returned a transition without metadata")
        metadata = {**dict(transition.metadata), **metadata}
        return replace(
            transition,
            metadata=metadata,
            executed_action=self._materialized_action,
        )

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        terminate = getattr(self._environment, "terminate", None)
        if callable(terminate):
            terminate(reason)

    def close(self) -> None:
        close = getattr(self._environment, "close", None)
        if callable(close):
            close()


def _load_math_diff_tools() -> tuple[Any, Any, Any]:
    try:
        from skydiscover.utils.code_utils import (
            apply_diff,
            extract_diffs,
            format_diff_summary,
        )
    except ImportError as exc:
        raise RuntimeError("Math diff projection requires the pinned SkyDiscover extra") from exc
    return apply_diff, extract_diffs, format_diff_summary


def _matched_math_diff_block_count(
    original: str,
    diffs: Sequence[tuple[str, str]],
) -> int:
    """Count the exact sequential SEARCH matches without materializing a partial child."""

    result_lines = original.split("\n")
    matched = 0
    for search_text, replace_text in diffs:
        search_lines = search_text.split("\n")
        replace_lines = replace_text.split("\n")
        for index in range(len(result_lines) - len(search_lines) + 1):
            if result_lines[index : index + len(search_lines)] == search_lines:
                result_lines[index : index + len(search_lines)] = replace_lines
                matched += 1
                break
        else:
            break
    return matched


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


def _validate_math_memory_composition(config: RunConfig) -> None:
    memory = config.memory
    if memory is None or memory.adapter != "math":
        return
    from alphaapollo.workflows.memory.math import validate_math_memory_composition

    try:
        validate_math_memory_composition(
            memory,
            workflow=config.workflow,
            environment_type=config.environment.type,
        )
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ConfigError(f"invalid MathMemory composition: {exc}") from exc


def _validate_composition_config(
    config: RunConfig,
) -> dict[str, _AgentVerifierSpec | None]:
    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    _validate_math_memory_composition(config)
    for name, resource in config.runtimes.items():
        _validate_runtime_resource(name, resource)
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
    _validate_tool_composition(config, resolved)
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
    for name in needed:
        resource = config.runtimes[name]
        if (
            resource.type != "external"
            or resource.options.get("environment_mode") != "final_response"
        ):
            continue
        if (
            config.memory is None
            or config.memory.adapter != "math"
            or config.environment.type != "circle_packing"
        ):
            raise ConfigError(
                f"runtime {name!r} final_response mode requires MathMemory and "
                "environment.type='circle_packing'"
            )
        for role in config.workflow.roles:
            if (
                role.target == name
                and role.model is not None
                and role.model != resource.options["model"]
            ):
                raise ConfigError(
                    f"role {role.id!r}.model and runtime {name!r}.options.model must match "
                    "in final_response mode"
                )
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


def _validate_runtime_resource(name: str, resource: ResourceConfig) -> None:
    where = f"runtime {name!r}"
    if resource.type == "external":
        _validate_external_runtime_resource(resource, where=where)
        return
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


def _validate_external_runtime_resource(resource: ResourceConfig, *, where: str) -> None:
    """Validate one external agent runtime without importing its session module."""

    options = _closed_options(
        resource.options,
        allowed={
            "agent",
            "model",
            "concurrency",
            "workspace_root",
            "keep_workspaces",
            "reuse_workspace",
            "reuse_session",
            "session",
            "tools",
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
    if options.get("environment_mode", "tool_loop") not in ("tool_loop", "final_response"):
        raise ConfigError(
            f"{where}.options.environment_mode must be 'tool_loop' or 'final_response'"
        )
    _positive_int(options.get("concurrency", 1), f"{where}.options.concurrency")
    workspace_root = options.get("workspace_root")
    if workspace_root is not None:
        _non_empty_string(workspace_root, f"{where}.options.workspace_root")
    if not isinstance(options.get("keep_workspaces", False), bool):
        raise ConfigError(f"{where}.options.keep_workspaces must be a bool")
    if not isinstance(options.get("reuse_workspace", False), bool):
        raise ConfigError(f"{where}.options.reuse_workspace must be a bool")
    if not isinstance(options.get("reuse_session", False), bool):
        raise ConfigError(f"{where}.options.reuse_session must be a bool")
    if options.get("reuse_session", False) and not options.get("reuse_workspace", False):
        raise ConfigError(f"{where}.options.reuse_session requires reuse_workspace")
    if options.get("reuse_session", False) and agent != "codex":
        raise ConfigError(
            f"{where}.options.reuse_session is currently verified only for agent 'codex'"
        )
    if not isinstance(options.get("session", {}), Mapping):
        raise ConfigError(f"{where}.options.session must be a mapping")
    _configured_runtime_tools(resource, where=where)
    # The session itself is bound in _validate_tool_composition, where the tool
    # grants that shape it are finally known.


def _external_agents() -> tuple[str, ...]:
    from alphaapollo.reasoning.runtime.external import available_agents

    return available_agents()


def _probe_external_session(agent: str, options: Mapping[str, Any], *, where: str) -> None:
    from alphaapollo.reasoning.runtime.external import session_factory

    try:
        session = session_factory(agent, _thaw_json(options))()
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
    if options.get("environment_mode") == "final_response":
        agent = options["agent"]
        if not environment_backed:
            raise ConfigError(f"{where} final_response mode requires an Environment")
        if agent not in {"codex", "claude_code", "pi", "codex_via_pi"}:
            raise ConfigError(f"{where} final_response mode requires a registered non-fake session")
        if tool_ids:
            raise ConfigError(
                f"{where} final_response mode keeps native tools; AlphaApollo tools are unsupported"
            )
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
        if (agent == "claude_code" and session.get("tools") is not None) or (
            agent in {"pi", "codex_via_pi"}
            and (session.get("tool_mode", "default") != "default" or session.get("tools"))
        ):
            raise ConfigError(
                f"{where} final_response mode requires the native session tool defaults"
            )
        if session.get("model") not in (None, options["model"]):
            raise ConfigError(
                f"{where}.options.model and {where}.options.session.model must match "
                "in final_response mode"
            )
        session["model"] = options["model"]
        return session
    agent = options["agent"]
    runtime_model = options["model"]
    session_model = session.get("model")
    if session_model is not None and session_model != runtime_model:
        raise ConfigError(
            f"{where}.options.model and {where}.options.session.model must match for "
            f"agent {agent!r}"
        )
    if agent != "fake" and runtime_model not in {"default", "Codex CLI default"}:
        session["model"] = runtime_model
    if options.get("reuse_session", False):
        if agent != "codex":  # protected by semantic validation; defensive for direct calls
            raise ConfigError(
                f"{where}.options.reuse_session is currently verified only for agent 'codex'"
            )
        session["continuation"] = True
    if environment_backed:
        agent = options["agent"]
        if agent == "codex":
            raise ConfigError(
                f"{where} cannot use an Environment because Codex cannot disable all "
                "native execution tools; use environment.type 'none' or agent "
                "'codex_via_pi'"
            )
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
        from alphaapollo.common.execution.tools.math import math_bridge_limits

        timeout_s, max_tool_calls = math_bridge_limits(tool_ids)
        bridge = alphaapollo_bridge(
            tool_ids=tool_ids,
            timeout_s=timeout_s,
            max_tool_calls=max_tool_calls,
        )
        bridge["env"] = _merge_bridge_environment(
            bridge["env"],
            _math_bridge_environment(tool_ids),
        )
        declared[BRIDGE_SERVER_NAME] = bridge
    if options["agent"] == "codex":
        approvals = dict(session.get("mcp_auto_approve_tools") or {})
        approvals[BRIDGE_SERVER_NAME] = list(tool_ids)
        session["mcp_auto_approve_tools"] = approvals
    session["mcp_servers"] = declared
    return session


def _math_bridge_environment(tool_ids: Sequence[str]) -> dict[str, str]:
    """Forward only deployment settings needed by optional host math tools."""

    from alphaapollo.common.execution.tools.math import math_bridge_environment_names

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
        allowed={
            "base_url",
            "api_key",
            "max_retries",
            "timeout",
            "return_token_ids",
            "max_concurrency",
        },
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
            "tool_executor",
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
    tool_executor = options.get("tool_executor")
    if tool_executor is not None and tool_executor != "regina":
        raise ConfigError("environment.options.tool_executor must be 'regina' when set")
    if tool_executor == "regina" and enable_python_code:
        raise ConfigError(
            "environment.options.enable_python_code cannot be combined with tool_executor='regina'"
        )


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

    from alphaapollo.common.execution.tools.math import expand_math_tool_ids

    try:
        return expand_math_tool_ids(tool_ids)
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"{where} is invalid: {exc}") from exc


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
        declared = _expand_tool_ids(
            role.tools,
            where=f"role {role.id!r}.tools",
        )
        roles.append(replace(role, tools=tuple(dict.fromkeys((*declared, *configured)))))
    return replace(config.workflow, roles=tuple(roles))


def _runtime_tool_schemas(
    config: RunConfig,
    verifier_specs: Mapping[str, _AgentVerifierSpec | None],
    runtime_name: str,
) -> tuple[Mapping[str, Any], ...]:
    """Resolve Workflow tool grants through Common's canonical catalog."""

    from alphaapollo.common.execution.tools import ToolCatalog, list_tool_specs
    from alphaapollo.common.execution.tools.math import MATH_TOOL_SPECS

    common_specs = (
        *list_tool_specs(include_internal=True),
        *MATH_TOOL_SPECS,
    )
    tool_executor = _thaw_json(config.environment.options).get("tool_executor")
    if tool_executor == "regina":
        from alphaapollo.common.execution.tools.math import REGINA_TOOL_SPECS

        catalog = ToolCatalog(REGINA_TOOL_SPECS)
    elif config.environment.type == "robotics":
        from alphaapollo.common.execution.tools.robotics import ROBOTICS_TOOL_SPECS

        catalog = ToolCatalog((*common_specs, *ROBOTICS_TOOL_SPECS))
    else:
        catalog = ToolCatalog(common_specs)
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
    if _thaw_json(config.environment.options).get("tool_executor") == "regina":
        from alphaapollo.common.execution.tools.math import REGINA_TOOL_SPECS

        allowed = {spec.tool_id for spec in REGINA_TOOL_SPECS}
        for name in runtime_names:
            unsupported = sorted(set(_runtime_tool_ids(config, verifier_specs, name)) - allowed)
            if unsupported:
                raise ConfigError(
                    f"runtime {name!r} grants tools unsupported by the Regina executor: "
                    f"{unsupported}"
                )
    else:
        from alphaapollo.common.execution.tools.math import MATH_TOOL_DESCRIPTORS

        host_math_ids = {
            tool_id
            for tool_id, descriptor in MATH_TOOL_DESCRIPTORS.items()
            if descriptor.execution_kind != "sandbox"
        }
        sandbox_bound_names = runtime_names if config.environment.type != "none" else native_names
        for name in sandbox_bound_names:
            unsupported = sorted(
                set(_runtime_tool_ids(config, verifier_specs, name)).intersection(host_math_ids)
            )
            if unsupported:
                if config.runtimes[name].type == "external":
                    raise ConfigError(
                        f"external runtime {name!r} cannot route host Math tools "
                        f"{unsupported} through environment.type={config.environment.type!r}; "
                        "use environment.type='none' for the direct external-Agent MCP "
                        "bridge or the explicit Regina Environment"
                    )
                raise ConfigError(
                    f"native runtime {name!r} cannot safely execute host Math tools "
                    f"{unsupported}; use an external Agent MCP bridge or the explicit "
                    "legacy Regina Environment"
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
) -> tuple[object, object | None]:
    options = _thaw_json(resource.options)
    if resource.type == "external":
        return (
            _build_external_runtime(
                resource,
                options,
                tool_ids,
                environment_factory=environment_factory,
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
    where: str,
) -> object:
    from alphaapollo.reasoning.runtime.external import session_factory
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

    agent = options["agent"]
    return ExternalAgentRuntime(
        session_factory(
            agent,
            _external_session_options(
                resource,
                tool_ids,
                where=where,
                environment_backed=environment_factory is not None,
            ),
        ),
        agent=agent,
        model=options["model"],
        workspace_root=options.get("workspace_root"),
        keep_workspaces=options.get("keep_workspaces", False),
        reuse_workspace=options.get("reuse_workspace", False),
        reuse_session=options.get("reuse_session", False),
        concurrency=options.get("concurrency", 1),
        environment_factory=environment_factory,
        environment_mode=options.get("environment_mode", "tool_loop"),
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
            max_concurrency=options.get("max_concurrency", 1),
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
            metadata = getattr(task, "metadata", {})
            projection = (
                metadata.get("math_mutation_projection") if isinstance(metadata, Mapping) else None
            )
            if projection is not None:
                if not isinstance(projection, Mapping):
                    raise ConfigError("math_mutation_projection task metadata must be a mapping")
                environment = _MathDiffEnvironment(environment, projection)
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
            if allowed_tools and options.get("tool_executor") == "regina":
                from alphaapollo.common.environment.default import ExecutorToolBridge
                from alphaapollo.common.execution.tools.math import ReginaToolExecutor

                tool_bridge = ExecutorToolBridge(
                    ReginaToolExecutor(),
                    max_tool_calls=options.get("max_tool_calls"),
                    allowed_tool_ids=allowed_tools,
                )
            elif allowed_tools:
                from alphaapollo.common.environment.default import GatewayToolBridge
                from alphaapollo.common.execution import ExecutionRuntime, ToolGateway
                from alphaapollo.common.execution.tools import ToolCatalog, list_tool_specs
                from alphaapollo.common.execution.tools.math import (
                    PYTHON_EXECUTE_SPEC,
                    PYTHON_EXECUTE_TOOL_ID,
                    PythonExecuteTool,
                )

                if PYTHON_EXECUTE_TOOL_ID in allowed_tools:
                    runtime = ExecutionRuntime(
                        catalog=ToolCatalog(
                            (*list_tool_specs(include_internal=True), PYTHON_EXECUTE_SPEC)
                        ),
                        additional_tools=(PythonExecuteTool(),),
                    )
                else:
                    runtime = ExecutionRuntime()

                tool_bridge = GatewayToolBridge(
                    ToolGateway(runtime=runtime),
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
    environment_factory: Any = None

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

    verifier_specs = _validate_composition_config(config)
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
        environment_factory=environment_factory,
        _owned=tuple(owned),
    )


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
        from alphaapollo.common.execution.tools.robotics import VLARequest, VLAResult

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
            "tool_timeout_s",
            "feedback_mode",
        },
        required={"backend", "providers"},
        where="environment.options",
    )
    for name in ("max_turns", "max_episode_steps"):
        if options.get(name) is not None:
            _positive_int(options[name], f"environment.options.{name}")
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
        _fake_robot_backend(value)
        return
    if resource.type not in {"libero", "remote", "robocasa"}:
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or 'robocasa', "
            f"got {resource.type!r}"
        )
    if artifact_root is None:
        raise ConfigError(
            f"environment.options.artifact_root is required for a {resource.type} backend"
        )
    if resource.type == "robocasa":
        options = _closed_options(
            resource.options,
            allowed={"environment_version", "enable_depth"},
            required=set(),
            where="environment.options.backend.options",
        )
        if "environment_version" in options:
            _non_empty_string(
                options["environment_version"],
                "environment.options.backend.options.environment_version",
            )
        _validate_enable_depth(options)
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


def _validate_libero_backend_options(value: object) -> None:
    """Validate the in-process LIBERO simulator options without importing LIBERO."""

    options = _closed_options(
        value,
        allowed={
            "camera_height",
            "camera_width",
            "max_episode_steps",
            "environment_version",
            "image_orientation",
            "settle_steps",
            "record_dir",
            "record_fps",
            "enable_depth",
        },
        required=set(),
        where="environment.options.backend.options",
    )
    _validate_enable_depth(options)
    for name in ("camera_height", "camera_width", "max_episode_steps", "record_fps"):
        if name in options:
            candidate = options[name]
            if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 1:
                raise ConfigError(
                    f"environment.options.backend.options.{name} must be a positive integer"
                )
    if "settle_steps" in options:
        candidate = options["settle_steps"]
        if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 0:
            raise ConfigError(
                "environment.options.backend.options.settle_steps must be a non-negative integer"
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
    if "image_orientation" in options and options["image_orientation"] not in {
        "raw",
        "upright",
        "rotate_180",
    }:
        raise ConfigError(
            "environment.options.backend.options.image_orientation must be "
            "'raw', 'upright', or 'rotate_180'"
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


def _fake_robot_backend(value: object) -> object:
    from alphaapollo.common.execution.robotics.backends import FakeBackend

    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "fake":
        raise ConfigError("environment.options.backend.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"initial_observation", "transitions", "reset_info"},
        required={"initial_observation"},
        where="environment.options.backend.options",
    )
    transitions = options.get("transitions", ())
    if isinstance(transitions, (str, bytes)) or not isinstance(transitions, Sequence):
        raise ConfigError("environment.options.backend.options.transitions must be a sequence")
    return FakeBackend(
        initial_observation=_robot_observation(
            options["initial_observation"],
            where="environment.options.backend.options.initial_observation",
        ),
        transitions=tuple(
            _robot_transition(
                transition,
                where=f"environment.options.backend.options.transitions[{index}]",
            )
            for index, transition in enumerate(transitions)
        ),
        reset_info=options.get("reset_info", {}),
    )


def _libero_robot_backend(
    value: object,
    *,
    artifact_store: object,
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
        camera_height=options.get("camera_height", 256),
        camera_width=options.get("camera_width", 256),
        max_episode_steps=options.get("max_episode_steps"),
        environment_version=options.get("environment_version"),
        image_orientation=options.get("image_orientation", "upright"),
        settle_steps=options.get("settle_steps", 0),
        record_dir=options.get("record_dir"),
        record_fps=options.get("record_fps", 20),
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


def _robocasa_robot_backend(
    value: object,
    *,
    artifact_store: object,
) -> object:
    """Build the optional-dependency-free-at-import RoboCasa adapter."""

    from alphaapollo.common.execution.robotics.backends import RoboCasaBackend
    from alphaapollo.common.execution.workspace import ArtifactStore

    if not isinstance(artifact_store, ArtifactStore):
        raise TypeError("artifact_store must be an ArtifactStore")
    resource = _nested_resource(value, where="environment.options.backend")
    if resource.type != "robocasa":
        raise ConfigError("environment.options.backend.type must be 'robocasa'")
    options = _closed_options(
        resource.options,
        allowed={"environment_version", "enable_depth"},
        required=set(),
        where="environment.options.backend.options",
    )
    _validate_enable_depth(options)
    return RoboCasaBackend(
        artifact_store=artifact_store,
        environment_version=options.get("environment_version"),
        enable_depth=options.get("enable_depth", False),
    )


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


def _fake_perception_provider(value: object) -> _ScriptedPerceptionProvider:
    resource = _nested_resource(value, where="environment.options.providers.perception")
    if resource.type != "fake":
        raise ConfigError("environment.options.providers.perception.type currently must be 'fake'")
    options = _closed_options(
        resource.options,
        allowed={"items", "provider", "model"},
        required=set(),
        where="environment.options.providers.perception.options",
    )
    return _ScriptedPerceptionProvider(
        options.get("items", ()),
        provider=options.get("provider", "fake-perception"),
        model=options.get("model"),
    )


def _validate_robotics_provider(value: object, *, kind: str) -> None:
    resource = _nested_resource(value, where=f"environment.options.providers.{kind}")
    if resource.type == "fake":
        if kind == "vla":
            _fake_vla_provider(value)
        else:
            _fake_perception_provider(value)
        return
    if resource.type != "mcp":
        raise ConfigError(
            f"environment.options.providers.{kind}.type must be 'fake' or 'mcp', "
            f"got {resource.type!r}"
        )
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
    options = _closed_options(
        resource.options,
        allowed=allowed,
        required=required,
        where=f"environment.options.providers.{kind}.options",
    )
    for name in ("endpoint", "provider"):
        _non_empty_string(
            options[name],
            f"environment.options.providers.{kind}.options.{name}",
        )
    if options.get("model") is not None:
        _non_empty_string(
            options["model"],
            f"environment.options.providers.{kind}.options.model",
        )
    for name in ("tool_name", "segment_tool_name", "detect_tool_name"):
        if options.get(name) is not None:
            _non_empty_string(
                options[name],
                f"environment.options.providers.{kind}.options.{name}",
            )
    timeout = options.get("timeout_s")
    if timeout is not None and (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or timeout <= 0
    ):
        raise ConfigError(
            f"environment.options.providers.{kind}.options.timeout_s must be finite and positive"
        )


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


def _mcp_perception_provider(value: object) -> object:
    from alphaapollo.common.execution.tools.robotics.mcp import (
        MCPPerceptionProvider,
        StreamableHTTPMCPClient,
    )

    resource = _nested_resource(value, where="environment.options.providers.perception")
    if resource.type != "mcp":
        raise ConfigError("environment.options.providers.perception.type must be 'mcp'")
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
        where="environment.options.providers.perception.options",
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


def _robotics_perception_provider(value: object) -> object:
    resource = _nested_resource(value, where="environment.options.providers.perception")
    if resource.type == "fake":
        return _fake_perception_provider(value)
    if resource.type == "mcp":
        return _mcp_perception_provider(value)
    raise ConfigError(f"unsupported perception provider type {resource.type!r}")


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
    elif backend_resource.type == "remote":
        if artifact_store is None:
            raise ConfigError("environment.options.artifact_root is required for a remote backend")
        backend = _remote_robot_backend(options["backend"])
    elif backend_resource.type == "robocasa":
        if artifact_store is None:
            raise ConfigError(
                "environment.options.artifact_root is required for a RoboCasa backend"
            )
        backend = _robocasa_robot_backend(options["backend"], artifact_store=artifact_store)
    else:  # validation normally catches this; keep the factory defensive for direct callers.
        raise ConfigError(
            "environment.options.backend.type must be 'fake', 'libero', 'remote', or 'robocasa', "
            f"got {backend_resource.type!r}"
        )
    resources: list[object] = [backend]
    try:
        providers = dict(options["providers"])
        vla_provider = _robotics_vla_provider(providers["vla"])
        resources.append(vla_provider)
        perception_provider = _robotics_perception_provider(providers["perception"])
        resources.append(perception_provider)
        executor = RoboticsToolExecutor(
            build_robotics_tool_executors(
                vla_provider=vla_provider,
                perception_provider=perception_provider,
                backend=backend,
            )
        )
        resources = [backend, executor]
        allowed_tools = tuple(getattr(task, "tools", ()) or ())
        bridge = ExecutorToolBridge(
            executor,
            allowed_tool_ids=allowed_tools,
        )
        return RobotEnvironment(
            backend=backend,
            tool_bridge=bridge,
            # Argument validation stays a precondition of execution; the
            # environment resolves requests through the catalog before
            # dispatch, keeping the shared bridge robotics-free.
            catalog=ToolCatalog(ROBOTICS_TOOL_SPECS),
            max_turns=options.get("max_turns"),
            max_episode_steps=options.get("max_episode_steps"),
            tool_timeout_s=options.get("tool_timeout_s"),
            feedback_mode=options.get("feedback_mode", "differentiated"),
            load_artifact=None if artifact_store is None else artifact_store.get,
        )
    except BaseException:
        _shutdown_resources(resources)
        raise
