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

"""Canonical command and composition root for configured Reasoning Workflows.

The module intentionally contains a closed resource registry.  Configuration
may select one of the implementations named below, but it cannot import Python
objects, evaluate expressions, or otherwise turn data into executable code.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn

from alphaapollo.reasoning.runtime import AgentResult, AgentTurn, AlphaApolloAgentRuntime
from alphaapollo.reasoning.verification import (
    AgentVerifier,
    AgentVerifierConfig,
    Lean4Verifier,
    SandboxLean4Runner,
    TemplateLean4SourceBuilder,
    VerificationResult,
)
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RoleConfig,
    RunConfig,
    WorkflowConfig,
    _thaw_json,
    compose_config_mapping,
    parse_run_config,
)
from alphaapollo.workflows.config import read_config_mapping as read_config_mapping
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.workflow import StepResult, Workflow, WorkflowInput, WorkflowResult

__all__ = ["load_prepared_inputs", "main", "read_config_mapping", "run_workflow"]

_WORKFLOW_RESULT_SCHEMA_VERSION = 1
_AGENT_TRAJECTORY_SCHEMA_VERSION = 1


class _ArgumentExit(Exception):
    def __init__(self, status: int, message: str | None = None) -> None:
        self.status = status
        self.message = message
        super().__init__(message)


class _ReturningArgumentParser(argparse.ArgumentParser):
    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        raise _ArgumentExit(status, message)


class _InputDataError(ValueError):
    """A prepared dataset does not satisfy its explicit field mapping."""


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


def _wire_generation_tool_call(call: object) -> dict[str, Any]:
    renderer = getattr(call, "to_openai_tool_call", None)
    if callable(renderer):
        rendered = renderer()
        if not isinstance(rendered, Mapping):
            raise TypeError("tool call renderer must return a mapping")
        return dict(rendered)
    if isinstance(call, Mapping):
        return dict(call)
    call_id = getattr(call, "id", None)
    name = getattr(call, "name", None)
    arguments = getattr(call, "arguments", None)
    call_type = getattr(call, "type", "function")
    if not all(isinstance(value, str) for value in (call_id, name, arguments, call_type)):
        raise TypeError("Generation response tool call is malformed")
    return {
        "id": call_id,
        "type": call_type,
        "function": {"name": name, "arguments": arguments},
    }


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


@dataclass(frozen=True, slots=True)
class _AgentVerifierSpec:
    role: RoleConfig
    runtime_key: str
    config: AgentVerifierConfig


def main(argv: Sequence[str] | None = None) -> int:
    """Run one configured Workflow and return a stable process exit code."""

    parser = _argument_parser()
    try:
        namespace = parser.parse_args(argv)
    except _ArgumentExit as exc:
        if exc.message:
            stream = sys.stderr if exc.status else sys.stdout
            print(exc.message, end="", file=stream)
        return exc.status

    source = Path(namespace.config).resolve()
    try:
        raw = compose_config_mapping(source)
        for override in namespace.overrides:
            _apply_override(raw, override)
        config = parse_run_config(raw, base_dir=source.parent)
        _validate_composition_config(config)
        prepared_inputs = load_prepared_inputs(config)
    except (ConfigError, _InputDataError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        if config.evaluation is None:
            run_workflow(config, inputs=prepared_inputs)
        else:
            from alphaapollo.workflows.evaluation.cli import run_evaluation

            run_evaluation(config, workdir=config.output.directory)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("workflow cancelled", file=sys.stderr)
        return 130
    except BaseException as exc:  # noqa: BLE001 - command boundary reports without traceback
        print(f"workflow failed: {exc}", file=sys.stderr)
        return 1
    return 0


def run_workflow(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
) -> list[WorkflowResult]:
    """Compose, execute, persist, and clean up one validated Workflow run."""

    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    verifier_specs = _validate_composition_config(config)
    materialized_inputs = (
        load_prepared_inputs(config) if inputs is None else _validate_injected_inputs(inputs)
    )
    workflow = Workflow.from_config(_effective_workflow_config(config, verifier_specs))
    owned: list[object] = []
    primary_error: BaseException | None = None
    try:
        environment_factory = _environment_factory(config.environment)
        needed_runtime_keys = _needed_runtime_keys(config, verifier_specs)
        runtimes: dict[str, object] = {}
        verifier_formats = _fake_verifier_formats(verifier_specs)
        for name in sorted(needed_runtime_keys):
            runtime, backend = _build_runtime(
                name,
                config.runtimes[name],
                environment_factory=environment_factory,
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

        executor = WorkflowExecutor(workflow, runtimes, verifiers)  # type: ignore[arg-type]
        results = executor.run_batch(materialized_inputs)
        _persist_results(config, results)
        return results
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_error = _shutdown_resources(owned)
        if primary_error is None and cleanup_error is not None:
            raise cleanup_error


def _argument_parser() -> _ReturningArgumentParser:
    parser = _ReturningArgumentParser(
        prog="python -m alphaapollo.workflows.main",
        description="Run a validated AlphaApollo Reasoning Workflow.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", required=True, help="JSON or YAML RunConfig path")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="A.B=VALUE",
        help="override one mapping value; may be repeated",
    )
    return parser


def _apply_override(raw: dict[str, Any], expression: str) -> None:
    if "=" not in expression:
        raise ConfigError(f"override {expression!r} must use a.b=value syntax")
    dotted, encoded = expression.split("=", 1)
    parts = dotted.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        raise ConfigError(f"override path {dotted!r} must contain dotted identifiers")
    value = _parse_override_value(encoded)
    cursor: dict[str, Any] = raw
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            raise ConfigError(f"override path {dotted!r} crosses non-mapping key {part!r}")
        cursor = child
    cursor[parts[-1]] = value


def _parse_override_value(encoded: str) -> Any:
    try:
        import yaml
    except ImportError:
        try:
            return json.loads(encoded)
        except json.JSONDecodeError:
            return encoded
    try:
        return yaml.safe_load(encoded)
    except Exception as exc:
        raise ConfigError(f"could not parse override value {encoded!r}: {exc}") from exc


def _validate_composition_config(
    config: RunConfig,
) -> dict[str, _AgentVerifierSpec | None]:
    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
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
        if resource.type == "lean4":
            for role in unique_roles:
                _validate_lean4_role(role)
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
    """Reject an Environment that no runtime can use, and a missing required one.

    An external agent owns its own loop, so ``environment.type: none`` is the only
    honest declaration for a run built entirely from them.  Accepting a configured
    Environment that nothing consumes would silently ignore operator intent.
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
    external_runtimes = [name for name in needed if config.runtimes[name].type == "external"]
    # A workflow that references no runtime at all (deterministic verification
    # only) is not evidence that the Environment is unusable.
    if external_runtimes and not alphaapollo_runtimes:
        raise ConfigError(
            f"environment.type {config.environment.type!r} is configured but every referenced "
            "runtime is external and owns its own loop; use environment.type 'none'"
        )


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


def _validate_lean4_role(role: RoleConfig) -> None:
    """Reject AgentVerifier-only role fields for a deterministic verifier."""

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
            f"lean4 verifier role {role.id!r} cannot configure AgentVerifier-only fields: "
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
        allowed={"backend", "model", "sampling", "max_turns", "tools"},
        required={"backend", "model"},
        where=f"{where}.options",
    )
    _non_empty_string(options["model"], f"{where}.options.model")
    max_turns = options.get("max_turns", 6)
    _positive_int(max_turns, f"{where}.options.max_turns")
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

    session = dict(_thaw_json(resource.options).get("session", {}))
    if not tool_ids:
        return session
    declared = dict(session.get("mcp_servers") or {})
    if BRIDGE_SERVER_NAME in declared:
        raise ConfigError(
            f"{where}.options grants tools and also declares an "
            f"{BRIDGE_SERVER_NAME!r} MCP server; declare one or the other"
        )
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
    if resource.type != "default":
        raise ConfigError(
            f"environment.type must be 'default', 'text_only', or 'none', got {resource.type!r}"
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
    if resource.type != "lean4":
        raise ConfigError(f"{where}.type must be 'agent' or 'lean4', got {resource.type!r}")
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

    from alphaapollo.common.execution.tools import ToolCatalog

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
) -> None:
    runtime_names = _needed_runtime_keys(config, verifier_specs)
    native_names = [name for name in runtime_names if config.runtimes[name].type != "external"]
    schemas_by_runtime = {
        name: _runtime_tool_schemas(config, verifier_specs, name) for name in runtime_names
    }
    if config.environment.type == "text_only" and any(
        schemas_by_runtime[name] for name in native_names
    ):
        raise ConfigError("native tools require environment.type='default'")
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
                resource, _runtime_tool_ids(config, verifier_specs, name), where=where
            ),
            where=f"{where}.options.session",
        )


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
        # An external agent owns its loop, so there is no Generation backend and
        # no Environment factory to hand it; granted tools reach it over MCP.
        return _build_external_runtime(resource, options, tool_ids, where=f"runtimes.{name}"), None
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
    where: str,
) -> object:
    from alphaapollo.reasoning.runtime.external import session_factory
    from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

    agent = options["agent"]
    return ExternalAgentRuntime(
        session_factory(agent, _external_session_options(resource, tool_ids, where=where)),
        agent=agent,
        model=options["model"],
        workspace_root=options.get("workspace_root"),
        keep_workspaces=options.get("keep_workspaces", False),
        concurrency=options.get("concurrency", 1),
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

            environment = DefaultEnvironment(
                tool_bridge=tool_bridge,
                max_steps=options.get("max_steps"),
                tool_timeout_s=options.get("tool_timeout_s"),
                execution_mode=options.get("execution_mode", "default"),
                feedback_mode=options.get("feedback_mode", "differentiated"),
                # In-loop grading is a training affordance: it needs gold inside
                # the episode to produce a reward. Evaluation grades out of loop
                # and its config parser refuses this option outright.
                grader_id=options.get("grader_id"),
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


def load_prepared_inputs(config: RunConfig) -> tuple[WorkflowInput, ...]:
    """Load the public prepared dataset through ``RunConfig``'s field whitelist."""

    dataset = config.dataset
    if dataset.format == "json":
        records = _read_json_records(dataset.path, dataset.split)
    elif dataset.format == "jsonl":
        records = _read_jsonl_records(dataset.path, dataset.split)
    else:
        records = _read_parquet_records(dataset.path, dataset.split)
    return _records_to_inputs(records, config)


_load_prepared_inputs = load_prepared_inputs


def _read_json_records(path: Path, split: str | None) -> list[Mapping[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise _InputDataError(f"could not read prepared JSON dataset {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise _InputDataError(f"invalid prepared JSON dataset {path}: {exc}") from exc
    selected_top_level_split = split is not None and isinstance(raw, Mapping)
    if selected_top_level_split:
        if split not in raw:
            raise _InputDataError(f"prepared JSON dataset has no split {split!r}")
        raw = raw[split]
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise _InputDataError("prepared JSON dataset must contain an array of records")
    records = _record_mappings(raw, where=f"prepared JSON dataset {path}")
    # A top-level {"train": [...], "test": [...]} mapping already selected the
    # requested split.  Its child records need not redundantly carry a ``split``
    # field.  Flat record arrays still require complete explicit split labels.
    return records if selected_top_level_split else _filter_split(records, split)


def _read_jsonl_records(path: Path, split: str | None) -> list[Mapping[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise _InputDataError(f"could not read prepared JSONL dataset {path}: {exc}") from exc
    records: list[Mapping[str, Any]] = []
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise _InputDataError(
                f"invalid JSON on line {line_number} of prepared dataset {path}: {exc}"
            ) from exc
        if not isinstance(value, Mapping):
            raise _InputDataError(
                f"line {line_number} of prepared dataset {path} must be an object"
            )
        records.append(value)
    return _filter_split(records, split)


def _read_parquet_records(path: Path, split: str | None) -> list[Mapping[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise _InputDataError("Parquet input requires the optional 'pyarrow' dependency") from exc
    try:
        records = parquet.read_table(path).to_pylist()
    except Exception as exc:
        raise _InputDataError(f"could not read prepared Parquet dataset {path}: {exc}") from exc
    return _filter_split(_record_mappings(records, where=f"prepared Parquet dataset {path}"), split)


def _record_mappings(values: Sequence[object], *, where: str) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for index, value in enumerate(values):
        if not isinstance(value, Mapping):
            raise _InputDataError(f"{where} record {index} must be an object")
        records.append(value)
    return records


def _filter_split(records: list[Mapping[str, Any]], split: str | None) -> list[Mapping[str, Any]]:
    if split is None:
        return records
    missing = [index for index, record in enumerate(records) if "split" not in record]
    if missing:
        raise _InputDataError(
            f"prepared dataset declares split {split!r}, but records have no complete "
            f"split field (first missing record: {missing[0]})"
        )
    selected = [record for record in records if record.get("split") == split]
    if not selected:
        raise _InputDataError(f"prepared dataset contains no records for split {split!r}")
    return selected


def _records_to_inputs(
    records: Sequence[Mapping[str, Any]], config: RunConfig
) -> tuple[WorkflowInput, ...]:
    dataset = config.dataset
    inputs: list[WorkflowInput] = []
    for index, record in enumerate(records):
        required = {dataset.input_key, *dataset.metadata_keys}
        if dataset.id_key is not None:
            required.add(dataset.id_key)
        missing = sorted(key for key in required if key not in record)
        if missing:
            raise _InputDataError(f"prepared dataset record {index} is missing fields: {missing}")
        problem = record[dataset.input_key]
        if not isinstance(problem, str) or not problem.strip():
            raise _InputDataError(
                f"prepared dataset record {index} field {dataset.input_key!r} "
                "must be a non-empty string"
            )
        raw_id = index if dataset.id_key is None else record[dataset.id_key]
        if (
            raw_id is None
            or isinstance(raw_id, (Mapping, Sequence))
            and not isinstance(raw_id, (str, bytes))
        ):
            raise _InputDataError(f"prepared dataset record {index} id must be a string or scalar")
        input_id = str(raw_id)
        if not input_id.strip():
            raise _InputDataError(f"prepared dataset record {index} has an empty id")
        # This explicit whitelist is the anti-leak boundary.  Every other source
        # field, including answers, labels, and reference solutions, is discarded.
        metadata = {key: record[key] for key in dataset.metadata_keys}
        try:
            inputs.append(WorkflowInput(input_id=input_id, problem=problem, metadata=metadata))
        except (TypeError, ValueError) as exc:
            raise _InputDataError(f"invalid prepared dataset record {index}: {exc}") from exc
    return _validate_injected_inputs(inputs)


def _validate_injected_inputs(inputs: Sequence[WorkflowInput]) -> tuple[WorkflowInput, ...]:
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence of WorkflowInput objects")
    materialized = tuple(inputs)
    for index, item in enumerate(materialized):
        if not isinstance(item, WorkflowInput):
            raise TypeError(f"inputs[{index}] must be a WorkflowInput")
    ids = [item.input_id for item in materialized]
    if len(set(ids)) != len(ids):
        raise ValueError("WorkflowInput ids must be unique")
    return materialized


def _persist_results(config: RunConfig, results: Sequence[WorkflowResult]) -> None:
    # ``workflow_results`` is the versioned orchestration index.  It deliberately
    # contains only output summaries and stable task-id references; complete model
    # turns have exactly one owner in ``trajectories.jsonl`` below.
    result_records = [_workflow_result_record(result) for result in results]
    trajectories = [_agent_trajectory_record(result) for result in _trajectory_results(results)]
    if config.output.format == "jsonl":
        result_name = "workflow_results.jsonl"
        result_payload = _encode_jsonl(result_records)
    else:
        result_name = "workflow_results.json"
        result_payload = _encode_json(result_records)
    trajectory_payload = _encode_jsonl(trajectories)

    # Complete both projections and JSON encodings before the first filesystem
    # write.  A malformed provider/Environment record therefore cannot leave a
    # Workflow index that points at a missing trajectory file.
    directory = config.output.directory
    directory.mkdir(parents=True, exist_ok=True)
    (directory / result_name).write_text(result_payload, encoding="utf-8")
    (directory / "trajectories.jsonl").write_text(trajectory_payload, encoding="utf-8")


def _workflow_result_record(result: WorkflowResult) -> dict[str, Any]:
    """Project one in-process result onto the stable orchestration file shape."""

    return {
        "workflow_result_schema_version": _WORKFLOW_RESULT_SCHEMA_VERSION,
        "input_id": result.input_id,
        "workflow_name": result.workflow_name,
        "status": result.status,
        "selected_step_id": result.selected_step_id,
        "selected_branch_index": result.selected_branch_index,
        "trajectory_refs": list(result.trajectory_refs),
        "output": (
            None
            if result.output is None
            else _workflow_output_record(result.output, include_payload=True)
        ),
        "steps": [_step_result_record(step) for step in result.steps],
    }


def _step_result_record(step: StepResult) -> dict[str, Any]:
    # StepResult is intentionally not reflected: adding an in-process field must
    # not silently mutate the durable file format.
    return {
        "input_id": step.input_id,
        "step_id": step.step_id,
        "role": step.role,
        "iteration": step.iteration,
        "branch_index": step.branch_index,
        "output": _workflow_output_record(step.output, include_payload=False),
    }


def _workflow_output_record(
    output: AgentResult | VerificationResult,
    *,
    include_payload: bool,
) -> dict[str, Any]:
    if isinstance(output, AgentResult):
        record: dict[str, Any] = {
            "kind": "agent",
            "task_id": output.task_id,
            "trajectory_ref": output.task_id,
            "termination_reason": output.termination_reason,
        }
        if include_payload:
            record.update(
                {
                    "final_text": output.final_text,
                    "metadata": _json_mapping(output.metadata, where="AgentResult.metadata"),
                }
            )
        return record
    agent_ref = output.agent_result.task_id if output.agent_result is not None else None
    record = {
        "kind": "verification",
        "request_id": output.request_id,
        "verdict": output.verdict,
        "candidate_ref": output.candidate_ref,
        "candidate_sha256": output.candidate_sha256,
        "agent_trajectory_ref": agent_ref,
        "trust_level": output.trust_level,
        "false_positive_risk": output.false_positive_risk,
        "witness": _witness_record(output.witness),
        "certified": output.certified,
    }
    if include_payload:
        record.update(
            {
                "candidate": output.candidate,
                "feedback": output.feedback,
                "details": _json_mapping(
                    output.details,
                    where="VerificationResult.details",
                ),
            }
        )
    return record


def _trajectory_results(results: Sequence[WorkflowResult]) -> list[AgentResult]:
    ordered: list[AgentResult] = []
    seen: set[str] = set()
    for workflow_result in results:
        for step in workflow_result.steps:
            agent_result: AgentResult | None
            if isinstance(step.output, AgentResult):
                agent_result = step.output
            elif isinstance(step.output, VerificationResult):
                agent_result = step.output.agent_result
            else:  # pragma: no cover - protected by StepResult validation
                agent_result = None
            if agent_result is not None and agent_result.task_id not in seen:
                seen.add(agent_result.task_id)
                ordered.append(agent_result)
    return ordered


def _agent_trajectory_record(result: AgentResult) -> dict[str, Any]:
    """Project the complete Agent trajectory without reflecting runtime objects."""

    return {
        "agent_trajectory_schema_version": _AGENT_TRAJECTORY_SCHEMA_VERSION,
        "task_id": result.task_id,
        "final_text": result.final_text,
        "termination_reason": result.termination_reason,
        "metadata": _json_mapping(result.metadata, where="AgentResult.metadata"),
        "turns": [_agent_turn_record(turn) for turn in result.turns],
    }


def _agent_turn_record(turn: AgentTurn) -> dict[str, Any]:
    return {
        "index": turn.index,
        "generation_request": _generation_request_record(turn.generation_request),
        "generation_response": _generation_response_record(turn.generation_response),
        "environment_transition": _environment_transition_record(turn.environment_transition),
    }


def _generation_request_record(request: object) -> dict[str, Any]:
    sampling = getattr(request, "sampling", None)
    if sampling is None:
        raise TypeError("generation request has no sampling record")
    return {
        "request_id": _required_string_attribute(request, "request_id"),
        "model": _required_string_attribute(request, "model"),
        "messages": _json_value(getattr(request, "messages", ())),
        "sampling": {
            "temperature": _json_value(sampling.temperature),
            "max_tokens": _json_value(sampling.max_tokens),
            "top_p": _json_value(getattr(sampling, "top_p", 1.0)),
        },
        "group_id": _json_value(getattr(request, "group_id", "")),
        "sample_id": _json_value(getattr(request, "sample_id", 0)),
        "tools": _json_value(getattr(request, "tools", ())),
        "tool_choice": _json_value(getattr(request, "tool_choice", None)),
        "provider_options": _json_mapping(
            getattr(request, "provider_options", {}),
            where="GenerationRequest.provider_options",
        ),
        "routing_key": _json_value(getattr(request, "routing_key", "")),
    }


def _generation_response_record(response: object) -> dict[str, Any]:
    return {
        "request_id": _required_string_attribute(response, "request_id"),
        "group_id": _json_value(getattr(response, "group_id", "")),
        "sample_id": _json_value(getattr(response, "sample_id", 0)),
        "content": _json_value(response.content),
        "reasoning_content": _json_value(getattr(response, "reasoning_content", None)),
        "finish_reason": _json_value(getattr(response, "finish_reason", None)),
        "tool_calls": [
            _wire_generation_tool_call(call) for call in (getattr(response, "tool_calls", ()) or ())
        ],
        "usage": _json_mapping(getattr(response, "usage", {}), where="GenerationResponse.usage"),
        "backend_metadata": _json_mapping(
            getattr(response, "backend_metadata", {}),
            where="GenerationResponse.backend_metadata",
        ),
        "prompt_token_ids": _json_value(getattr(response, "prompt_token_ids", None)),
        "response_token_ids": _json_value(getattr(response, "response_token_ids", None)),
        "response_logprobs": _json_value(getattr(response, "response_logprobs", None)),
        "provenance": _generation_provenance_record(getattr(response, "provenance", None)),
    }


def _generation_provenance_record(provenance: object | None) -> dict[str, Any] | None:
    if provenance is None:
        return None
    return {
        "policy_model": _required_string_attribute(provenance, "policy_model"),
        "tokenizer_id": _required_string_attribute(provenance, "tokenizer_id"),
        "weights_version": _json_value(getattr(provenance, "weights_version", "")),
        "tokenizer_fingerprint": _json_value(getattr(provenance, "tokenizer_fingerprint", "")),
        "chat_template_fingerprint": _json_value(
            getattr(provenance, "chat_template_fingerprint", "")
        ),
        "actor": _json_value(getattr(provenance, "actor", "")),
    }


def _environment_transition_record(transition: object) -> dict[str, Any]:
    return {
        "observation": _environment_observation_record(transition.observation),
        "reward": _json_value(transition.reward),
        "done": _json_value(transition.done),
        "success": _json_value(getattr(transition, "success", None)),
        "response_format_valid": _json_value(getattr(transition, "response_format_valid", True)),
        "env_action_valid": _json_value(getattr(transition, "env_action_valid", True)),
        "termination_reason": _json_value(transition.termination_reason),
        "metadata": _json_mapping(transition.metadata, where="EnvironmentTransition.metadata"),
    }


def _environment_observation_record(observation: object) -> Any:
    """Project #195's explicit observation record without reflecting objects."""

    to_dict = getattr(observation, "to_dict", None)
    if callable(to_dict):
        projected = to_dict()
        if not isinstance(projected, Mapping):
            raise TypeError("Environment observation to_dict() must return a mapping")
        return _json_mapping(projected, where="EnvironmentObservation.to_dict()")
    return _json_value(observation)


def _witness_record(witness: object | None) -> Any:
    if witness is None or isinstance(witness, (str, int, float, bool, Mapping, list, tuple)):
        return _json_value(witness)
    reference = getattr(witness, "reference", witness)
    reference_fields = {
        name: _json_value(getattr(reference, name, None))
        for name in (
            "id",
            "location",
            "version",
            "hash",
            "type",
            "created_by",
            "contamination_flags",
        )
    }
    if reference_fields["id"] is None:
        raise TypeError(f"cannot persist witness of type {type(witness).__name__}")
    return {
        "request_sha256": _json_value(getattr(witness, "request_sha256", None)),
        "checker_id": _json_value(getattr(witness, "checker_id", None)),
        "checker_version": _json_value(getattr(witness, "checker_version", None)),
        "reference": reference_fields,
    }


def _required_string_attribute(value: object, name: str) -> str:
    result = getattr(value, name, None)
    if not isinstance(result, str):
        raise TypeError(f"{type(value).__name__}.{name} must be a string")
    return result


def _json_mapping(value: object, *, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping")
    return {str(key): _json_value(item) for key, item in value.items()}


def _encode_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def _encode_jsonl(values: Sequence[object]) -> str:
    lines = [
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) for value in values
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _json_value(value: object) -> Any:
    """Normalize already-structured JSON values without object reflection."""

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("cannot persist non-finite float")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [_json_value(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    raise TypeError(f"cannot encode non-JSON value of type {type(value).__name__}")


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


if __name__ == "__main__":  # pragma: no cover - exercised through main(argv)
    raise SystemExit(main())
