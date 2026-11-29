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

"""Auxiliary controller planning and local structured-output validation."""

from __future__ import annotations

import copy
import json
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphacore.generation.base import GenerationResponse

from alphaapollo.reasoning.agents._external_agent_runtime.cleanup import _close_all
from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    POLICY_SOURCE_EXTERNAL_AGENT,
    ExternalAgentSession,
    ExternalAuxiliaryError,
    ExternalRunOutcome,
    _plain_json_mapping,
)
from alphaapollo.reasoning.agents._external_agent_runtime.session import _run_external_session
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.records.trajectory.recorder import ensure_safe_environment_input


def _auxiliary_response_format(
    response_format: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, Any]:
    """Validate the supported prompt/local response contract before starting a harness."""

    if response_format is None:
        return None, None
    requested = _plain_json_mapping(response_format, name="response_format")
    kind = requested.get("type")
    if kind == "json_object" and set(requested) == {"type"}:
        return requested, None
    if kind != "json_schema" or set(requested) != {"type", "json_schema"}:
        raise ValueError("response_format must be json_object or json_schema")
    spec = requested["json_schema"]
    if (
        not isinstance(spec, Mapping)
        or set(spec) - {"name", "strict", "schema", "description"}
        or not isinstance(spec.get("name"), str)
        or not spec["name"].strip()
        or not isinstance(spec.get("schema"), Mapping)
        or ("strict" in spec and not isinstance(spec["strict"], bool))
        or ("description" in spec and not isinstance(spec["description"], str))
    ):
        raise ValueError("response_format.json_schema requires a name and schema")
    try:
        json.dumps(requested, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("response_format must contain valid JSON values") from exc

    def check_references(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if key in {"$ref", "$dynamicRef", "$recursiveRef"} and (
                    not isinstance(child, str) or not child.startswith("#")
                ):
                    raise ValueError("response_format only supports local JSON schema references")
                check_references(child)
        elif isinstance(value, list):
            for child in value:
                check_references(child)

    check_references(spec["schema"])
    try:
        from jsonschema.exceptions import SchemaError
        from jsonschema.validators import validator_for
    except ImportError as exc:
        raise ImportError(
            "JSON schema auxiliary planning requires AlphaApollo[math-evolve]"
        ) from exc
    validator_type = validator_for(spec["schema"], default=None)
    if validator_type is None:
        if "$schema" in spec["schema"]:
            raise ValueError("response_format uses an unsupported JSON schema dialect")
        validator_type = validator_for(spec["schema"])
    try:
        validator_type.check_schema(spec["schema"])
    except SchemaError as exc:
        raise ValueError(f"response_format contains an invalid JSON schema: {exc.message}") from exc
    return requested, validator_type(spec["schema"])


def _auxiliary_json(text: str) -> Any:
    """Parse exactly one JSON value, refusing ambiguous keys and non-JSON constants."""

    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON object key: {key}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError(f"invalid JSON constant: {value}")

    try:
        return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_constant)
    except ValueError as exc:
        raise ValueError(f"auxiliary final response must be valid JSON: {exc}") from exc


def _prepare_auxiliary_request(
    *,
    agent: str,
    model: str,
    request_id: str,
    system: str,
    prompt: str,
    response_format: Mapping[str, Any] | None,
) -> tuple[AgentTask, dict[str, Any] | None, Any, dict[str, Any], dict[str, Any]]:
    for name, value in (("request_id", request_id), ("system", system), ("prompt", prompt)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    format_request, validator = _auxiliary_response_format(response_format)
    session_prompt = f"{system}\n\n{prompt}"
    if format_request is not None:
        session_prompt += (
            "\n\nReturn only the final JSON value, without Markdown fences or commentary. "
            "It must satisfy this response format (validated locally):\n"
            + json.dumps(format_request, ensure_ascii=False, sort_keys=True, allow_nan=False)
        )
    ensure_safe_environment_input(session_prompt)
    task = AgentTask(
        task_id=request_id,
        system="",
        prompt=session_prompt,
        model=model,
        routing_key=f"auxiliary:{request_id}",
    )
    external: dict[str, Any] = {
        "agent": agent,
        "model": model,
        "configured_model": model,
        "instruction_delivery": "user_context",
        "events": [],
    }
    if format_request is not None:
        external["response_format"] = {
            "requested": format_request,
            "delivery": "prompt",
            "enforcement": f"local_{format_request['type']}",
            "provider_native": False,
        }
    evidence: dict[str, Any] = {
        "response": None,
        "usage": {},
        "backend_metadata": {
            "policy_source": POLICY_SOURCE_EXTERNAL_AGENT,
            "trainable": False,
            "external": external,
        },
    }
    return task, format_request, validator, external, evidence


def _validate_auxiliary_outcome(
    outcome: ExternalRunOutcome,
    *,
    format_request: Mapping[str, Any] | None,
    validator: Any,
) -> None:
    if outcome.termination_reason != "final":
        raise RuntimeError(f"auxiliary session did not finish: {outcome.termination_reason}")
    if not outcome.final_text.strip():
        raise ValueError("auxiliary session returned an empty final response")
    if format_request is None:
        return
    value = _auxiliary_json(outcome.final_text)
    if format_request["type"] == "json_object" and not isinstance(value, dict):
        raise ValueError("auxiliary response must be a JSON object")
    if validator is not None:
        error = next(validator.iter_errors(value), None)
        if error is not None:
            raise ValueError(f"auxiliary response does not match JSON schema: {error.message}")


def run_auxiliary_generation(
    *,
    agent: str,
    model: str,
    request_id: str,
    system: str,
    prompt: str,
    response_format: Mapping[str, Any] | None,
    keep_workspaces: bool,
    session_factory: Callable[[], ExternalAgentSession],
    tool_bridge_factory: Callable[[Path], Any] | None,
    workspace_base: Callable[[], tuple[Path, Callable[[], None]]],
    close_tool_socket: Callable[[Any], None],
    cleanup_workspace_after_tools: Callable[[Sequence[Any], Callable[[], None]], None],
) -> GenerationResponse:
    """Run controller planning through the same harness without a candidate episode."""

    task, format_request, validator, external, evidence = _prepare_auxiliary_request(
        agent=agent,
        model=model,
        request_id=request_id,
        system=system,
        prompt=prompt,
        response_format=response_format,
    )
    root, cleanup_root = workspace_base()
    workspace: Path | None = None
    tool_socket = None
    sessions: list[ExternalAgentSession] = []
    primary_error: BaseException | None = None
    started = time.perf_counter()
    try:
        workspace = Path(tempfile.mkdtemp(prefix="auxiliary-", dir=root))
        session = session_factory()
        if not isinstance(session, ExternalAgentSession):
            raise TypeError("session_factory must return an ExternalAgentSession")
        sessions.append(session)
        if tool_bridge_factory is not None:
            tool_socket = tool_bridge_factory(workspace)
        started = time.perf_counter()
        outcome = _run_external_session(session, task, workspace=workspace, cancel=None)
        evidence["backend_metadata"]["runtime_seconds"] = time.perf_counter() - started
        if not isinstance(outcome, ExternalRunOutcome):
            raise TypeError("auxiliary session must return ExternalRunOutcome")
        # Capture the paid invocation before checking its answer. Failed
        # attempts must remain journalable when the search controller retries.
        evidence["response"] = outcome.final_text
        evidence["usage"] = copy.deepcopy(dict(outcome.usage))
        evidence["backend_metadata"]["external"] = {
            **copy.deepcopy(dict(outcome.provider_metadata)),
            **external,
            "model": outcome.provider_metadata.get("model") or model,
            "events": [asdict(event) for event in outcome.events],
            "termination_reason": outcome.termination_reason,
        }
        if tool_socket is not None:
            close_tool_socket(tool_socket)
            if tool_socket.errors:
                raise tool_socket.errors[0]
        _validate_auxiliary_outcome(outcome, format_request=format_request, validator=validator)
        return GenerationResponse(
            request_id=request_id,
            content=outcome.final_text,
            finish_reason=outcome.termination_reason,
            usage=evidence["usage"],
            backend_metadata=evidence["backend_metadata"],
        )
    except BaseException as exc:
        primary_error = exc
        evidence["backend_metadata"].setdefault("runtime_seconds", time.perf_counter() - started)
        if isinstance(exc, Exception):
            raise ExternalAuxiliaryError(str(exc), evidence=evidence) from exc
        raise
    finally:
        errors = _close_all(sessions)
        if tool_socket is not None:
            try:
                close_tool_socket(tool_socket)
            except BaseException as exc:  # noqa: BLE001 - retain primary failure
                errors.append(exc)

        def cleanup_workspace() -> None:
            if not keep_workspaces:
                if workspace is not None:
                    shutil.rmtree(workspace, ignore_errors=True)
                cleanup_root()

        cleanup_workspace_after_tools(
            [] if tool_socket is None else [tool_socket], cleanup_workspace
        )
        if errors and primary_error is None:
            if not isinstance(errors[0], Exception):
                raise errors[0]
            raise ExternalAuxiliaryError(str(errors[0]), evidence=evidence) from errors[0]
