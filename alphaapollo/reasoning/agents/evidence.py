# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Canonical JSON evidence projections for Reasoning runtime records."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentResult, AgentTask, AgentTurn

AGENT_TRAJECTORY_SCHEMA_VERSION = 1


def agent_trajectory_record(result: AgentResult) -> dict[str, Any]:
    """Project one complete Agent trajectory without reflecting runtime objects."""

    if not isinstance(result, AgentResult):
        raise TypeError("result must be an AgentResult")
    return {
        "agent_trajectory_schema_version": AGENT_TRAJECTORY_SCHEMA_VERSION,
        "task_id": result.task_id,
        "final_text": result.final_text,
        "termination_reason": result.termination_reason,
        "output_truncated": result.output_truncated,
        "metadata": json_mapping(result.metadata, where="AgentResult.metadata"),
        "turns": [_agent_turn_record(turn) for turn in result.turns],
    }


def _agent_turn_record(turn: AgentTurn) -> dict[str, Any]:
    return {
        "index": turn.index,
        "generation_request": _generation_request_record(turn.generation_request),
        "generation_response": generation_response_record(turn.generation_response),
        "environment_transition": environment_transition_record(turn.environment_transition),
    }


def _generation_request_record(request: object) -> dict[str, Any]:
    sampling = getattr(request, "sampling", None)
    if sampling is None:
        raise TypeError("generation request has no sampling record")
    return {
        "request_id": _required_string_attribute(request, "request_id"),
        "model": _required_string_attribute(request, "model"),
        "messages": json_value(getattr(request, "messages", ())),
        "sampling": {
            "temperature": json_value(sampling.temperature),
            "max_tokens": json_value(sampling.max_tokens),
            "top_p": json_value(getattr(sampling, "top_p", 1.0)),
        },
        "group_id": json_value(getattr(request, "group_id", "")),
        "sample_id": json_value(getattr(request, "sample_id", 0)),
        "tools": json_value(getattr(request, "tools", ())),
        "tool_choice": json_value(getattr(request, "tool_choice", None)),
        "provider_options": json_mapping(
            getattr(request, "provider_options", {}),
            where="GenerationRequest.provider_options",
        ),
        "routing_key": json_value(getattr(request, "routing_key", "")),
    }


def generation_response_record(response: object) -> dict[str, Any]:
    """Project a Generation response through its explicit durable fields."""

    return {
        "request_id": _required_string_attribute(response, "request_id"),
        "group_id": json_value(getattr(response, "group_id", "")),
        "sample_id": json_value(getattr(response, "sample_id", 0)),
        "content": json_value(response.content),
        "reasoning_content": json_value(getattr(response, "reasoning_content", None)),
        "finish_reason": json_value(getattr(response, "finish_reason", None)),
        "tool_calls": [
            wire_generation_tool_call(call) for call in (getattr(response, "tool_calls", ()) or ())
        ],
        "usage": json_mapping(getattr(response, "usage", {}), where="GenerationResponse.usage"),
        "backend_metadata": json_mapping(
            getattr(response, "backend_metadata", {}),
            where="GenerationResponse.backend_metadata",
        ),
        "prompt_token_ids": json_value(getattr(response, "prompt_token_ids", None)),
        "response_token_ids": json_value(getattr(response, "response_token_ids", None)),
        "response_logprobs": json_value(getattr(response, "response_logprobs", None)),
        "provenance": generation_provenance_record(getattr(response, "provenance", None)),
    }


def wire_generation_tool_call(call: object) -> dict[str, Any]:
    """Render one Generation tool call in its OpenAI wire shape."""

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


def generation_provenance_record(provenance: object | None) -> dict[str, Any] | None:
    if provenance is None:
        return None
    return {
        "policy_model": _required_string_attribute(provenance, "policy_model"),
        "tokenizer_id": _required_string_attribute(provenance, "tokenizer_id"),
        "weights_version": json_value(getattr(provenance, "weights_version", "")),
        "tokenizer_fingerprint": json_value(getattr(provenance, "tokenizer_fingerprint", "")),
        "chat_template_fingerprint": json_value(
            getattr(provenance, "chat_template_fingerprint", "")
        ),
        "actor": json_value(getattr(provenance, "actor", "")),
    }


def environment_transition_record(transition: object) -> dict[str, Any]:
    """Project an Environment transition through its explicit durable fields."""

    record = {
        "observation": _environment_observation_record(transition.observation),
        "reward": json_value(transition.reward),
        "done": json_value(transition.done),
        "success": json_value(getattr(transition, "success", None)),
        "response_format_valid": json_value(getattr(transition, "response_format_valid", True)),
        "env_action_valid": json_value(getattr(transition, "env_action_valid", True)),
        "termination_reason": json_value(transition.termination_reason),
        "metadata": json_mapping(
            transition.metadata,
            where="EnvironmentTransition.metadata",
        ),
    }
    executed_action = getattr(transition, "executed_action", None)
    if executed_action is not None:
        record["executed_action"] = json_value(executed_action)
    return record


def _environment_observation_record(observation: object) -> Any:
    to_dict = getattr(observation, "to_dict", None)
    if callable(to_dict):
        projected = to_dict()
        if not isinstance(projected, Mapping):
            raise TypeError("Environment observation to_dict() must return a mapping")
        return json_mapping(projected, where="EnvironmentObservation.to_dict()")
    return json_value(observation)


def _required_string_attribute(value: object, name: str) -> str:
    result = getattr(value, name, None)
    if not isinstance(result, str):
        raise TypeError(f"{type(value).__name__}.{name} must be a string")
    return result


def json_mapping(value: object, *, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{where} must be a mapping")
    return {str(key): json_value(item) for key, item in value.items()}


def json_value(value: object) -> Any:
    """Normalize an already-structured JSON value without object reflection."""

    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("cannot persist non-finite float")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [json_value(item) for item in value]
        return sorted(converted, key=lambda item: json.dumps(item, sort_keys=True))
    raise TypeError(f"cannot encode non-JSON value of type {type(value).__name__}")


_PARTIAL_AGENT_ATTRIBUTE = "_alphaapollo_partial_agent_evidence"
_PARTIAL_OUTCOME_ATTRIBUTE = "_alphaapollo_partial_external_outcome"


@dataclass(frozen=True, slots=True)
class PartialAgentEvidence:
    """Model turns an Agent completed before its invocation failed.

    A failed invocation produces no AgentResult for the workflow, so its turns
    would otherwise vanish with the exception. The evidence rides on that
    exception unchanged; it is never a result, answer, or candidate.
    """

    task: AgentTask
    result: AgentResult


def attach_partial_agent_evidence(
    error: BaseException, task: AgentTask, result: AgentResult
) -> None:
    """Record the completed turns of a failing invocation on its exception."""

    if not isinstance(task, AgentTask) or not isinstance(result, AgentResult):
        raise TypeError("partial evidence requires an AgentTask and an AgentResult")
    if getattr(error, _PARTIAL_AGENT_ATTRIBUTE, None) is None:
        try:
            setattr(error, _PARTIAL_AGENT_ATTRIBUTE, PartialAgentEvidence(task, result))
        except (AttributeError, TypeError):
            pass


def attach_partial_external_outcome(error: BaseException, outcome: object) -> None:
    """Keep a harness outcome on the exception that rejected it, for projection."""

    if getattr(error, _PARTIAL_OUTCOME_ATTRIBUTE, None) is None:
        try:
            setattr(error, _PARTIAL_OUTCOME_ATTRIBUTE, outcome)
        except (AttributeError, TypeError):
            pass


def partial_external_outcome(error: BaseException) -> object | None:
    """Return a harness outcome kept on ``error`` itself, if any."""

    return getattr(error, _PARTIAL_OUTCOME_ATTRIBUTE, None)


def partial_agent_evidence(error: BaseException) -> tuple[PartialAgentEvidence, ...]:
    """Collect partial invocation evidence along an exception's cause chain."""

    found: list[PartialAgentEvidence] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        evidence = getattr(current, _PARTIAL_AGENT_ATTRIBUTE, None)
        if isinstance(evidence, PartialAgentEvidence) and all(
            item is not evidence for item in found
        ):
            found.append(evidence)
        current = current.__cause__ or current.__context__
    return tuple(found)


__all__ = [
    "PartialAgentEvidence",
    "attach_partial_agent_evidence",
    "attach_partial_external_outcome",
    "partial_agent_evidence",
    "partial_external_outcome",
    "AGENT_TRAJECTORY_SCHEMA_VERSION",
    "agent_trajectory_record",
    "environment_transition_record",
    "generation_response_record",
    "generation_provenance_record",
    "json_mapping",
    "json_value",
    "wire_generation_tool_call",
]
