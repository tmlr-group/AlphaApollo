"""Math checkpoint records: typed trajectory, search context and random-state codecs.

This is a data-only boundary. Candidate scheduling and search policy stay in
``math``; JSONL framing and crash-tail repair stay in ``_journal``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass

from alphaapollo.reasoning.agents import AgentResult, AgentTurn
from alphaapollo.reasoning.agents.model import (
    GenerationRequest,
    GenerationResponse,
    Provenance,
    SamplingOptions,
    ToolCall,
)
from alphaapollo.reasoning.search.population import SampledContext as _SampledContext
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.tool_execution.environments.base import EnvironmentTransition


def _agent_result_record(result: AgentResult) -> dict[str, object]:
    """Serialize the stable typed trajectory without executable object payloads."""

    value = _json_record(result, where="AgentResult")
    if not isinstance(value, Mapping):
        raise TypeError("AgentResult snapshot must be a mapping")
    return {"version": 1, "value": value}


def _result_from_journal(
    event: Mapping[str, object],
    *,
    line_number: int,
) -> AgentResult:
    try:
        snapshot = _required_mapping(event.get("result"), where="result")
        if snapshot.get("version") != 1:
            raise ValueError("unsupported result snapshot version")
        result_values = dict(_required_mapping(snapshot.get("value"), where="result.value"))
        turn_values = result_values.pop("turns")
        if isinstance(turn_values, (str, bytes)) or not isinstance(turn_values, Sequence):
            raise TypeError("result turns must be a sequence")
        turns: list[AgentTurn] = []
        for turn_value in turn_values:
            turn_fields = dict(_required_mapping(turn_value, where="result.turn"))
            request_fields = dict(
                _required_mapping(
                    turn_fields.pop("generation_request"),
                    where="result.turn.generation_request",
                )
            )
            messages = request_fields.get("messages")
            tools = request_fields.get("tools", ())
            if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
                raise TypeError("generation request messages must be a sequence")
            if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
                raise TypeError("generation request tools must be a sequence")
            request_fields["messages"] = tuple(messages)
            request_fields["tools"] = tuple(tools)
            request_fields["sampling"] = SamplingOptions(
                **dict(
                    _required_mapping(
                        request_fields["sampling"],
                        where="result.turn.generation_request.sampling",
                    )
                )
            )
            response_fields = dict(
                _required_mapping(
                    turn_fields.pop("generation_response"),
                    where="result.turn.generation_response",
                )
            )
            response_fields["tool_calls"] = tuple(
                ToolCall(**dict(_required_mapping(item, where="generation tool call")))
                for item in response_fields.get("tool_calls", ())
            )
            provenance = response_fields.get("provenance")
            if provenance is not None:
                response_fields["provenance"] = Provenance(
                    **dict(
                        _required_mapping(
                            provenance,
                            where="generation provenance",
                        )
                    )
                )
            request = GenerationRequest(**request_fields)
            response = GenerationResponse(**response_fields)
            if response.request_id != request.request_id:
                raise ValueError("generation response identity does not match its request")
            transition = EnvironmentTransition(
                **dict(
                    _required_mapping(
                        turn_fields.pop("environment_transition"),
                        where="result.turn.environment_transition",
                    )
                )
            )
            turns.append(
                AgentTurn(
                    generation_request=request,
                    generation_response=response,
                    environment_transition=transition,
                    **turn_fields,
                )
            )
        result_values.pop("output_truncated", None)
        return AgentResult(turns=tuple(turns), **result_values)
    except (KeyError, OverflowError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"MathMemory checkpoint line {line_number} has an invalid result snapshot"
        ) from exc


def _sampled_context_from_record(
    event: Mapping[str, object],
    *,
    programs: Mapping[str, object],
    line_number: int,
) -> _SampledContext:
    parent_id = _required_event_text(event, "parent_id", line_number=line_number)
    if parent_id not in programs:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} selects a missing parent")
    context_value = event.get("context")
    if isinstance(context_value, (str, bytes)) or not isinstance(context_value, Sequence):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid context bindings")
    context_info: list[tuple[str, str]] = []
    for value in context_value:
        item = _required_mapping(value, where="sampled context")
        label = _required_record_string(item, "label")
        program_id = _required_record_text(item, "program_id")
        if program_id not in programs:
            raise RuntimeError(
                f"MathMemory checkpoint line {line_number} references missing context"
            )
        context_info.append((label, program_id))
    sibling_value = event.get("sibling_ids", ())
    if isinstance(sibling_value, (str, bytes)) or not isinstance(sibling_value, Sequence):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid sibling bindings")
    sibling_ids = tuple(sibling_value)
    if any(not isinstance(item, str) or item not in programs for item in sibling_ids):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} references a missing sibling")
    paradigm = event.get("paradigm")
    if paradigm is not None and not isinstance(paradigm, Mapping):
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid paradigm")
    return _SampledContext(
        parent_id=parent_id,
        parent_label=_required_event_string(
            event,
            "parent_label",
            line_number=line_number,
        ),
        context_info=tuple(context_info),
        paradigm=None if paradigm is None else dict(paradigm),
        sibling_ids=sibling_ids,
        sampling_mode=_optional_record_text(event, "sampling_mode"),
    )


def _random_state_record(value: object) -> object:
    return _json_record(value, where="random state")


def _workflow_input_sha256(workflow_input: WorkflowInput) -> str:
    value = _json_record(workflow_input, where="WorkflowInput")
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _random_state_from_record(value: object, *, line_number: int) -> object:
    def tuples(item: object) -> object:
        if isinstance(item, list):
            return tuple(tuples(child) for child in item)
        return item

    state = tuples(value)
    try:
        probe = random.Random()
        probe.setstate(state)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"MathMemory checkpoint line {line_number} has invalid random state"
        ) from exc
    return state


def _json_record(value: object, *, where: str) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} contains a non-finite float")
        return value
    renderer = getattr(value, "to_dict", None)
    if callable(renderer):
        return _json_record(renderer(), where=where)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _json_record(
                getattr(value, item.name),
                where=f"{where}.{item.name}",
            )
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{where} mapping keys must be strings")
        return {key: _json_record(item, where=f"{where}.{key}") for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_json_record(item, where=where) for item in value]
    raise TypeError(f"{where} contains unsupported {type(value).__name__}")


def _required_mapping(value: object, *, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise TypeError(f"{where} must be a string-keyed mapping")
    return value


def _required_record_text(
    record: Mapping[str, object],
    name: str,
) -> str:
    value = record.get(name)
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string")
    return value


def _required_record_string(
    record: Mapping[str, object],
    name: str,
) -> str:
    value = record.get(name)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _optional_record_text(
    record: Mapping[str, object],
    name: str,
) -> str | None:
    value = record.get(name)
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{name} must be a string or null")
    return value


def _required_event_text(
    event: Mapping[str, object],
    name: str,
    *,
    line_number: int,
) -> str:
    try:
        return _required_record_text(event, name)
    except TypeError as exc:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid {name}") from exc


def _required_event_string(
    event: Mapping[str, object],
    name: str,
    *,
    line_number: int,
) -> str:
    try:
        return _required_record_string(event, name)
    except TypeError as exc:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid {name}") from exc


def _required_event_int(
    event: Mapping[str, object],
    name: str,
    *,
    line_number: int,
    minimum: int,
) -> int:
    value = event.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise RuntimeError(f"MathMemory checkpoint line {line_number} has invalid {name}")
    return value
