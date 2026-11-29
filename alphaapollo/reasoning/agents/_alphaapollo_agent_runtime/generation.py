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

"""Generation request/response validation, group hashing, and termination helpers."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphacore.generation.base import GenerationRequest, SamplingOptions

from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.contracts import _EnvironmentBatch
from alphaapollo.reasoning.agents._alphaapollo_agent_runtime.observations import (
    _episode_schemas,
    _uses_episode_schemas,
    _window_image_history,
)
from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.environment_lifecycle import effective_task_seed
from alphaapollo.reasoning.agents.trajectory_slot import _TrajectorySlot


def _terminate_slots_once(
    environment_batch: _EnvironmentBatch,
    slots: Sequence[_TrajectorySlot],
    candidate_mask: Sequence[bool],
    reason: str,
) -> None:
    """Invoke Runtime-driven termination at most once for every trajectory slot."""

    if len(candidate_mask) != len(slots):
        raise RuntimeError("Runtime termination mask cardinality mismatch")
    termination_mask = [
        bool(candidate) and slot.claim_termination()
        for slot, candidate in zip(slots, candidate_mask, strict=True)
    ]
    if any(termination_mask):
        environment_batch.terminate(termination_mask, reason)


def _generation_group_id(
    *,
    task: AgentTask,
    turn_index: int,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
) -> str:
    """Identify one prompt group independently of batch position and branch id."""

    payload = json.dumps(
        _identity_json_value(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
            }
        ),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    owner = task.routing_key or task.task_id
    return f"{owner}:{turn_index}:{digest}"


def _identity_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("generation identity cannot contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("generation identity mappings require string keys")
        return {key: _identity_json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_identity_json_value(item) for item in value]
    raise TypeError(f"generation identity cannot encode a value of type {type(value).__name__}")


def _align_transitions(
    transitions: list[Any | None], active_mask: Sequence[bool]
) -> list[Any | None]:
    if len(transitions) == len(active_mask):
        return transitions
    active_count = sum(active_mask)
    if len(transitions) != active_count:
        raise RuntimeError(
            f"Environment batch returned {len(transitions)} transitions for "
            f"{active_count} active slots"
        )
    iterator = iter(transitions)
    return [next(iterator) if active else None for active in active_mask]


def _generation_identity(record: Any, *, label: str) -> tuple[str, str, int]:
    missing = [
        name for name in ("request_id", "group_id", "sample_id") if not hasattr(record, name)
    ]
    if missing:
        raise RuntimeError(f"{label} is missing Generation identity field(s): {', '.join(missing)}")
    request_id = record.request_id
    group_id = record.group_id
    sample_id = record.sample_id
    if not isinstance(request_id, str) or not request_id.strip():
        raise RuntimeError(f"{label} request_id must be a non-empty string")
    if not isinstance(group_id, str):
        raise RuntimeError(f"{label} group_id must be a string")
    if isinstance(sample_id, bool) or not isinstance(sample_id, int) or sample_id < 0:
        raise RuntimeError(f"{label} sample_id must be a non-negative integer")
    return request_id, group_id, sample_id


def _validate_generation_requests(requests: Sequence[Any]) -> None:
    """Reject colliding request/sample identities before provider work starts."""

    seen_request_ids: set[str] = set()
    seen_samples: set[tuple[str, int]] = set()
    for index, request in enumerate(requests):
        request_id, group_id, sample_id = _generation_identity(
            request, label=f"Generation request {index}"
        )
        if request_id in seen_request_ids:
            raise RuntimeError(f"duplicate Generation request_id {request_id!r} in batch")
        seen_request_ids.add(request_id)
        if group_id:
            sample_key = (group_id, sample_id)
            if sample_key in seen_samples:
                raise RuntimeError(
                    f"duplicate Generation (group_id, sample_id) {sample_key!r} in batch"
                )
            seen_samples.add(sample_key)


def _validate_generation_responses(requests: Sequence[Any], responses: Sequence[Any]) -> None:
    if len(responses) != len(requests):
        raise RuntimeError(
            f"generate_batch returned {len(responses)} responses for {len(requests)} requests"
        )
    request_identities = [
        _generation_identity(request, label=f"Generation request {index}")
        for index, request in enumerate(requests)
    ]
    response_identities = [
        _generation_identity(response, label=f"Generation response {index}")
        for index, response in enumerate(responses)
    ]
    response_request_ids = [identity[0] for identity in response_identities]
    if len(set(response_request_ids)) != len(response_request_ids):
        raise RuntimeError("generate_batch returned duplicate response request_id values")
    if len(set(response_identities)) != len(response_identities):
        raise RuntimeError("generate_batch returned duplicate response identities")
    for index, (expected, actual) in enumerate(
        zip(request_identities, response_identities, strict=True)
    ):
        if actual != expected:
            raise RuntimeError(
                f"Generation response {index} identity {actual!r} does not echo "
                f"request identity {expected!r} in order"
            )
        _content_of(responses[index])


def _content_of(response: Any) -> str:
    if not hasattr(response, "content"):
        raise TypeError("Generation response must expose content directly (no candidates)")
    content = response.content
    if not isinstance(content, str):
        raise TypeError("Generation response content must be a string")
    return content


def _termination_reason(transition: Any) -> str:
    reason = transition.termination_reason
    if reason in (None, "", "completed", "model_output"):
        return "final"
    return str(reason)


def _is_cancellation(exc: BaseException) -> bool:
    from alphaapollo.tool_execution.control import StopRequested

    return isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError, StopRequested))


def build_slot_request(
    slot: _TrajectorySlot,
    *,
    default_model: str,
    sampling: SamplingOptions,
    tool_schemas_by_name: Mapping[str, Mapping[str, Any]],
    tool_choice: str | None,
    provider_options_template: Mapping[str, Any],
    seed: int | None,
    image_history_messages: int | None,
    execution_control: Any,
    projector_for: Callable[[Any, int], Any],
    answer_only: bool = False,
    environment_batch: Any = None,
    episode_schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> GenerationRequest:
    task_model = slot.task.model or default_model
    turn_index = slot.next_turn_index
    schemas_by_name = tool_schemas_by_name
    # An opt-in caller can bind public parameter values after episode init.
    # Task tool names still come from the prevalidated Runtime role grants.
    if not answer_only and _uses_episode_schemas(slot.task):
        if episode_schemas is None:
            if environment_batch is None:
                raise ValueError("episode tool schemas require an initialized Environment")
            episode_schemas = _episode_schemas(projector_for(environment_batch, slot.position))
        schemas_by_name = episode_schemas
        missing = set(slot.task.tools) - schemas_by_name.keys()
        if missing:
            raise ValueError(f"Environment is missing granted tool schemas: {sorted(missing)}")
    granted_schemas = tuple(
        copy.deepcopy(schemas_by_name[name]) for name in (() if answer_only else slot.task.tools)
    )
    provider_options = copy.deepcopy(dict(provider_options_template))
    effective_seed = effective_task_seed(slot.task, seed)
    if effective_seed is not None:
        provider_options["seed"] = effective_seed
    messages = _window_image_history(slot.message_snapshot(), image_history_messages)
    if execution_control is not None:
        prepared = execution_control.prepare_messages(
            messages,
            granted_schemas,
            sampling,
            model=task_model,
            tool_choice=tool_choice if granted_schemas else None,
            provider_options=provider_options,
        )
        if prepared is not messages:
            messages = prepared
            slot.messages = [dict(message) for message in messages]
    return GenerationRequest(
        request_id=f"{slot.task.task_id}:{turn_index}",
        model=task_model,
        messages=messages,
        sampling=sampling,
        group_id=_generation_group_id(
            task=slot.task,
            turn_index=turn_index,
            model=task_model,
            messages=messages,
            tools=granted_schemas,
        ),
        sample_id=slot.task.sample_id,
        tools=granted_schemas,
        tool_choice=tool_choice if granted_schemas else None,
        provider_options=provider_options,
        routing_key=slot.task.routing_key,
    )


def build_auxiliary_request(
    *,
    request_id: str,
    system: str,
    prompt: str,
    model: str,
    sampling: SamplingOptions,
    provider_options_template: Mapping[str, Any],
    seed: int | None,
    response_format: Mapping[str, Any] | None = None,
) -> GenerationRequest:
    for name, value in (("request_id", request_id), ("system", system), ("prompt", prompt)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if response_format is not None and not isinstance(response_format, Mapping):
        raise TypeError("response_format must be a mapping when provided")

    task = AgentTask(
        task_id=request_id,
        system=system,
        prompt=prompt,
        routing_key=f"auxiliary:{request_id}",
    )
    messages = tuple(
        message
        for message in (
            {"role": "system", "content": system} if system else None,
            {"role": "user", "content": prompt},
        )
        if message is not None
    )
    provider_options = copy.deepcopy(dict(provider_options_template))
    if response_format is not None:
        if "response_format" in provider_options:
            raise ValueError(
                "configured provider_options already define response_format for an "
                "AdaEvolve auxiliary generation"
            )
        provider_options["response_format"] = copy.deepcopy(dict(response_format))
    effective_seed = effective_task_seed(task, seed)
    if effective_seed is not None:
        provider_options["seed"] = effective_seed
    return GenerationRequest(
        request_id=request_id,
        model=model,
        messages=messages,
        sampling=sampling,
        group_id=_generation_group_id(
            task=task,
            turn_index=0,
            model=model,
            messages=messages,
            tools=(),
        ),
        provider_options=provider_options,
        routing_key=task.routing_key,
    )
