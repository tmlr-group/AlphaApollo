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

"""Turn splitting, synthesized observations, and Environment transition binding."""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from alphacore.generation.base import ToolCall

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    _GENERATION_KINDS,
    ExternalEvent,
    ExternalRunOutcome,
)
from alphaapollo.tool_execution.environments.base import (
    EnvironmentObservation,
    EnvironmentTransition,
)


@dataclass(slots=True)
class _TurnDraft:
    """The generation half of one turn plus the observations that closed it."""

    text_parts: list[str] = field(default_factory=list)
    reasoning_parts: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    observations: list[ExternalEvent] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not (self.text_parts or self.reasoning_parts or self.tool_calls or self.observations)


def _split_turns(events: Sequence[ExternalEvent]) -> list[_TurnDraft]:
    """Group a flat event stream into ``generation -> observation`` turns.

    A turn stays open while the agent is producing (text, reasoning, tool calls)
    and while consecutive results come back.  The first generation event after an
    observation starts the next turn, so parallel tool calls answered by several
    results collapse into one turn rather than inventing generations.
    """

    drafts: list[_TurnDraft] = []
    current = _TurnDraft()
    for event in events:
        if event.kind in _GENERATION_KINDS:
            if current.observations:
                drafts.append(current)
                current = _TurnDraft()
            if event.kind == "message":
                if event.content:
                    current.text_parts.append(event.content)
            elif event.kind == "reasoning":
                if event.content:
                    current.reasoning_parts.append(event.content)
            else:
                assert event.tool_call is not None  # guaranteed by ExternalEvent
                current.tool_calls.append(event.tool_call)
        else:
            current.observations.append(event)
    if not current.empty:
        drafts.append(current)
    return drafts


def _is_submittable_eventless_generation(*, final_text: str, termination_reason: str) -> bool:
    """Whether a text-only outcome is model output rather than process failure text."""

    return bool(final_text) and termination_reason in {"final", "truncated"}


def _has_unbound_generation(
    events: Sequence[ExternalEvent],
    *,
    final_text: str,
    termination_reason: str,
) -> bool:
    """Whether the stream ends with generation not closed by an observation."""

    drafts = _split_turns(events)
    if not drafts:
        # No recognised event at all. That is still unclosed generation when the
        # agent produced an answer in one breath, and the answer must be
        # submitted: dropping it makes projection synthesize a turn with no
        # transition to bind, which is then reported as unbridged tool activity
        # that never happened. Process failures may retain diagnostic text in
        # ``final_text``, but that text is not model output and must not step the
        # Environment.
        return _is_submittable_eventless_generation(
            final_text=final_text,
            termination_reason=termination_reason,
        )
    return not drafts[-1].observations


def _observation(draft: _TurnDraft) -> EnvironmentObservation:
    """Project the results that closed one turn onto the canonical observation."""

    results = draft.observations
    if not results:
        return EnvironmentObservation(kind="external_agent_turn", content="")
    failed = [event for event in results if event.failed]
    content = "\n".join(event.content for event in results if event.content)
    first = results[0]
    single = len(results) == 1
    return EnvironmentObservation(
        kind="external_tool_result",
        content=content,
        call_id=first.call_id if single else None,
        tool_id=first.tool_id if single else None,
        attempted=True,
        error_stage="external_tool" if failed else None,
        error_code="external_tool_error" if failed else None,
    )


def _transition(
    draft: _TurnDraft,
    *,
    terminal: bool,
    termination_reason: str,
    agent: str,
) -> EnvironmentTransition:
    raw_events = [event.raw for event in draft.observations if event.raw]
    metadata: dict[str, Any] = {
        "external": {
            "agent": agent,
            "synthesized": True,
            "tool_results": len(draft.observations),
        }
    }
    tool_result_events = [
        {
            "kind": event.kind,
            "content": event.content,
            "call_id": event.call_id,
            "tool_id": event.tool_id,
            "failed": event.failed,
        }
        for event in draft.observations
        if event.kind == "tool_result"
    ]
    if tool_result_events:
        metadata["external"]["tool_result_events"] = tool_result_events
    if raw_events:
        metadata["external"]["raw"] = raw_events
    return EnvironmentTransition(
        observation=_observation(draft),
        reward=0.0,
        done=terminal,
        success=None,
        termination_reason=termination_reason if terminal else None,
        metadata=metadata,
    )


def _mark_environment_transition(transition: EnvironmentTransition) -> EnvironmentTransition:
    """Make a Runtime-observed step distinguishable without relying on absence."""

    metadata = copy.deepcopy(transition.metadata)
    marker = metadata.get("external_environment")
    marker = dict(marker) if isinstance(marker, Mapping) else {}
    marker.update(environment_stepped=True, synthesized=False)
    metadata["external_environment"] = marker
    return replace(transition, metadata=metadata)


def _json_observation(observation: Any) -> Any:
    renderer = getattr(observation, "to_dict", None)
    return copy.deepcopy(renderer() if callable(renderer) else observation)


def _aggregate_environment_transitions(
    transitions: Sequence[EnvironmentTransition],
) -> EnvironmentTransition:
    """Represent parallel calls from one generation without losing any step."""

    marked = tuple(_mark_environment_transition(transition) for transition in transitions)
    if len(transitions) == 1:
        return marked[0]
    if not transitions:
        raise ValueError("at least one Environment transition is required")
    if any(transition.done for transition in marked[:-1]):
        raise RuntimeError("Environment stepped again after a terminal transition")
    last = marked[-1]
    metadata = copy.deepcopy(last.metadata)
    metadata["external_environment"] = {
        "environment_stepped": True,
        "synthesized": True,
        "aggregated_parallel_steps": len(marked),
        "transitions": [
            {
                "observation": _json_observation(transition.observation),
                "reward": transition.reward,
                "done": transition.done,
                "success": transition.success,
                "response_format_valid": transition.response_format_valid,
                "env_action_valid": transition.env_action_valid,
                "termination_reason": transition.termination_reason,
                "metadata": copy.deepcopy(original.metadata),
            }
            for transition, original in zip(marked, transitions, strict=True)
        ],
    }
    return EnvironmentTransition(
        observation=last.observation,
        reward=sum(transition.reward for transition in transitions),
        done=last.done,
        success=last.success,
        response_format_valid=all(transition.response_format_valid for transition in transitions),
        env_action_valid=all(transition.env_action_valid for transition in transitions),
        termination_reason=last.termination_reason,
        metadata=metadata,
    )


def _environment_tool_id(transition: EnvironmentTransition) -> str | None:
    request = transition.metadata.get("tool_request")
    if not isinstance(request, Mapping):
        return None
    tool_id = request.get("tool_id")
    return tool_id if isinstance(tool_id, str) else None


def _unprefix_tool_id(tool_id: str) -> str:
    """Remove the vendor-specific MCP server prefix from a canonical tool id."""

    return tool_id.rsplit("__", 1)[-1].rsplit(".", 1)[-1]


def _bind_environment_transitions(
    drafts: Sequence[_TurnDraft],
    transitions: Sequence[EnvironmentTransition],
    *,
    rejected_post_termination_calls: int,
) -> tuple[list[_TurnDraft], list[EnvironmentTransition], int]:
    """Match real Environment steps to generations and reject unbridged tools."""

    remaining = tuple(transitions)
    if any(not isinstance(item, EnvironmentTransition) for item in remaining):
        raise TypeError("environment_transitions must contain EnvironmentTransition records")
    bound_drafts: list[_TurnDraft] = []
    bound_transitions: list[EnvironmentTransition] = []
    cursor = 0
    for index, draft in enumerate(drafts):
        step_count = max(1, len(draft.tool_calls))
        end = cursor + step_count
        if end > len(remaining):
            missing = end - len(remaining)
            terminal_prefix = bool(remaining[cursor:] and remaining[-1].done)
            if not terminal_prefix or missing > rejected_post_termination_calls:
                raise RuntimeError(
                    "external agent reported tool activity that did not step the "
                    "Runtime-owned Environment"
                )
            end = len(remaining)
        step_transitions = remaining[cursor:end]
        environment_tool_ids = [_environment_tool_id(item) for item in step_transitions]
        if draft.tool_calls:
            reported_tool_ids = [_unprefix_tool_id(call.name) for call in draft.tool_calls]
            stepped = Counter(tool_id or "" for tool_id in environment_tool_ids)
            reported = Counter(reported_tool_ids)
            complete_generation = len(step_transitions) == len(draft.tool_calls)
            if (complete_generation and stepped != reported) or (stepped - reported):
                raise RuntimeError(
                    "external agent reported tool activity that did not match the "
                    "Runtime-owned Environment steps"
                )
        elif any(tool_id is not None for tool_id in environment_tool_ids):
            raise RuntimeError(
                "Runtime-owned Environment tool step has no matching external tool call"
            )
        transition = _aggregate_environment_transitions(step_transitions)
        bound_drafts.append(draft)
        bound_transitions.append(transition)
        cursor = end
        if transition.done:
            if cursor != len(remaining):
                raise RuntimeError("Environment produced transitions after termination")
            return bound_drafts, bound_transitions, len(drafts) - index - 1
    if cursor != len(remaining):
        raise RuntimeError(
            "Runtime-owned Environment stepped without a matching external agent turn"
        )
    return bound_drafts, bound_transitions, 0


def _environment_outcome(outcome: ExternalRunOutcome) -> ExternalRunOutcome:
    """Keep Codex-owned tools in metadata, outside the Environment step sequence."""

    native = tuple(
        event
        for event in outcome.events
        if event.raw.get("type") in {"command_execution", "file_change", "web_search"}
        or (event.raw.get("type") == "mcp_tool_call" and event.raw.get("server") != "alphaapollo")
    )
    if not native:
        return outcome
    native_ids = {id(event) for event in native}
    return replace(
        outcome,
        events=tuple(event for event in outcome.events if id(event) not in native_ids),
        provider_metadata={
            **outcome.provider_metadata,
            "external_tool_events": [
                dict(event.raw) for event in native if event.kind == "tool_call"
            ],
        },
    )
