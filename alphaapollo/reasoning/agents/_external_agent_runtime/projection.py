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

"""Pure projection of external agent outcomes onto canonical AgentResult trajectories."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from alphacore.generation.base import (
    GenerationRequest,
    GenerationResponse,
    SamplingOptions,
)

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    FINAL_RESPONSE_MODES,
    POLICY_SOURCE_EXTERNAL_AGENT,
    ExternalRunOutcome,
    _validate_environment_mode,
)
from alphaapollo.reasoning.agents._external_agent_runtime.transitions import (
    _bind_environment_transitions,
    _environment_outcome,
    _is_submittable_eventless_generation,
    _mark_environment_transition,
    _split_turns,
    _transition,
    _TurnDraft,
)
from alphaapollo.reasoning.agents.agent_runtime import (
    AgentResult,
    AgentTask,
    AgentTurn,
)
from alphaapollo.reasoning.agents.environment_lifecycle import (
    EnvironmentInitialization,
)
from alphaapollo.tool_execution.environments.base import EnvironmentTransition


def _continuation_messages(draft: _TurnDraft) -> list[dict[str, Any]]:
    """Reconstruct the transcript this turn added, for the next turn's request."""

    messages: list[dict[str, Any]] = []
    text = "".join(draft.text_parts)
    if text or draft.tool_calls:
        assistant: dict[str, Any] = {"role": "assistant", "content": text}
        if draft.tool_calls:
            assistant["tool_calls"] = [
                {"id": call.id, "name": call.name, "arguments": call.arguments}
                for call in draft.tool_calls
            ]
        messages.append(assistant)
    for event in draft.observations:
        message: dict[str, Any] = {"role": "tool", "content": event.content}
        if event.call_id is not None:
            message["tool_call_id"] = event.call_id
        if event.tool_id is not None:
            message["name"] = event.tool_id
        messages.append(message)
    return messages


def _resolve_bound_transitions(
    drafts: list[_TurnDraft],
    outcome: ExternalRunOutcome,
    *,
    agent: str,
    environment_transitions: Sequence[EnvironmentTransition] | None,
    environment_mode: str,
    rejected_post_termination_calls: int,
) -> tuple[list[_TurnDraft], list[EnvironmentTransition] | None, int]:
    """Bind observed Environment transitions to turn drafts for the active mode."""

    if (
        environment_transitions is not None
        and not drafts
        and _is_submittable_eventless_generation(
            final_text=outcome.final_text,
            termination_reason=outcome.termination_reason,
        )
    ):
        drafts = [_TurnDraft(text_parts=[outcome.final_text])]

    if environment_mode in FINAL_RESPONSE_MODES:
        if environment_transitions is None or len(environment_transitions) != 1:
            raise ValueError("final_response requires exactly one Environment transition")
        final_transition = environment_transitions[0]
        if not isinstance(final_transition, EnvironmentTransition):
            raise TypeError("environment_transitions must contain EnvironmentTransition records")
        # Bind only the actual final answer to evaluation. Native tool activity
        # retains synthesized zero-reward transitions, even in a tool-ended stream.
        if not drafts or (
            drafts[-1].tool_calls
            or drafts[-1].observations
            or not drafts[-1].text_parts
            or "".join(drafts[-1].text_parts) != outcome.final_text
        ):
            drafts.append(_TurnDraft(text_parts=[outcome.final_text]))
        bound_transitions = [
            _transition(
                draft, terminal=False, termination_reason=outcome.termination_reason, agent=agent
            )
            for draft in drafts[:-1]
        ]
        bound_transitions.append(_mark_environment_transition(final_transition))
        return drafts, bound_transitions, 0

    if environment_transitions is not None:
        return _bind_environment_transitions(
            drafts,
            environment_transitions,
            rejected_post_termination_calls=rejected_post_termination_calls,
        )

    return drafts, None, 0


def _build_projected_turns(
    task: AgentTask,
    outcome: ExternalRunOutcome,
    drafts: Sequence[_TurnDraft],
    bound_transitions: Sequence[EnvironmentTransition] | None,
    *,
    agent: str,
    model: str,
    sampling: SamplingOptions,
    termination_reason: str,
) -> tuple[AgentTurn, ...]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": task.system},
        {"role": "user", "content": task.prompt},
    ]
    # The external agent owns its own context; this transcript is reconstructed
    # from the events we observed, which is why the request says so explicitly.
    provider_options = {
        "external_runtime": agent,
        "sampling_controlled_by": "external_agent",
        "messages_reconstructed": True,
        **outcome.provider_metadata,
    }
    turns: list[AgentTurn] = []
    for index, draft in enumerate(drafts):
        terminal = index == len(drafts) - 1
        request = GenerationRequest(
            request_id=f"{task.task_id}:{index}",
            model=model,
            messages=tuple(copy.deepcopy(message) for message in messages),
            sampling=sampling,
            group_id=task.task_id,
            sample_id=task.sample_id,
            provider_options=copy.deepcopy(provider_options),
            routing_key=task.routing_key,
        )
        response = GenerationResponse(
            request_id=request.request_id,
            content="".join(draft.text_parts),
            group_id=request.group_id,
            sample_id=request.sample_id,
            reasoning_content="".join(draft.reasoning_parts) or None,
            finish_reason=termination_reason if terminal else None,
            tool_calls=tuple(draft.tool_calls),
            # Usage is reported once per invocation, so attribute it to the turn
            # that carries the terminal transition instead of duplicating it.
            usage=copy.deepcopy(dict(outcome.usage)) if terminal else {},
            backend_metadata={"agent": agent, **copy.deepcopy(dict(outcome.provider_metadata))},
            prompt_token_ids=None,
            response_token_ids=None,
            response_logprobs=None,
            provenance=None,
        )
        turns.append(
            AgentTurn(
                index=index,
                generation_request=request,
                generation_response=response,
                environment_transition=(
                    bound_transitions[index]
                    if bound_transitions is not None
                    else _transition(
                        draft,
                        terminal=terminal,
                        termination_reason=outcome.termination_reason,
                        agent=agent,
                    )
                ),
            )
        )
        messages.extend(_continuation_messages(draft))
    return tuple(turns)


def _build_result_metadata(
    task: AgentTask,
    outcome: ExternalRunOutcome,
    *,
    agent: str,
    model: str,
    environment_transitions: Sequence[EnvironmentTransition] | None,
    bound_transitions: Sequence[EnvironmentTransition] | None,
    environment_init: EnvironmentInitialization | None,
    environment_mode: str,
    discarded_turns: int,
    rejected_post_termination_calls: int,
) -> dict[str, Any]:
    metadata = dict(task.metadata)
    metadata.update(
        policy_source=POLICY_SOURCE_EXTERNAL_AGENT,
        trainable=False,
        external={"agent": agent, "model": model, **copy.deepcopy(dict(outcome.provider_metadata))},
    )
    if environment_mode in FINAL_RESPONSE_MODES:
        metadata["external"].update(
            instruction_delivery="user_context",
            events=[asdict(event) for event in outcome.events],
        )
    if environment_init is not None and environment_init.metadata:
        metadata["environment_init"] = copy.deepcopy(dict(environment_init.metadata))
    if bound_transitions is not None:
        metadata["environment"] = {
            "stepped": True,
            "transitions": len(environment_transitions or ()),
            "discarded_post_termination_turns": discarded_turns,
            "rejected_post_termination_tool_calls": rejected_post_termination_calls,
            "bounded_after_termination": bool(discarded_turns or rejected_post_termination_calls),
        }
    if environment_mode in FINAL_RESPONSE_MODES:
        metadata["environment"]["mode"] = environment_mode
    return metadata


def project_outcome(
    task: AgentTask,
    outcome: ExternalRunOutcome,
    *,
    agent: str,
    model: str,
    sampling: SamplingOptions,
    environment_transitions: Sequence[EnvironmentTransition] | None = None,
    environment_init: EnvironmentInitialization | None = None,
    environment_mode: str = "tool_loop",
    rejected_post_termination_calls: int = 0,
) -> AgentResult:
    """Project one external outcome onto the canonical Runtime trajectory records.

    Pure and separately testable: no subprocess, filesystem, or session state.
    """

    if not isinstance(task, AgentTask):
        raise TypeError("task must be an AgentTask")
    if not isinstance(outcome, ExternalRunOutcome):
        raise TypeError("outcome must be an ExternalRunOutcome")
    if not isinstance(sampling, SamplingOptions):
        raise TypeError("sampling must be a SamplingOptions")
    if (
        isinstance(rejected_post_termination_calls, bool)
        or not isinstance(rejected_post_termination_calls, int)
        or rejected_post_termination_calls < 0
    ):
        raise ValueError("rejected_post_termination_calls must be a non-negative integer")

    if environment_transitions is not None and environment_mode == "tool_loop":
        outcome = _environment_outcome(outcome)
    _validate_environment_mode(environment_mode)
    drafts, bound_transitions, discarded_turns = _resolve_bound_transitions(
        _split_turns(outcome.events),
        outcome,
        agent=agent,
        environment_transitions=environment_transitions,
        environment_mode=environment_mode,
        rejected_post_termination_calls=rejected_post_termination_calls,
    )
    termination_reason = outcome.termination_reason
    if bound_transitions and bound_transitions[-1].done:
        if (
            outcome.termination_reason == "final"
            or (environment_mode == "tool_loop" and outcome.termination_reason == "cancelled")
            or discarded_turns
        ):
            termination_reason = bound_transitions[-1].termination_reason or termination_reason
    turns = _build_projected_turns(
        task,
        outcome,
        drafts,
        bound_transitions,
        agent=agent,
        model=model,
        sampling=sampling,
        termination_reason=termination_reason,
    )
    metadata = _build_result_metadata(
        task,
        outcome,
        agent=agent,
        model=model,
        environment_transitions=environment_transitions,
        bound_transitions=bound_transitions,
        environment_init=environment_init,
        environment_mode=environment_mode,
        discarded_turns=discarded_turns,
        rejected_post_termination_calls=rejected_post_termination_calls,
    )
    return AgentResult(
        task_id=task.task_id,
        final_text=outcome.final_text,
        turns=turns,
        termination_reason=termination_reason,
        metadata=metadata,
    )
