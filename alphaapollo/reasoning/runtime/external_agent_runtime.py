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

"""Run a third-party coding agent behind the shared :class:`AgentRuntime` contract.

An external agent owns its model loop.  It may either own its tools too, in
which case transitions are explicitly synthesized, or call AlphaApollo's tools
through a Runtime-owned Environment and retain those real transitions.

Two properties are deliberate:

* ``AgentTurn.environment_transition`` stays mandatory.  A run without an
  Environment carries a synthesized transition whose metadata says so; an
  Environment-backed run never silently falls back to synthesis.
* The generation records are honest.  An external agent returns text, not a
  trainable token span, so ``provenance`` and every token/logprob field stay
  ``None`` and ``AgentResult.metadata`` is labelled ``policy_source=external_agent``
  with ``trainable=False``.  ``GenerationResponse.is_trainable`` is therefore
  ``False`` by construction rather than by convention.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import itertools
import json
import logging
import math
import queue
import shutil
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.environment.base import EnvironmentObservation, EnvironmentTransition
from alphaapollo.common.generation.base import (
    GenerationRequest,
    GenerationResponse,
    SamplingOptions,
    ToolCall,
)
from alphaapollo.common.trajectory.recorder import ensure_safe_environment_input
from alphaapollo.reasoning.runtime.agent_runtime import (
    AgentResult,
    AgentRuntime,
    AgentTask,
    AgentTurn,
)
from alphaapollo.reasoning.runtime.environment_lifecycle import (
    EnvironmentInitialization,
    initialize_environment,
)

__all__ = [
    "EVENT_KINDS",
    "ENVIRONMENT_CAPABILITY_TRANSPORTS",
    "POLICY_SOURCE_EXTERNAL_AGENT",
    "TERMINATION_REASONS",
    "EnvironmentCapabilityBinder",
    "ExternalAgentRuntime",
    "ExternalAgentSession",
    "ExternalEvent",
    "ExternalRunOutcome",
    "encode_arguments",
    "flatten_content_blocks",
    "project_outcome",
    "workflow_workspace_path",
]


def _add_exception_note(error: BaseException, note: str) -> None:
    """Annotate cleanup context when the running Python supports PEP 678."""

    add_note = getattr(error, "add_note", None)
    if callable(add_note):
        add_note(note)


#: Marks a trajectory whose text was produced by an agent we do not control.
POLICY_SOURCE_EXTERNAL_AGENT = "external_agent"

#: ``message``/``reasoning``/``tool_call`` describe what the agent produced;
#: ``tool_result``/``error`` describe what came back to it.
EVENT_KINDS = frozenset({"message", "reasoning", "tool_call", "tool_result", "error"})

TERMINATION_REASONS = frozenset({"final", "truncated", "external_error", "cancelled", "timeout"})

#: The compatibility bridge remains the default. ``mcp_task_socket`` is an
#: explicit capability because a session must bind its descriptor into the
#: agent sandbox before the first model turn.
ENVIRONMENT_CAPABILITY_TRANSPORTS = frozenset({"legacy", "mcp_task_socket"})

_GENERATION_KINDS = frozenset({"message", "reasoning", "tool_call"})

logger = logging.getLogger(__name__)


def _report_deferred_environment_close(outcome: Future[Any]) -> None:
    """Make a late cleanup failure visible after the caller has already left."""

    try:
        outcome.result()
    except BaseException:  # noqa: BLE001 - report cleanup even after a primary failure
        logger.exception("deferred Environment cleanup failed after bridge close timeout")


def _plain_json_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return copy.deepcopy(dict(value))


@dataclass(frozen=True, slots=True)
class ExternalEvent:
    """One normalized event an external agent already emitted.

    ``raw`` keeps the provider record verbatim so a projection bug never destroys
    the only copy of what actually happened.
    """

    kind: str
    content: str = ""
    tool_call: ToolCall | None = None
    call_id: str | None = None
    tool_id: str | None = None
    failed: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in EVENT_KINDS:
            raise ValueError(f"kind must be one of {sorted(EVENT_KINDS)}, got {self.kind!r}")
        if not isinstance(self.content, str):
            raise TypeError("content must be a string")
        if self.kind == "tool_call":
            if not isinstance(self.tool_call, ToolCall):
                raise TypeError("tool_call events require a ToolCall record")
        elif self.tool_call is not None:
            raise ValueError("tool_call is only valid on a tool_call event")
        for name in ("call_id", "tool_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string when provided")
        if not isinstance(self.failed, bool):
            raise TypeError("failed must be a bool")
        object.__setattr__(self, "raw", _plain_json_mapping(self.raw, name="raw"))


@dataclass(frozen=True, slots=True)
class ExternalRunOutcome:
    """Everything one external agent invocation is known to have produced."""

    final_text: str
    events: tuple[ExternalEvent, ...] = ()
    termination_reason: str = "final"
    usage: Mapping[str, Any] = field(default_factory=dict)
    provider_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.final_text, str):
            raise TypeError("final_text must be a string")
        events = tuple(self.events)
        if any(not isinstance(event, ExternalEvent) for event in events):
            raise TypeError("events must contain ExternalEvent records")
        if self.termination_reason not in TERMINATION_REASONS:
            raise ValueError(
                f"termination_reason must be one of {sorted(TERMINATION_REASONS)}, "
                f"got {self.termination_reason!r}"
            )
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "usage", _plain_json_mapping(self.usage, name="usage"))
        object.__setattr__(
            self,
            "provider_metadata",
            _plain_json_mapping(self.provider_metadata, name="provider_metadata"),
        )


@runtime_checkable
class ExternalAgentSession(Protocol):
    """One external agent invocation channel, owned by :class:`ExternalAgentRuntime`."""

    def run(self, task: AgentTask, *, workspace: Path) -> ExternalRunOutcome: ...

    def close(self) -> None: ...


@runtime_checkable
class EnvironmentCapabilityBinder(Protocol):
    """Optional session seam for a Runtime-owned MCP task capability.

    Host paths identify the descriptor and socket inode the launcher must make
    available. ``public_socket_path`` is the absolute path advertised to the
    launched process. No bearer token crosses this API; the mode-0600
    descriptor remains the only credential source.
    """

    def bind_environment_capability(
        self,
        *,
        descriptor_path: Path,
        socket_path: Path,
        public_socket_path: Path,
        episode_id: str,
        schema_sha256: str,
        tools: Sequence[Mapping[str, Any]],
    ) -> None: ...


def _validate_environment_tool_ids(value: object) -> tuple[str, ...]:
    """Freeze one explicit task-socket catalog without silently normalizing it."""

    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("environment_tool_ids must be a sequence of tool ids")
    tool_ids = tuple(value)
    for tool_id in tool_ids:
        if not isinstance(tool_id, str) or not tool_id.strip():
            raise ValueError("environment_tool_ids must contain non-empty strings")
    if len(set(tool_ids)) != len(tool_ids):
        raise ValueError("environment_tool_ids must not contain duplicates")
    return tool_ids


def _new_environment_episode_id(task_id: str) -> str:
    """Return a fresh, bounded capability identity for one Runtime execution."""

    readable = _safe_path_component(task_id, limit=48) or "episode"
    return f"{readable}-{uuid.uuid4().hex}"


def _bind_environment_capability(
    session: ExternalAgentSession,
    *,
    descriptor_path: Path,
    socket_path: Path,
    public_socket_path: Path,
    episode_id: str,
    schema_sha256: str,
    tools: Sequence[Mapping[str, Any]],
) -> None:
    """Bind a Runtime-created task capability before a session may run.

    The session owns only launcher-specific projection (for example, mounting
    the host socket at ``public_socket_path``). The Runtime retains descriptor,
    transport, Environment, transition, and cleanup ownership.
    """

    if not isinstance(session, EnvironmentCapabilityBinder):
        raise TypeError(
            "mcp_task_socket transport requires the external session to expose "
            "bind_environment_capability()"
        )
    session.bind_environment_capability(
        descriptor_path=descriptor_path,
        socket_path=socket_path,
        public_socket_path=public_socket_path,
        episode_id=episode_id,
        schema_sha256=schema_sha256,
        tools=tuple(dict(tool) for tool in tools),
    )


class _PostTerminationStop:
    """Arm one per-run cancellation Event after a bounded grace period."""

    def __init__(self, grace_s: float, *, event: threading.Event | None = None) -> None:
        self.event = event if event is not None else threading.Event()
        self._grace_s = grace_s
        self._lock = threading.Lock()
        self._armed = False
        self._closed = False
        self._timer: threading.Timer | None = None

    def arm(self, reason: str) -> None:
        """Schedule cancellation once; the Environment reason stays elsewhere."""

        del reason
        with self._lock:
            if self._armed or self._closed:
                return
            self._armed = True
            if self._grace_s == 0:
                self.event.set()
                return
            timer = threading.Timer(self._grace_s, self.event.set)
            timer.daemon = True
            self._timer = timer
            try:
                timer.start()
            except BaseException:
                # A failed Timer must not silently remove the only bound on a
                # billable external process. Stop immediately and surface the
                # callback failure through RuntimeEnvironmentSocket.errors.
                self._timer = None
                self.event.set()
                raise

    def close(self) -> None:
        """Prevent a late socket callback or timer from outliving the run."""

        with self._lock:
            self._closed = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()
            timer.join()


def _run_external_session(
    session: ExternalAgentSession,
    task: AgentTask,
    *,
    workspace: Path,
    cancel: threading.Event | None,
) -> ExternalRunOutcome:
    """Pass per-run cancellation only to sessions that declare the capability."""

    run = session.run
    if cancel is None or not _accepts_cancel(run):
        return run(task, workspace=workspace)
    return run(task, workspace=workspace, cancel=cancel)


def _accepts_cancel(run: Callable[..., ExternalRunOutcome]) -> bool:
    """Whether a session's ``run`` accepts ``cancel`` or arbitrary keywords."""

    try:
        parameters = inspect.signature(run).parameters
    except (TypeError, ValueError):
        return False
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return True
    cancel = parameters.get("cancel")
    return cancel is not None and cancel.kind is not inspect.Parameter.POSITIONAL_ONLY


def _external_initial_prompt(
    session: ExternalAgentSession,
    observation: Any,
    *,
    prompt: str,
    workspace: Path,
) -> str:
    """Project one Environment-owned initial observation for an external CLI.

    Text remains the universal session contract. A session that can carry richer
    model content may expose ``prepare_initial_observation``; it owns the
    transport-specific attachment mechanism and returns the text submitted to
    its CLI. Unsupported rich content fails before the external process starts
    instead of silently dropping images.
    """

    # Match the Environment contract: this value has already been selected as
    # model input, so ordinary free-form phrases inside it are not structural
    # evidence of evaluator-only data.  Wrapping it also keeps this second gate
    # aligned with DefaultEnvironment and RobotEnvironment.
    ensure_safe_environment_input({"model_input": {"role": "environment", "content": observation}})
    if isinstance(observation, str):
        return observation
    prepare = getattr(session, "prepare_initial_observation", None)
    if not callable(prepare):
        raise TypeError(
            f"{type(session).__name__} does not support a non-text Environment initial observation"
        )
    prepared = prepare(observation, prompt=prompt, workspace=workspace)
    if not isinstance(prepared, str):
        raise TypeError("prepare_initial_observation must return a string prompt")
    return prepared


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


def _mark_environment_transition(transition: EnvironmentTransition) -> EnvironmentTransition:
    """Make a Runtime-observed step distinguishable without relying on absence."""

    metadata = copy.deepcopy(transition.metadata)
    marker = metadata.get("external_environment")
    marker = dict(marker) if isinstance(marker, Mapping) else {}
    marker.update(environment_stepped=True, synthesized=False)
    metadata["external_environment"] = marker
    return EnvironmentTransition(
        observation=transition.observation,
        reward=transition.reward,
        done=transition.done,
        success=transition.success,
        response_format_valid=transition.response_format_valid,
        env_action_valid=transition.env_action_valid,
        termination_reason=transition.termination_reason,
        metadata=metadata,
    )


def _json_observation(observation: Any) -> Any:
    renderer = getattr(observation, "to_dict", None)
    return copy.deepcopy(renderer() if callable(renderer) else observation)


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


def _environment_tool_id(transition: EnvironmentTransition) -> str | None:
    request = transition.metadata.get("tool_request")
    if not isinstance(request, Mapping):
        return None
    tool_id = request.get("tool_id")
    return tool_id if isinstance(tool_id, str) else None


def _unprefix_tool_id(tool_id: str) -> str:
    """Remove the vendor-specific MCP server prefix from a canonical tool id."""

    return tool_id.rsplit("__", 1)[-1].rsplit(".", 1)[-1]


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


def project_outcome(
    task: AgentTask,
    outcome: ExternalRunOutcome,
    *,
    agent: str,
    model: str,
    sampling: SamplingOptions,
    environment_transitions: Sequence[EnvironmentTransition] | None = None,
    environment_init: EnvironmentInitialization | None = None,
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

    drafts = _split_turns(outcome.events)
    if (
        environment_transitions is not None
        and not drafts
        and _is_submittable_eventless_generation(
            final_text=outcome.final_text,
            termination_reason=outcome.termination_reason,
        )
    ):
        drafts = [_TurnDraft(text_parts=[outcome.final_text])]
    bound_transitions: list[EnvironmentTransition] | None = None
    discarded_turns = 0
    if environment_transitions is not None:
        drafts, bound_transitions, discarded_turns = _bind_environment_transitions(
            drafts,
            environment_transitions,
            rejected_post_termination_calls=rejected_post_termination_calls,
        )
    termination_reason = outcome.termination_reason
    final_text = outcome.final_text
    if bound_transitions and bound_transitions[-1].done:
        if outcome.termination_reason in {"final", "cancelled"} or discarded_turns:
            termination_reason = bound_transitions[-1].termination_reason or termination_reason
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

    metadata = dict(task.metadata)
    metadata.update(
        policy_source=POLICY_SOURCE_EXTERNAL_AGENT,
        trainable=False,
        external={"agent": agent, "model": model, **copy.deepcopy(dict(outcome.provider_metadata))},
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
    return AgentResult(
        task_id=task.task_id,
        final_text=final_text,
        turns=tuple(turns),
        termination_reason=termination_reason,
        metadata=metadata,
    )


def _safe_directory_name(task_id: str, index: int) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in task_id)
    return f"{index:04d}-{cleaned[:80] or 'task'}"


#: How long to wait for the Environment thread to retire after close.
_ENVIRONMENT_THREAD_JOIN_S = 30.0
#: Numbers the Environment threads so a stack dump can tell them apart. The
#: fault this confinement fixes was invisible for as long as it was because
#: nothing in the record named which thread had touched which Environment; a
#: batch of shared names would leave the next one just as hard to read.
_ENVIRONMENT_THREAD_SEQUENCE = itertools.count()

#: How often a caller waiting on the Environment thread re-checks that it is
#: still there. A caller must never outlive the thread it is waiting on.
_ENVIRONMENT_LIVENESS_POLL_S = 0.05


class _ConfinedEnvironment:
    """Run every Environment call on the one thread that created it.

    A simulator Environment is not thread-safe. MuJoCo binds its OpenGL context
    to the thread that created it, and stepping the same model from two threads
    is undefined. The external-agent path has two threads by construction: the
    Runtime creates and finally closes the Environment on the executing thread,
    while every bridged tool call is served on the socket's own thread.

    Left alone, that combination does not raise. It renders. The frames it
    returns are garbage -- in a measured LIBERO run, 97% of stored camera
    frames were noise, and only the reset frames, taken before the socket
    thread existed, were correct. Nothing in the run record showed it, so the
    planner and the policy were scored on images they could not have used.

    This proxy removes the second thread rather than trying to make the
    Environment tolerate it: the factory runs here, so the context is created
    on the owning thread, and every later call is handed back to that same
    thread. Callers keep using the Environment exactly as before.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._requests: queue.Queue[Any] = queue.Queue()
        self._started = threading.Event()
        self._start_error: BaseException | None = None
        self._environment: Any = None
        self._factory = factory
        self._retiring = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._close_started = False
        self._close_done = threading.Event()
        self._thread = threading.Thread(
            target=self._own,
            name=f"alphaapollo-environment-{next(_ENVIRONMENT_THREAD_SEQUENCE)}",
            daemon=True,
        )
        self._thread.start()
        self._started.wait()
        if self._start_error is not None:
            raise self._start_error

    def _own(self) -> None:
        try:
            self._environment = self._factory()
        except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
            self._start_error = exc
            return
        finally:
            self._started.set()
        while True:
            request = self._requests.get()
            if request is None:
                self._retiring.set()
                return
            call, box, done = request
            try:
                box["result"] = call(self._environment)
            except BaseException as exc:  # noqa: BLE001 - re-raised on the calling thread
                box["error"] = exc
            finally:
                done.set()

    @property
    def raw(self) -> Any:
        """The owned Environment, for identity checks only -- never to call."""

        return self._environment

    def initialize(
        self,
        task: AgentTask,
        *,
        seed: int | None,
    ) -> EnvironmentInitialization:
        """Initialize the raw Environment on the thread that owns it.

        The shared initializer inspects ``Environment.init`` to preserve the
        legacy ``init(system, prompt)`` contract. It must therefore inspect the
        raw bound method, not this proxy's generic forwarding callable.
        """

        return self.submit(lambda environment: initialize_environment(environment, task, seed=seed))

    def submit(self, call: Callable[[Any], Any]) -> Any:
        """Run ``call`` against the Environment on its owning thread."""

        # A call already running on the owning thread holds it. Queueing from
        # there would wait for a worker that cannot come back round to serve
        # the request, so re-entrant calls run inline -- they are already
        # confined, which is the only property this proxy has to preserve.
        if threading.current_thread() is self._thread:
            return call(self._environment)
        box: dict[str, Any] = {}
        done = threading.Event()
        # Admission and retirement share one lock. A request is therefore
        # either queued before the sentinel or refused; it cannot slip behind
        # the sentinel after a separate liveness check.
        with self._lifecycle_lock:
            if self._retiring.is_set() or not self._thread.is_alive():
                raise RuntimeError("the Environment thread is no longer running")
            self._requests.put((call, box, done))
        # Waiting without a liveness check is waiting forever: a request queued
        # behind the retirement sentinel is never served, and the caller has no
        # other signal that its result is not coming.
        while not done.wait(_ENVIRONMENT_LIVENESS_POLL_S):
            if not self._thread.is_alive() and not done.is_set():
                raise RuntimeError("the Environment thread retired before serving the call")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def shutdown(self) -> None:
        """Stop the owning thread once the Environment itself is closed."""

        with self._lifecycle_lock:
            if not self._retiring.is_set():
                self._retiring.set()
                if self._thread.is_alive():
                    self._requests.put(None)
        # A thread cannot join itself; shutdown() reached from a call running on
        # the owning thread only has to post the sentinel.
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=_ENVIRONMENT_THREAD_JOIN_S)

    def close(self) -> None:
        """Close the raw Environment and retire its owning thread."""

        def close_owned(environment: Any) -> None:
            close = getattr(environment, "close", None)
            if callable(close):
                close()

        with self._close_lock:
            owns_close = not self._close_started
            self._close_started = True
        if not owns_close:
            # A raw close may itself reach back through the proxy. It is already
            # on the owner thread and must not wait for the outer close that it
            # is currently serving. Other callers wait for cleanup to finish.
            if threading.current_thread() is not self._thread:
                self._close_done.wait()
            return
        try:
            self.submit(close_owned)
        finally:
            try:
                self.shutdown()
            finally:
                self._close_done.set()

    def __getattr__(self, name: str) -> Any:
        # Only reached for names this proxy does not define itself. Private
        # names are refused so a lookup during __init__, before the queue and
        # thread exist, raises AttributeError instead of recursing forever.
        if name.startswith("_"):
            raise AttributeError(name)
        attribute = self.submit(lambda environment: getattr(environment, name))
        if not callable(attribute):
            return attribute

        def _call(*args: Any, **kwargs: Any) -> Any:
            return self.submit(lambda environment: getattr(environment, name)(*args, **kwargs))

        return _call


def workflow_workspace_path(
    root: Path | str,
    *,
    workflow_name: str,
    input_id: str,
    branch_index: int,
) -> Path:
    """Return the stable isolated workspace for one Workflow input branch."""

    for name, value in (("workflow_name", workflow_name), ("input_id", input_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if isinstance(branch_index, bool) or not isinstance(branch_index, int) or branch_index < 0:
        raise ValueError("branch_index must be a non-negative int")
    identity = f"{workflow_name}\0{input_id}\0{branch_index}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
    readable = "-".join(
        part
        for part in (
            _safe_path_component(workflow_name, limit=32),
            _safe_path_component(input_id, limit=48),
            f"branch-{branch_index}",
        )
        if part
    )
    return Path(root) / f"{readable}-{digest}"


def _safe_path_component(value: str, *, limit: int) -> str:
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in value)
    return cleaned[:limit].strip("-")


def _workflow_workspace_identity(task: AgentTask) -> tuple[str, str, int]:
    metadata = task.metadata
    workflow_name = metadata.get("workflow_name")
    input_id = metadata.get("workflow_input_id")
    branch_index = metadata.get("branch_index")
    if not isinstance(workflow_name, str) or not workflow_name.strip():
        raise ValueError(
            "reuse_workspace requires AgentTask.metadata.workflow_name to be a non-empty string"
        )
    if not isinstance(input_id, str) or not input_id.strip():
        raise ValueError(
            "reuse_workspace requires AgentTask.metadata.workflow_input_id to be a non-empty string"
        )
    if isinstance(branch_index, bool) or not isinstance(branch_index, int) or branch_index < 0:
        raise ValueError(
            "reuse_workspace requires AgentTask.metadata.branch_index to be a non-negative int"
        )
    return workflow_name, input_id, branch_index


class ExternalAgentRuntime(AgentRuntime):
    """Run each task through its own external agent session and workspace.

    Unlike :class:`AlphaApolloAgentRuntime`, ``run_batch`` is bounded concurrency
    rather than a shared forward pass: each task is an independent subprocess or
    remote session, so the batch exists only to preserve order and identity.
    Failures propagate (fail-fast), matching the AlphaApollo Runtime; per-cell
    tolerance belongs to the evaluation application that already reruns cells.
    """

    def __init__(
        self,
        session_factory: Callable[[], ExternalAgentSession],
        *,
        agent: str,
        model: str,
        workspace_root: Path | str | None = None,
        keep_workspaces: bool = False,
        reuse_workspace: bool = False,
        concurrency: int = 1,
        environment_factory: Callable[[AgentTask], Any] | None = None,
        environment_capability_transport: str = "legacy",
        environment_tool_ids: Sequence[str] = (),
        environment_task_socket_public_path: Path | str | None = None,
        temperature: float = 1.0,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        post_termination_grace_s: float = 30.0,
        workspace_prepare: Callable[[AgentTask, Path], None] | None = None,
        workspace_observe: Callable[[AgentTask, Path], None] | None = None,
    ) -> None:
        if not callable(session_factory):
            raise TypeError("session_factory must be callable")
        if environment_factory is not None and not callable(environment_factory):
            raise TypeError("environment_factory must be callable when provided")
        if (
            not isinstance(environment_capability_transport, str)
            or environment_capability_transport not in ENVIRONMENT_CAPABILITY_TRANSPORTS
        ):
            raise ValueError(
                "environment_capability_transport must be one of "
                f"{sorted(ENVIRONMENT_CAPABILITY_TRANSPORTS)}"
            )
        environment_tool_ids = _validate_environment_tool_ids(environment_tool_ids)
        if environment_capability_transport == "mcp_task_socket":
            if environment_factory is None:
                raise ValueError(
                    "mcp_task_socket environment transport requires environment_factory"
                )
            if not environment_tool_ids:
                raise ValueError(
                    "mcp_task_socket environment transport requires environment_tool_ids"
                )
        elif environment_tool_ids:
            raise ValueError("environment_tool_ids are only valid with mcp_task_socket transport")
        if environment_task_socket_public_path is not None:
            if environment_capability_transport != "mcp_task_socket":
                raise ValueError(
                    "environment_task_socket_public_path is only valid with "
                    "mcp_task_socket transport"
                )
            public_path = Path(environment_task_socket_public_path)
            if not public_path.is_absolute():
                raise ValueError("environment_task_socket_public_path must be absolute")
        else:
            public_path = None
        for name, value in (("agent", agent), ("model", model)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError("concurrency must be at least one")
        if not isinstance(keep_workspaces, bool):
            raise TypeError("keep_workspaces must be a bool")
        if not isinstance(reuse_workspace, bool):
            raise TypeError("reuse_workspace must be a bool")
        if (
            isinstance(post_termination_grace_s, bool)
            or not isinstance(post_termination_grace_s, (int, float))
            or not 0 <= post_termination_grace_s <= threading.TIMEOUT_MAX
            or not math.isfinite(post_termination_grace_s)
        ):
            raise ValueError(
                "post_termination_grace_s must be a finite number between 0 and "
                f"{threading.TIMEOUT_MAX}"
            )
        for name, hook in (
            ("workspace_prepare", workspace_prepare),
            ("workspace_observe", workspace_observe),
        ):
            if hook is not None and not callable(hook):
                raise TypeError(f"{name} must be callable when provided")
        self._session_factory = session_factory
        self._agent = agent
        self._model = model
        self._workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._keep_workspaces = keep_workspaces
        self._reuse_workspace = reuse_workspace
        self._concurrency = concurrency
        self._environment_factory = environment_factory
        self._environment_capability_transport = environment_capability_transport
        self._environment_tool_ids = environment_tool_ids
        self._environment_task_socket_public_path = public_path
        self._workspace_prepare = workspace_prepare
        self._workspace_observe = workspace_observe
        self._post_termination_grace_s = float(post_termination_grace_s)
        # Declared, not enforced: an external agent decides its own decoding, so
        # this records what AlphaApollo asked for, never what it guarantees.
        self._sampling = SamplingOptions(
            temperature=float(temperature), max_tokens=max_tokens, top_p=float(top_p)
        )
        self._closed = False
        self._workspace_lock = threading.Lock()
        self._accepting_batches = True
        self._active_cancellations: set[threading.Event] = set()
        self._reused_root: Path | None = None
        self._cleanup_reused_root: Callable[[], None] | None = None
        self._reused_workspaces: set[Path] = set()
        self._active_reused_workspaces: set[Path] = set()

    def configure_workspace_hooks(
        self,
        *,
        prepare: Callable[[AgentTask, Path], None] | None,
        observe: Callable[[AgentTask, Path], None] | None,
    ) -> None:
        """Bind one composition-owned per-task workspace lifecycle before execution."""

        if prepare is not None and not callable(prepare):
            raise TypeError("prepare must be callable when provided")
        if observe is not None and not callable(observe):
            raise TypeError("observe must be callable when provided")
        with self._workspace_lock:
            if self._closed or not self._accepting_batches:
                raise RuntimeError("ExternalAgentRuntime is closed")
            if self._workspace_prepare is not None or self._workspace_observe is not None:
                raise RuntimeError("workspace hooks are already configured")
            self._workspace_prepare = prepare
            self._workspace_observe = observe

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        if isinstance(tasks, (str, bytes)) or not isinstance(tasks, Sequence):
            raise TypeError("tasks must be a sequence of AgentTask")
        materialized = tuple(tasks)
        if any(not isinstance(task, AgentTask) for task in materialized):
            raise TypeError("tasks must contain AgentTask records")
        identities = [task.task_id for task in materialized]
        if len(set(identities)) != len(identities):
            raise ValueError("tasks must have unique task_id values")
        if self._environment_factory is None and any(task.task_payload for task in materialized):
            raise ValueError(
                "task_payload requires environment_factory; an external agent session "
                "must not receive Environment-only input"
            )
        for task in materialized:
            # The same gate DefaultEnvironment applies before a model sees an
            # observation. An external process is further from us, not closer,
            # so evaluator-only material must not reach it either.
            ensure_safe_environment_input(
                {"system": task.system, "prompt": task.prompt, "metadata": dict(task.metadata)}
            )

        with self._workspace_lock:
            if self._closed or not self._accepting_batches:
                raise RuntimeError("ExternalAgentRuntime is closed")
            if not materialized:
                return []
            cancellation_events = tuple(threading.Event() for _ in materialized)
            self._active_cancellations.update(cancellation_events)

        try:
            workspaces, cleanup_workspaces = self._prepare_workspaces(materialized)
        except BaseException:
            self._finish_batch(cancellation_events)
            raise
        sessions: list[ExternalAgentSession] = []
        environments: list[Any] = []
        environments_lock = threading.Lock()
        primary_error: BaseException | None = None
        try:
            for workspace in workspaces:
                workspace.mkdir(parents=True, exist_ok=True)

            def execute(index: int) -> AgentResult:
                session = self._session_factory()
                if not isinstance(session, ExternalAgentSession):
                    raise TypeError("session_factory must return an ExternalAgentSession")
                sessions.append(session)
                task = materialized[index]
                session_task = replace(task, task_payload={})
                environment = None
                environment_socket = None
                environment_init = None
                rejected_post_termination_calls = 0
                execution_error: BaseException | None = None
                post_termination_stop: _PostTerminationStop | None = None
                environment_capability_metadata: dict[str, Any] | None = None
                try:
                    if self._workspace_prepare is not None:
                        self._workspace_prepare(task, workspaces[index])
                    if self._environment_factory is not None:
                        # Built on its own thread: a simulator Environment binds
                        # its render context to the thread that creates it, and
                        # the socket serves tool calls from a different one.
                        factory = self._environment_factory
                        environment = _ConfinedEnvironment(lambda: factory(task))
                        if environment.raw is None:
                            environment.shutdown()
                            environment = None
                            raise TypeError("environment_factory must return an Environment")
                        with environments_lock:
                            if any(environment.raw is existing for existing in environments):
                                environment.shutdown()
                                environment = None
                                raise TypeError(
                                    "environment_factory must return a distinct Environment "
                                    "for each task"
                                )
                            environments.append(environment.raw)
                        environment_init = environment.initialize(task, seed=None)
                        from alphaapollo.reasoning.runtime.external.bridge import (
                            environment_socket as socket_bridge,
                        )

                        post_termination_stop = _PostTerminationStop(
                            self._post_termination_grace_s,
                            event=cancellation_events[index],
                        )
                        if self._environment_capability_transport == "mcp_task_socket":
                            episode_id = _new_environment_episode_id(task.task_id)
                            environment_socket = socket_bridge.RuntimeEnvironmentTaskSocket(
                                environment,
                                workspaces[index] / socket_bridge.TASK_SOCKET_DESCRIPTOR_NAME,
                                episode_id=episode_id,
                                tool_ids=self._environment_tool_ids,
                                public_socket_path=self._environment_task_socket_public_path,
                                on_terminal=post_termination_stop.arm,
                            )
                            _bind_environment_capability(
                                session,
                                descriptor_path=environment_socket.descriptor_path,
                                socket_path=environment_socket.socket_path,
                                public_socket_path=Path(environment_socket.descriptor.socket_path),
                                episode_id=episode_id,
                                schema_sha256=environment_socket.schema_sha256,
                                tools=environment_socket.tools,
                            )
                            environment_capability_metadata = {
                                "transport": "mcp_task_socket",
                                "episode_id": episode_id,
                                "schema_sha256": environment_socket.schema_sha256,
                                "tools": [tool["name"] for tool in environment_socket.tools],
                            }
                        initial_observation = environment_init.observation
                        if initial_observation not in (None, ""):
                            session_task = replace(
                                session_task,
                                prompt=_external_initial_prompt(
                                    session,
                                    initial_observation,
                                    prompt=session_task.prompt,
                                    workspace=workspaces[index],
                                ),
                            )
                        if self._environment_capability_transport == "legacy":
                            environment_socket = socket_bridge.RuntimeEnvironmentSocket(
                                environment,
                                workspaces[index] / socket_bridge.ENVIRONMENT_SOCKET_NAME,
                                on_terminal=post_termination_stop.arm,
                            )
                    started = time.perf_counter()
                    outcome = _run_external_session(
                        session,
                        session_task,
                        workspace=workspaces[index],
                        cancel=cancellation_events[index],
                    )
                    runtime_seconds = time.perf_counter() - started
                    # The process has returned; a grace timer is no longer
                    # useful and must not fire while the bridge is closing or
                    # the outcome is being projected.
                    if post_termination_stop is not None:
                        post_termination_stop.close()
                    if not isinstance(outcome, ExternalRunOutcome):
                        raise TypeError(
                            f"session for task {task.task_id!r} returned "
                            f"{type(outcome).__name__}; expected ExternalRunOutcome"
                        )
                    transitions: list[EnvironmentTransition] | None = None
                    if environment is not None:
                        assert environment_socket is not None
                        environment_socket.close()
                        if environment_socket.errors:
                            raise environment_socket.errors[0]
                        rejected_post_termination_calls = (
                            environment_socket.rejected_post_termination_calls
                        )
                        transitions = list(environment_socket.transitions)
                        if (
                            not transitions or not transitions[-1].done
                        ) and _has_unbound_generation(
                            outcome.events,
                            final_text=outcome.final_text,
                            termination_reason=outcome.termination_reason,
                        ):
                            response = GenerationResponse(
                                request_id=f"{session_task.task_id}:final",
                                content=outcome.final_text,
                                group_id=session_task.task_id,
                                sample_id=session_task.sample_id,
                            )
                            projector = getattr(environment, "project_response", None)
                            action = (
                                projector(response) if callable(projector) else outcome.final_text
                            )
                            transitions.append(
                                socket_bridge.normalize_environment_transition(
                                    environment.step(action)
                                )
                            )
                    result = project_outcome(
                        session_task,
                        outcome,
                        agent=self._agent,
                        model=self._model,
                        sampling=self._sampling,
                        environment_transitions=transitions,
                        environment_init=environment_init,
                        rejected_post_termination_calls=rejected_post_termination_calls,
                    )
                    runtime_metadata: dict[str, Any] = {
                        **dict(result.metadata),
                        "runtime_seconds": runtime_seconds,
                    }
                    if environment_capability_metadata is not None:
                        runtime_metadata["environment_capability"] = environment_capability_metadata
                    result = replace(result, metadata=runtime_metadata)
                    if self._workspace_observe is not None:
                        self._workspace_observe(task, workspaces[index])
                    return result
                except BaseException as exc:
                    execution_error = exc
                    raise
                finally:
                    cleanup_errors: list[BaseException] = []
                    if post_termination_stop is not None:
                        post_termination_stop.close()
                    if environment_socket is not None:
                        try:
                            environment_socket.close()
                        except BaseException as exc:  # noqa: BLE001 - preserve primary error
                            cleanup_errors.append(exc)
                    if environment is not None:
                        try:
                            if environment_socket is None:
                                environment.close()
                            else:
                                environment_close = environment_socket.run_after_stopped(
                                    environment.close
                                )
                                # A stopped bridge runs the callback synchronously. An
                                # in-flight bridge owns the callback from here and will
                                # close the Environment after its last call returns.
                                if not environment_socket.is_alive:
                                    environment_close.result()
                                else:
                                    environment_close.add_done_callback(
                                        _report_deferred_environment_close
                                    )
                        except BaseException as exc:  # noqa: BLE001 - preserve primary error
                            cleanup_errors.append(exc)
                    if cleanup_errors:
                        if execution_error is None:
                            raise cleanup_errors[0]
                        for cleanup_failure in cleanup_errors:
                            _add_exception_note(
                                execution_error,
                                f"external-agent Episode cleanup also failed: {cleanup_failure}",
                            )

            if self._concurrency == 1:
                return [execute(index) for index in range(len(materialized))]
            with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
                return list(pool.map(execute, range(len(materialized))))
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            errors = _close_all(sessions)
            cleanup_error: BaseException | None = None
            try:
                cleanup_workspaces()
            except BaseException as exc:  # noqa: BLE001 - cleanup is part of the boundary
                cleanup_error = exc
            # A cleanup failure must never mask the failure that caused it.
            if primary_error is not None:
                for cleanup_failure in (*errors, cleanup_error):
                    if cleanup_failure is not None:
                        _add_exception_note(
                            primary_error, f"external-agent cleanup also failed: {cleanup_failure}"
                        )
            runtime_close_error: BaseException | None = None
            try:
                self._finish_batch(cancellation_events)
            except BaseException as exc:  # noqa: BLE001 - lifecycle cleanup is observable
                runtime_close_error = exc
            if primary_error is not None:
                if runtime_close_error is not None:
                    _add_exception_note(
                        primary_error,
                        f"external-agent Runtime cleanup also failed: {runtime_close_error}",
                    )
            elif errors:
                if cleanup_error is not None:
                    _add_exception_note(
                        errors[0], f"external-agent workspace cleanup also failed: {cleanup_error}"
                    )
                if runtime_close_error is not None:
                    _add_exception_note(
                        errors[0],
                        f"external-agent Runtime cleanup also failed: {runtime_close_error}",
                    )
                raise errors[0]
            elif cleanup_error is not None:
                if runtime_close_error is not None:
                    _add_exception_note(
                        cleanup_error,
                        f"external-agent Runtime cleanup also failed: {runtime_close_error}",
                    )
                raise cleanup_error
            elif runtime_close_error is not None:
                raise runtime_close_error

    def close(self) -> None:
        with self._workspace_lock:
            if self._closed:
                return
            if self._active_cancellations:
                raise RuntimeError("cannot close ExternalAgentRuntime while a batch is active")
            self._accepting_batches = False
            self._close_idle_locked()

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        del reason
        with self._workspace_lock:
            if self._closed:
                return
            self._accepting_batches = False
            active = tuple(self._active_cancellations)
            if not active:
                self._close_idle_locked()
                return
        # The shared CLI owner observes these Events and remains solely
        # responsible for process-group termination and reaping. Session,
        # socket, Environment, and workspace cleanup stay on the batch thread.
        for cancel in active:
            cancel.set()

    def _finish_batch(self, cancellations: Sequence[threading.Event]) -> None:
        """Retire one batch and complete a deferred terminate after cleanup."""

        with self._workspace_lock:
            self._active_cancellations.difference_update(cancellations)
            if not self._active_cancellations and not self._accepting_batches:
                self._close_idle_locked()

    def _close_idle_locked(self) -> None:
        """Close persistent workspace state while ``_workspace_lock`` is held."""

        if self._closed:
            return
        if self._active_cancellations:
            raise RuntimeError("cannot close ExternalAgentRuntime while a batch is active")
        self._closed = True
        if self._reuse_workspace and not self._keep_workspaces:
            for workspace in self._reused_workspaces:
                self._remove_workspace_tree(workspace)
            if self._cleanup_reused_root is not None:
                self._cleanup_reused_root()
        self._reused_workspaces.clear()
        self._active_reused_workspaces.clear()
        self._reused_root = None
        self._cleanup_reused_root = None

    def _workspace_base(self) -> tuple[Path, Callable[[], None]]:
        if self._workspace_root is not None:
            root = self._workspace_root
            root.mkdir(parents=True, exist_ok=True)
            return root, lambda: None
        temporary = tempfile.mkdtemp(prefix="alphaapollo-external-")
        root = Path(temporary)
        return root, lambda: self._remove_workspace_tree(root)

    def _remove_workspace_tree(self, path: Path) -> None:
        try:
            shutil.rmtree(path)
        except FileNotFoundError:
            return
        except OSError as exc:
            if self._environment_capability_transport == "mcp_task_socket":
                raise RuntimeError(
                    f"strict external-agent workspace cleanup failed: {path.name}"
                ) from exc

    def _prepare_workspaces(
        self,
        tasks: Sequence[AgentTask],
    ) -> tuple[list[Path], Callable[[], None]]:
        if not self._reuse_workspace:
            root, cleanup_root = self._workspace_base()
            workspaces: list[Path] = []
            try:
                for index, task in enumerate(tasks):
                    prefix = f"{_safe_directory_name(task.task_id, index)}-"
                    workspaces.append(Path(tempfile.mkdtemp(prefix=prefix, dir=root)))
            except BaseException:
                for workspace in workspaces:
                    self._remove_workspace_tree(workspace)
                cleanup_root()
                raise

            def cleanup() -> None:
                if self._keep_workspaces:
                    return
                errors: list[BaseException] = []
                for workspace in workspaces:
                    try:
                        self._remove_workspace_tree(workspace)
                    except BaseException as exc:  # noqa: BLE001 - try every workspace
                        errors.append(exc)
                try:
                    cleanup_root()
                except BaseException as exc:  # noqa: BLE001 - surface after all attempts
                    errors.append(exc)
                if errors:
                    raise errors[0]

            return workspaces, cleanup

        identities = [_workflow_workspace_identity(task) for task in tasks]
        if len(set(identities)) != len(identities):
            raise ValueError(
                "reuse_workspace requires unique workflow_input_id and branch_index "
                "pairs within one batch"
            )
        with self._workspace_lock:
            if self._reused_root is None:
                self._reused_root, self._cleanup_reused_root = self._workspace_base()
            root = self._reused_root
            workspaces = [
                workflow_workspace_path(
                    root,
                    workflow_name=workflow_name,
                    input_id=input_id,
                    branch_index=branch_index,
                )
                for workflow_name, input_id, branch_index in identities
            ]
            overlapping = sorted(set(workspaces) & self._active_reused_workspaces)
            if overlapping:
                raise RuntimeError(
                    "reuse_workspace cannot run the same Workflow input branch concurrently: "
                    f"{overlapping[0]}"
                )
            self._reused_workspaces.update(workspaces)
            self._active_reused_workspaces.update(workspaces)

        def release() -> None:
            with self._workspace_lock:
                self._active_reused_workspaces.difference_update(workspaces)

        return workspaces, release


def _close_all(sessions: Sequence[ExternalAgentSession]) -> list[BaseException]:
    errors: list[BaseException] = []
    for session in sessions:
        try:
            session.close()
        except BaseException as exc:  # noqa: BLE001 - report every close failure
            errors.append(exc)
    return errors


def encode_arguments(value: Any) -> str:
    """Encode structured tool arguments the way ``ToolCall.arguments`` expects."""

    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def flatten_content_blocks(content: Any) -> str:
    """Flatten MCP-style content blocks into the text an observation carries.

    Claude Code tool results and Codex MCP tool results share this shape, so a
    non-text block is preserved as JSON instead of being dropped.
    """

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            else:
                parts.append(json.dumps(copy.deepcopy(block), ensure_ascii=False, default=str))
        return "\n".join(parts)
    return str(content)
