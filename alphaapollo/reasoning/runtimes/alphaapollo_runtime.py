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

"""AlphaApolloAgentRuntime: the AlphaApollo-managed agent loop.

This is the concrete :class:`AgentRuntime` for AlphaApollo-native agents. It runs
a role's model back and forth through an :class:`Env` until the role produces a
final answer, capturing every turn (full model input/output and any tool
round-trip) for the trajectory.

The loop is deliberately thin and owns no tool logic:

1. build a fresh Environment for this invocation (Solver and Verifier get
   separate Environments and workspace state);
2. seed the transcript with the task's system + user prompt;
3. each turn: generate, hand the raw model output to ``Env.step``, and read back
   an observation. A tool call is parsed/executed *inside* the Env; the runtime
   only sees the canonical request/response records it returns;
4. stop when the Env reports ``done`` (the model answered) or the turn budget is
   exhausted.

A ``no_tool`` run uses a minimal text Environment whose ``step`` always reports
``done`` on the first turn, so the same runtime yields a single-shot answer with
no code changes -- the ``no_tool`` / ``python_code`` distinction is entirely the
injected Environment's, per #154.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from alphaapollo.common.environment.base import Env
from alphaapollo.common.generation import (
    GenerationBackend,
    GenerationCandidate,
    GenerationRequest,
    SamplingOptions,
)
from alphaapollo.reasoning.runtimes.agent_runtime import (
    ENV_META_TOOL_ERROR,
    ENV_META_TOOL_REQUEST,
    ENV_META_TOOL_RESPONSE,
    AgentResult,
    AgentTask,
    AgentTurn,
    TokenUsage,
    ToolExchange,
)

__all__ = ["AlphaApolloAgentRuntime"]

# The factory is round-aware: the runtime passes the workflow round (from the task
# metadata) so each Environment instance can record the correct round on its captures
# instead of defaulting to 0. Factories that do not care may ignore the argument.
EnvFactory = Callable[[int], Env[Any, str]]
PartialResultObserver = Callable[[AgentTask, AgentResult], None]


class AlphaApolloAgentRuntime:
    """Drive one role's model<->Environment loop to a final answer.

    ``env_factory`` builds a fresh Environment per :meth:`run`, so repeated
    invocations (and the Solver vs. Verifier roles) never share episode or
    workspace state. ``seed`` is threaded to the backend via ``provider_options``
    so the batch runner's fixed seed schedule is honored when the backend supports
    it; backends that ignore it simply sample normally.
    """

    def __init__(
        self,
        backend: GenerationBackend,
        *,
        model: str,
        env_factory: EnvFactory,
        temperature: float = 0.6,
        max_tokens: int = 4096,
        max_turns: int = 6,
        seed: int | None = None,
        tools: Sequence[Mapping[str, Any]] = (),
        partial_result_observer: PartialResultObserver | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be non-empty")
        if max_turns < 1:
            raise ValueError("max_turns must be at least one")
        self._backend = backend
        self._model = model
        self._env_factory = env_factory
        self._sampling = SamplingOptions(temperature=float(temperature), max_tokens=int(max_tokens))
        self._max_turns = int(max_turns)
        self._seed = seed
        self._partial_result_observer = partial_result_observer
        # Empty unless the composing workflow granted this role tools. The runtime
        # never decides the permission and never picks the tool set.
        self._tools = tuple(dict(tool) for tool in tools)

    def run(self, task: AgentTask) -> AgentResult:
        round_index = _round_of(task)
        env = self._env_factory(round_index)
        turns: list[AgentTurn] = []
        final_text = ""
        reason = "max_turns"
        partial_result_persisted = False

        def persist_completed_turns(error: Exception) -> None:
            """Best-effort persistence for every response completed before an error."""

            nonlocal partial_result_persisted
            if partial_result_persisted or not turns or self._partial_result_observer is None:
                return
            # Set this before invoking user code so an observer failure followed by
            # an Environment close failure cannot duplicate the same durable turns.
            partial_result_persisted = True
            aggregate = TokenUsage()
            for turn in turns:
                aggregate = aggregate + turn.usage
            partial = AgentResult(
                final_text=turns[-1].model_output,
                turns=tuple(turns),
                termination_reason="error",
                usage=aggregate,
            )
            try:
                self._partial_result_observer(task, partial)
            except Exception as evidence_error:  # preserve the execution failure
                error.add_note(
                    "failed to persist completed model turns: "
                    f"{type(evidence_error).__name__}: {evidence_error}"
                )

        try:
            # The Env owns episode state and may provide a benchmark-generated first
            # observation. Tool/text Environments return an empty string and retain
            # the task prompt, preserving the original #159 behavior.
            initial_observation, _ = env.init(task.system, task.prompt)
            user_prompt = str(initial_observation) if initial_observation else task.prompt
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": task.system},
                {"role": "user", "content": user_prompt},
            ]
            for index in range(self._max_turns):
                # Snapshot the exact input to this turn before mutating the transcript,
                # so the recorded turn is independently replayable.
                model_input = tuple({**message} for message in messages)
                response = self._backend.generate(
                    GenerationRequest(
                        model=self._model,
                        messages=messages,
                        sampling=self._sampling,
                        tools=self._tools,
                        provider_options=self._provider_options(),
                    )
                )
                candidate = response.first
                output = candidate.content
                finish_reason = getattr(candidate, "finish_reason", None)
                usage = _usage_from(response.usage)

                # A structured call is handed to the Env as the provider's own
                # message so the tool ingress reads the real call id, name, and
                # argument JSON. Text output keeps the M2.5 path untouched, which
                # is what carries <python_code>.
                action: Any = _assistant_message(candidate) if candidate.tool_calls else output
                try:
                    step = env.step(action)
                    metadata = step.get("metadata") or {}
                    exchange = _tool_exchange(metadata)
                except Exception:
                    # The backend response and its usage are already real even when
                    # Environment processing fails. Retain that completed response;
                    # the partial-result observer durably records it before the
                    # original exception leaves this runtime.
                    turns.append(
                        AgentTurn(
                            index=index,
                            model_input=model_input,
                            model_output=output,
                            tool=None,
                            usage=usage,
                            finish_reason=finish_reason,
                        )
                    )
                    raise
                turns.append(
                    AgentTurn(
                        index=index,
                        model_input=model_input,
                        model_output=output,
                        tool=exchange,
                        usage=usage,
                        finish_reason=finish_reason,
                    )
                )
                final_text = output
                if step.get("done"):
                    # A truncated final turn (provider cut it off at max tokens, or a
                    # content filter) is NOT a clean answer. Type it so downstream can
                    # count it and _final_answer refuses to score the partial text,
                    # instead of silently reporting an unfinished turn as "final".
                    environment_reason = metadata.get("termination_reason")
                    reason = (
                        _final_reason(finish_reason)
                        if environment_reason in (None, "model_output")
                        else str(environment_reason)
                    )
                    break
                # Not done: the Env asked for another turn (a tool ran). Feed the
                # assistant output and the observation (tool response text) back.
                observation = str(step.get("observations") or "")
                messages.extend(_feedback_messages(candidate, metadata, observation))
            if reason == "max_turns":
                terminate = getattr(env, "terminate", None)
                if callable(terminate):
                    terminate(reason)
        except Exception as runtime_error:
            persist_completed_turns(runtime_error)
            raise
        finally:
            try:
                env.close()
            except Exception as close_error:
                # ``close`` runs after the loop's try/except. Without this guard, a
                # cleanup failure after a completed response would bypass the typed-
                # error evidence path and recreate the same zero-cost undercount.
                persist_completed_turns(close_error)
                raise

        aggregate = TokenUsage()
        for turn in turns:
            aggregate = aggregate + turn.usage
        return AgentResult(
            final_text=final_text,
            turns=tuple(turns),
            termination_reason=reason,
            usage=aggregate,
        )

    def _provider_options(self) -> Mapping[str, Any]:
        return {} if self._seed is None else {"seed": self._seed}


def _assistant_message(candidate: GenerationCandidate) -> dict[str, Any]:
    """Render one model turn back in the wire shape the provider expects."""
    message: dict[str, Any] = {"role": "assistant", "content": candidate.content}
    if candidate.tool_calls:
        message["tool_calls"] = [call.to_openai_tool_call() for call in candidate.tool_calls]
    return message


def _feedback_messages(
    candidate: GenerationCandidate,
    metadata: Mapping[str, Any],
    observation: str,
) -> list[dict[str, Any]]:
    """Return the transcript entries that carry one tool result back to the model.

    When a structured call actually executed, the result is returned as a
    ``tool`` message keyed by the provider's own ``tool_call_id``, so the model
    sees the answer to *that* call rather than an unattributed user turn.

    A normalized structured call that is rejected before execution (for example,
    by policy) still has its provider call id, so it is echoed with a matching
    ``tool`` error message. Parse failures without a usable call id fall back to
    plain-text feedback, which is also the path v2 ``<python_code>`` keeps using.
    """
    executed = metadata.get(ENV_META_TOOL_REQUEST)
    call_id = executed.get("call_id") if isinstance(executed, Mapping) else None
    matching = [call for call in candidate.tool_calls if call.id == call_id]
    if not matching:
        return [
            {"role": "assistant", "content": candidate.content},
            {"role": "user", "content": observation},
        ]
    return [
        {
            "role": "assistant",
            "content": candidate.content,
            "tool_calls": [call.to_openai_tool_call() for call in matching],
        },
        {"role": "tool", "tool_call_id": matching[0].id, "content": observation},
    ]


def _round_of(task: AgentTask) -> int:
    """The workflow round from the task metadata (default 0), for the Environment to
    stamp on its captures. Non-int metadata is ignored rather than raising."""

    value = task.metadata.get("round")
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _final_reason(finish_reason: str | None) -> str:
    """Map a provider stop reason for a done turn to a typed termination reason.

    A clean stop (``"stop"``/``"tool_calls"``/unknown) is ``"final"``; a length cut
    is ``"truncated"``; any other provider stop (e.g. ``"content_filter"``) is
    ``"stopped_<reason>"`` so it is auditable and never scored as a clean answer.
    """

    if finish_reason in (None, "", "stop", "tool_calls"):
        return "final"
    if finish_reason == "length":
        return "truncated"
    return f"stopped_{finish_reason}"


def _tool_exchange(metadata: Mapping[str, Any]) -> ToolExchange | None:
    request = metadata.get(ENV_META_TOOL_REQUEST)
    if request is None:
        return None
    error = metadata.get(ENV_META_TOOL_ERROR)
    response = metadata.get(ENV_META_TOOL_RESPONSE)
    return ToolExchange(
        request=request,
        response=response,
        ok=error is None,
        error=None if error is None else str(error),
    )


def _usage_from(usage: Mapping[str, Any]) -> TokenUsage:
    """Parse OpenAI-style usage; unknown/absent counts become zero."""

    return TokenUsage(
        prompt_tokens=_non_negative_int(usage.get("prompt_tokens")),
        completion_tokens=_non_negative_int(usage.get("completion_tokens")),
    )


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value
