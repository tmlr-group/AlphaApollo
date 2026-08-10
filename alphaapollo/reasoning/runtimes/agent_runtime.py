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

"""AgentRuntime: the common agent-loop seam for Solver and Verifier roles.

Layer separation (issue #154, §2.1). The workflow layer owns coordination,
retry, termination, and outputs. Below it, an ``AgentRuntime`` owns *one role's
agent loop*: it drives a model back and forth through an :class:`Env` until the
role produces a final answer. It is the same protocol for AlphaApollo-managed
agents (:class:`AlphaApolloAgentRuntime`) and, later, external runtimes (Codex,
pi) that own their own interaction loop.

What lives where, and what this contract deliberately does NOT do:

* The runtime **never parses ``<python_code>`` / ``<tool_response>`` tokens.** It
  hands the model's raw output to ``Env.step`` and reads back an observation. The
  Environment's protocol handler parses the tags into a canonical
  :class:`~alphaapollo.common.execution.protocols.ToolRequest`; the lower-level
  ``ToolExecutor`` executes and sandboxes. This keeps the tag protocol out of the
  high-level engine, exactly as #154 requires.
* The runtime **never sees ground truth.** It is handed only an
  :class:`AgentTask` (system + prompt text). GT isolation is enforced upstream
  (the workflow sanitizes the problem) and is preserved here structurally.
* The runtime **does not certify.** An LLM verifier remains non-certifying even
  when it runs Python; certification is the loop/engine's job.

The ``Env`` seam is :class:`alphaapollo.common.environment.base.Env` (``init`` /
``step`` / ``close`` -- not a Gym ``reset``). This module refines the *semantics*
the runtime relies on without redefining the protocol: see :data:`ENV_CONTRACT`.

These are short-lived runtime records (frozen dataclasses), mirroring the
execution layer. Durable trajectory persistence uses the Schema bus; a recorder
projects an :class:`AgentResult` into ``TrajectoryEvent`` records elsewhere.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution.tools.specs import INTERNAL_PYTHON_TOOL_ID

__all__ = [
    "ENV_CONTRACT",
    "AgentResult",
    "AgentRuntime",
    "AgentTask",
    "AgentTurn",
    "TokenUsage",
    "ToolExchange",
]


# A human-readable statement of the semantics ``AlphaApolloAgentRuntime`` requires
# from a concrete ``Env`` implementation. The base ``Env`` protocol fixes the
# method shapes; this fixes their meaning for the text/tool agent loop so the
# Environment owner (Module 2) and this runtime agree without a second protocol.
ENV_CONTRACT = (
    "AlphaApolloAgentRuntime drives Env as follows. init(system, prompt) starts one "
    "episode and returns (observation, metadata); a non-empty initial observation "
    "becomes the first user turn, otherwise the runtime uses `prompt`. step(action) "
    "consumes the model's text or structured output for one "
    "turn and returns EnvStepOutput. When the action contains a tool call, the Env "
    "parses it (ingress), executes it (ToolExecutor/sandbox), sets observations to the "
    "tool-response text, done=False, and records the canonical ToolRequest/ToolResponse "
    "under metadata keys 'tool_request' and 'tool_response'. When the action contains no "
    "tool call, the Env sets done=True and observations to '' -- the action IS the final "
    "answer. A no-tool Environment always returns done=True. close() releases resources."
)

# Metadata keys the runtime reads back from EnvStepOutput["metadata"].
# A tool exchange is recorded only when ENV_META_TOOL_REQUEST is present, so a plain
# refusal (e.g. tool budget spent) carries ENV_META_TOOL_REFUSED instead and is not
# counted as a tool call or a tool failure.
ENV_META_TOOL_REQUEST = "tool_request"
ENV_META_TOOL_RESPONSE = "tool_response"
ENV_META_TOOL_ERROR = "tool_error"
ENV_META_TOOL_REFUSED = "tool_refused"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Best-effort token accounting for one turn or an aggregate.

    Backends that do not report usage leave these at zero; the batch report must
    treat zero as "unknown", not "free".
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )


@dataclass(frozen=True, slots=True)
class ToolExchange:
    """One tool round-trip recorded for a turn.

    ``request`` and ``response`` are JSON-safe projections of the canonical
    ``ToolRequest`` / ``ToolResponse`` the Environment produced, so the durable
    trajectory never carries backend handles or execution objects. ``ok`` is a
    convenience flag; ``error`` holds a typed parse/policy failure message when
    the Environment rejected the call before execution.
    """

    request: Mapping[str, Any]
    response: Mapping[str, Any] | None
    ok: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class AgentTurn:
    """One model turn: the messages sent, the text produced, and any tool call.

    ``model_input`` is the full ordered message list handed to the backend
    (system + running transcript), so the turn is independently replayable.
    """

    index: int
    model_input: tuple[Mapping[str, Any], ...]
    model_output: str
    tool: ToolExchange | None
    usage: TokenUsage
    # The provider's stop reason for this turn ("stop", "length", "content_filter",
    # ...), preserved so a truncated turn is auditable rather than inferred. None when
    # the backend does not report one.
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class AgentTask:
    """The GT-free work handed to a runtime for one role invocation.

    ``system`` is the role instruction (solver vs. verifier prompt). ``prompt`` is
    the initial user turn (the problem, or the candidate-to-audit). ``metadata`` is
    non-authoritative attribution (role, session id) for the trajectory only.
    """

    system: str
    prompt: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AgentResult:
    """The outcome of one runtime invocation.

    ``final_text`` is the role's last model output (the candidate solution, or the
    verifier's judgment text). ``turns`` is the ordered, replayable transcript.
    ``termination_reason`` is one of: ``"final"`` (the Environment reported done and
    the model stopped cleanly with an answer), ``"truncated"`` (the Environment
    reported done but the provider cut the final turn off -- e.g. ``finish_reason ==
    "length"`` -- so the "answer" is incomplete and must NOT be scored as clean),
    ``"stopped_<reason>"`` (any other provider stop such as a content filter), or
    ``"max_turns"`` (the turn budget was exhausted). A backend failure is not
    represented here: the runtime lets the exception propagate, and the batch runner
    records it as a typed-failure run.
    """

    final_text: str
    turns: tuple[AgentTurn, ...]
    termination_reason: str
    usage: TokenUsage

    @property
    def tool_calls(self) -> int:
        return sum(1 for turn in self.turns if turn.tool is not None)

    @property
    def tool_failures(self) -> int:
        return sum(1 for turn in self.turns if turn.tool is not None and not turn.tool.ok)

    def tool_failures_for(self, tool_id: str) -> int:
        """Count failed calls for one canonical tool id."""
        return sum(
            1
            for turn in self.turns
            if turn.tool is not None
            and turn.tool.request.get("tool_id") == tool_id
            and not turn.tool.ok
        )

    def tool_repairs_for(self, tool_id: str) -> int:
        """Count failed calls whose next attempt of the same tool succeeds.

        A final answer after a failure is not itself a code repair. Requiring the
        next same-tool interaction to succeed keeps the evaluation signal tied to
        an observed failed-code -> revised-code execution sequence without counting
        unrelated public-tool transitions.
        """
        interactions = [
            turn.tool
            for turn in self.turns
            if turn.tool is not None and turn.tool.request.get("tool_id") == tool_id
        ]
        return sum(
            1
            for current, following in zip(interactions, interactions[1:], strict=False)
            if not current.ok and following.ok
        )

    @property
    def python_tool_failures(self) -> int:
        return self.tool_failures_for(INTERNAL_PYTHON_TOOL_ID)

    @property
    def python_tool_repairs(self) -> int:
        """Count failed Python calls whose next Python attempt succeeds."""
        return self.tool_repairs_for(INTERNAL_PYTHON_TOOL_ID)


@runtime_checkable
class AgentRuntime(Protocol):
    """Run one role's agent loop to a final answer.

    Implementations own the loop policy (how many turns, when to stop, whether and
    how to use tools) but must preserve the invariants above: no tag parsing, no
    ground truth, no certification. A runtime is constructed with whatever backend
    and Environment it needs; ``run`` carries only the per-invocation task.
    """

    def run(self, task: AgentTask) -> AgentResult: ...
