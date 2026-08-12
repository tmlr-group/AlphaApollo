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

"""Reference Environments for the two-day VanillaWorkflow slice.

Module 2 (Environment + Trajectory) owns the production Environment. These two
reference implementations exist so ``AlphaApolloAgentRuntime`` and
``VanillaWorkflow`` run end to end *now*, offline, and so they double as the
executable specification of ``ENV_CONTRACT``:

* :class:`TextEnvironment` -- the ``no_tool`` mode. Every model turn is final;
  ``step`` always reports ``done``. No tool call is ever parsed or executed.
* :class:`PythonToolEnvironment` -- the ``python_code`` mode. ``step`` parses the
  model output with the shared ``ingress.normalize`` (so the ``<python_code>`` tag
  protocol lives in the Environment, never in the workflow), delegates execution
  to an injected ``ToolExecutor``, and returns a ``<tool_response>`` observation.

Both implement the shared ``Env`` seam (``init`` / ``step`` / ``close``) and depend
only on the common execution layer -- never on the workflow above them. When
Module 2's Environment lands, VanillaWorkflow swaps the ``env_factory`` with no
change to the runtime or the workflow.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from alphaapollo.common.environment.base import Env, EnvStepOutput
from alphaapollo.common.execution.protocols import (
    ExecutionContext,
    ToolError,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools import (
    FEEDBACK_MODES,
    FeedbackMode,
    format_tool_response_payload,
    tool_response_payload,
)
from alphaapollo.common.execution.tools.ingress import normalize
from alphaapollo.reasoning.runtimes.agent_runtime import (
    ENV_META_TOOL_ERROR,
    ENV_META_TOOL_REFUSED,
    ENV_META_TOOL_REQUEST,
    ENV_META_TOOL_RESPONSE,
)

__all__ = ["PythonToolEnvironment", "TextEnvironment", "format_tool_response"]


class TextEnvironment(Env[str, str]):
    """Minimal ``no_tool`` Environment: the model's first output is the answer."""

    def init(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        return "", {}

    def step(self, action: str) -> EnvStepOutput:
        return {"observations": "", "reward": 0.0, "done": True, "metadata": {}}

    def close(self) -> None:
        return None


class PythonToolEnvironment(Env[str, str]):
    """``python_code`` Environment: parse one tool call, execute, observe.

    ``executor`` is the shared ``ToolExecutor`` seam; ``context`` carries the
    system-owned execution identity (session, actor, workspace, timeout) and must
    never come from model output. ``max_tool_calls`` bounds how many tool calls one
    episode will *execute* (malformed calls count too). The Environment never forces
    ``done`` on the budget: once the budget is spent it stops executing tools and
    asks the model to answer, so termination is always either a real final answer
    (``done``) or the runtime's ``max_turns`` -- never a tool call mislabeled as an
    answer.
    """

    def __init__(
        self,
        executor: ToolExecutor,
        context: ExecutionContext,
        *,
        max_tool_calls: int = 4,
        allowed_tool_ids: Iterable[str] | None = None,
        feedback_mode: FeedbackMode = "differentiated",
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be at least one")
        if feedback_mode not in FEEDBACK_MODES:
            raise ValueError(
                f"unknown feedback_mode {feedback_mode!r}; expected one of {sorted(FEEDBACK_MODES)}"
            )
        self._executor = executor
        self._context = context
        self._max_tool_calls = int(max_tool_calls)
        self._feedback_mode = feedback_mode
        if isinstance(allowed_tool_ids, (str, bytes)):
            raise TypeError("allowed_tool_ids must be an iterable of tool ids")
        if allowed_tool_ids is None:
            self._allowed_tool_ids: frozenset[str] | None = None
        else:
            tool_ids = frozenset(allowed_tool_ids)
            if any(not isinstance(tool_id, str) or not tool_id.strip() for tool_id in tool_ids):
                raise ValueError("allowed_tool_ids must contain only non-empty strings")
            self._allowed_tool_ids = tool_ids
        self._tool_calls = 0

    def init(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        self._tool_calls = 0
        return "", {}

    def step(self, action: Any) -> EnvStepOutput:
        parsed = normalize(action)
        if parsed is None:
            # No tool call in this turn -- the action is the final answer.
            return {"observations": "", "reward": 0.0, "done": True, "metadata": {}}

        # Any tool call (valid or malformed) consumes budget. Once spent, refuse to
        # execute further tools and nudge the model to answer; the run then ends on a
        # real answer or the runtime's max_turns, never on a mislabeled tool call.
        self._tool_calls += 1
        if self._tool_calls > self._max_tool_calls:
            # A refusal is not a tool failure: it carries the refused key (not a tool
            # request/error), so it counts as neither a tool call nor a failure and no
            # TOOL_FAILED event is emitted -- otherwise a long, fully-successful run
            # would report an inflated failure rate.
            note = "tool budget exhausted; provide your final answer now"
            return {
                "observations": format_tool_response(note),
                "reward": 0.0,
                "done": False,
                "metadata": {ENV_META_TOOL_REFUSED: "budget_exhausted"},
            }

        last = self._tool_calls == self._max_tool_calls
        suffix = "\nThis was the last tool call; provide your final answer now." if last else ""

        if isinstance(parsed, ToolError):
            # Malformed tool call: surface the typed failure so the model can correct,
            # and record it as an attempted (failed) tool turn.
            metadata: dict[str, Any] = {
                ENV_META_TOOL_REQUEST: {
                    "source": "python_code",
                    "call_id": parsed.call_id,
                    "tool_id": parsed.tool_id,
                    "stage": parsed.stage,
                    "code": parsed.code,
                    "attempted": False,
                    **(
                        {"canonicalization_status": "rejected_before_resolution"}
                        if parsed.tool_id is None
                        else {}
                    ),
                },
                ENV_META_TOOL_ERROR: parsed.message,
            }
            return {
                "observations": format_tool_response_payload(
                    tool_response_payload(
                        parsed,
                        feedback_mode=self._feedback_mode,
                    )
                )
                + suffix,
                "reward": 0.0,
                "done": False,
                "metadata": metadata,
            }

        if self._allowed_tool_ids is not None and parsed.tool_id not in self._allowed_tool_ids:
            note = f"tool {parsed.tool_id!r} is not granted to this role"
            return {
                "observations": format_tool_response(f"tool call rejected at policy: {note}")
                + suffix,
                "reward": 0.0,
                "done": False,
                "metadata": {
                    ENV_META_TOOL_REQUEST: _request_to_json(parsed),
                    ENV_META_TOOL_ERROR: note,
                },
            }

        response = self._executor.execute(parsed, self._context)
        observation = (
            format_tool_response_payload(
                tool_response_payload(response, feedback_mode=self._feedback_mode)
            )
            + suffix
        )
        metadata: dict[str, Any] = {
            ENV_META_TOOL_REQUEST: _request_to_json(parsed),
            ENV_META_TOOL_RESPONSE: _response_to_json(response),
        }
        # A non-zero exit is an execution failure: mark it so tool_failures and the
        # reported success rate count it, rather than treating "the tool ran" as
        # "the tool succeeded". The response is still recorded either way.
        if response.exit_code != 0:
            metadata[ENV_META_TOOL_ERROR] = f"tool exited with code {response.exit_code}"
        return {
            "observations": observation,
            "reward": 0.0,
            "done": False,
            "metadata": metadata,
        }

    def close(self) -> None:
        return None


def format_tool_response(body: str) -> str:
    """Wrap a tool result in the v2-compatible ``<tool_response>`` envelope.

    The body is escaped the same way as the production
    ``common.execution.tools.tool_response.format_tool_response_payload`` (``<``/``>``
    to their ``\\u00XX`` forms), so untrusted tool output that prints
    ``</tool_response>`` cannot terminate the envelope early and inject a fake turn.
    """

    encoded = body.replace("<", "\\u003c").replace(">", "\\u003e")
    return f"<tool_response>\n{encoded}\n</tool_response>"


def _request_to_json(request: ToolRequest) -> dict[str, Any]:
    return {
        "call_id": request.call_id,
        "tool_id": request.tool_id,
        "arguments": dict(request.arguments),
        "source": request.source,
    }


def _response_to_json(response: ToolResponse) -> dict[str, Any]:
    return {
        "call_id": response.call_id,
        "tool_id": response.tool_id,
        "stdout": response.stdout,
        "stderr": response.stderr,
        "exit_code": response.exit_code,
        "artifact_count": len(response.artifacts),
    }
