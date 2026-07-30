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

"""Adapters between model actions and the canonical atomic tool executor."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.execution import (
    ExecutionContext,
    ToolError,
    ToolExecutor,
    ToolRequest,
    ToolResponse,
)
from alphaapollo.common.execution.tools.catalog import ToolCatalog
from alphaapollo.common.execution.tools.policy import ExecutionPolicy
from alphaapollo.common.execution.tools.preflight import prepare_tool_request

logger = logging.getLogger(__name__)


class ToolAcquisitionError(RuntimeError):
    """Typed failure raised before a sandbox begins executing a request."""

    def __init__(
        self,
        code: str = "sandbox_unavailable",
        message: str = "sandbox acquisition failed",
    ) -> None:
        if not code.strip() or not message.strip():
            raise ValueError("tool acquisition error code and message must be non-empty")
        self.code = code
        self.public_message = message
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ToolExecutionError:
    """Failure at or after the execution boundary."""

    stage: str
    code: str
    message: str
    attempted: bool

    def __post_init__(self) -> None:
        if self.stage not in {"acquire", "execute", "timeout", "internal"}:
            raise ValueError("invalid tool execution error stage")
        if not self.code.strip() or not self.message.strip():
            raise ValueError("tool execution error code and message must be non-empty")


@dataclass(frozen=True, slots=True)
class ToolBridgeResult:
    """Normalized result for zero or one tool call."""

    model_output: str | None = None
    request: ToolRequest | None = None
    response: ToolResponse | None = None
    error: ToolError | ToolExecutionError | None = None
    attempted: bool = False

    def __post_init__(self) -> None:
        if self.model_output is not None and (
            self.request is not None or self.response is not None or self.error is not None
        ):
            raise ValueError("ordinary model output cannot contain a tool result")
        if self.response is not None and self.request is None:
            raise ValueError("a tool response requires its normalized request")
        if self.request is not None and self.response is None and self.error is None:
            raise ValueError("a normalized request requires a response or error")
        if self.response is not None and self.error is not None:
            raise ValueError("a bridge result cannot contain both response and error")
        if self.response is not None and not self.attempted:
            raise ValueError("a tool response must be marked attempted")
        if isinstance(self.error, ToolError) and self.attempted:
            raise ValueError("pre-execution ToolError cannot be marked attempted")
        if isinstance(self.error, ToolExecutionError):
            if self.request is None:
                raise ValueError("an execution error requires its normalized request")
            if self.attempted is not self.error.attempted:
                raise ValueError("bridge and execution error attempted flags must agree")

    @property
    def is_tool_call(self) -> bool:
        return self.request is not None or self.error is not None

    def observation_payload(self) -> dict[str, Any]:
        """Return one JSON-compatible runtime-facing tool result."""
        if not self.is_tool_call:
            raise ValueError("ordinary model output has no tool observation")
        if self.response is not None:
            return {
                "ok": self.response.exit_code == 0,
                "call_id": self.response.call_id,
                "tool_id": self.response.tool_id,
                "stdout": self.response.stdout,
                "stderr": self.response.stderr,
                "exit_code": self.response.exit_code,
                "artifacts": [
                    ref.model_dump(mode="json") for ref in self.response.artifacts
                ],
            }
        else:
            assert self.error is not None
            return {
                "ok": False,
                "call_id": getattr(self.error, "call_id", None)
                or (self.request.call_id if self.request else None),
                "tool_id": getattr(self.error, "tool_id", None)
                or (self.request.tool_id if self.request else None),
                "error": {
                    "stage": self.error.stage,
                    "code": self.error.code,
                    "message": self.error.message,
                    "attempted": self.attempted,
                },
            }

    @staticmethod
    def format_observation(payload: dict[str, Any]) -> str:
        """Encode a governed payload with the v2-compatible response tags."""
        return f"<tool_response>\n{json.dumps(payload, sort_keys=True)}\n</tool_response>"

    def observation_text(self) -> str:
        return self.format_observation(self.observation_payload())


@runtime_checkable
class ToolBridge(Protocol):
    """Environment-facing seam for exactly one model action."""

    def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult: ...


class CanonicalToolBridge:
    """Run existing ingress, catalog, policy, and executor in dependency order."""

    def __init__(
        self,
        executor: ToolExecutor,
        *,
        catalog: ToolCatalog | None = None,
        policy: ExecutionPolicy | None = None,
    ) -> None:
        self._executor = executor
        self._catalog = catalog
        self._policy = policy

    def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
        prepared = prepare_tool_request(
            action,
            context,
            catalog=self._catalog,
            policy=self._policy,
        )
        if prepared is None:
            return ToolBridgeResult(model_output=_extract_text_output(action))
        if isinstance(prepared, ToolError):
            return ToolBridgeResult(error=prepared)
        try:
            response = self._executor.execute(prepared, context)
        except ToolAcquisitionError as exc:
            logger.warning(
                "tool sandbox acquisition failed for call %s: %s",
                prepared.call_id,
                exc.code,
            )
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="acquire",
                    code=exc.code,
                    message=exc.public_message,
                    attempted=False,
                ),
                attempted=False,
            )
        except TimeoutError as exc:
            logger.warning(
                "tool execution timed out for call %s: %s",
                prepared.call_id,
                exc,
            )
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="timeout",
                    code="execution_timeout",
                    message="tool execution timed out",
                    attempted=True,
                ),
                attempted=True,
            )
        except Exception as exc:
            logger.exception(
                "tool execution failed for call %s with %s",
                prepared.call_id,
                type(exc).__name__,
            )
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="execute",
                    code="execution_exception",
                    message="tool execution failed",
                    attempted=True,
                ),
                attempted=True,
            )
        if not isinstance(response, ToolResponse):
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="internal",
                    code="invalid_executor_response",
                    message="tool executor violated the response contract",
                    attempted=True,
                ),
                attempted=True,
            )
        if (
            response.call_id != prepared.call_id
            or response.tool_id != prepared.tool_id
        ):
            logger.error(
                "tool executor response identity mismatch for call %s",
                prepared.call_id,
            )
            return ToolBridgeResult(
                request=prepared,
                error=ToolExecutionError(
                    stage="internal",
                    code="response_identity_mismatch",
                    message="tool executor returned a response for a different request",
                    attempted=True,
                ),
                attempted=True,
            )
        return ToolBridgeResult(request=prepared, response=response, attempted=True)


def _extract_text_output(action: Any) -> str:
    """Return final text from a normalized no-tool provider response."""
    if isinstance(action, str):
        return action
    raw: Any = action
    model_dump = getattr(action, "model_dump", None)
    if not isinstance(raw, Mapping) and callable(model_dump):
        try:
            raw = model_dump()
        except (TypeError, ValueError):
            return ""
    if not isinstance(raw, Mapping):
        return ""
    choices = raw.get("choices")
    if (
        isinstance(choices, Sequence)
        and not isinstance(choices, (str, bytes))
        and len(choices) == 1
        and isinstance(choices[0], Mapping)
    ):
        raw = choices[0].get("message", {})
    elif isinstance(raw.get("message"), Mapping):
        raw = raw["message"]
    if not isinstance(raw, Mapping):
        return ""
    content = raw.get("content")
    return content if isinstance(content, str) else ""


class FakeToolBridge:
    """Deterministic bridge used by tests and upstream runtime development."""

    def __init__(self, results: Iterable[ToolBridgeResult]) -> None:
        self._results = iter(results)
        self.actions: list[Any] = []
        self.contexts: list[ExecutionContext] = []

    def dispatch(self, action: Any, context: ExecutionContext) -> ToolBridgeResult:
        self.actions.append(action)
        self.contexts.append(context)
        try:
            return next(self._results)
        except StopIteration as exc:
            raise RuntimeError("FakeToolBridge has no result for this action") from exc


__all__ = [
    "CanonicalToolBridge",
    "FakeToolBridge",
    "ToolBridge",
    "ToolBridgeResult",
    "ToolAcquisitionError",
    "ToolExecutionError",
]
