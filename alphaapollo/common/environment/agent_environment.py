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

"""Composable environment for AlphaApollo-managed agent runtimes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from alphaapollo.common.environment.base import Env, EnvStepOutput
from alphaapollo.common.environment.events import (
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
)
from alphaapollo.common.environment.session import EnvironmentSession
from alphaapollo.common.environment.state import (
    EnvironmentLifecycleError,
    EnvironmentObservation,
    EnvironmentState,
)
from alphaapollo.common.environment.tool_bridge import (
    ToolBridge,
    ToolBridgeResult,
    ToolExecutionError,
)
from alphaapollo.common.execution import ToolError

logger = logging.getLogger(__name__)

Cleanup = Callable[[EnvironmentSession], None]


class AgentEnvironment(Env[str, Any]):
    """One policy-free episode between an agent runtime and atomic tools.

    Ordinary model output is returned as a terminal candidate. Tool calls are
    delegated to ``ToolBridge`` and yield a non-terminal observation so the
    runtime can continue the same agent turn loop.
    """

    def __init__(
        self,
        *,
        tool_bridge: ToolBridge,
        event_sink: EnvironmentEventSink | None = None,
        max_steps: int | None = None,
        tool_timeout_s: float | None = None,
        cleanup: Cleanup | None = None,
    ) -> None:
        if max_steps is not None and (
            isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer when provided")
        if tool_timeout_s is not None and (
            isinstance(tool_timeout_s, bool)
            or not isinstance(tool_timeout_s, (int, float))
            or tool_timeout_s <= 0
        ):
            raise ValueError("tool_timeout_s must be positive when provided")
        self._tool_bridge = tool_bridge
        self._events = event_sink or NullEnvironmentEventSink()
        self._max_steps = max_steps
        self._tool_timeout_s = tool_timeout_s
        self._cleanup = cleanup
        self._session: EnvironmentSession | None = None
        self._closed_without_session = False

    @property
    def session(self) -> EnvironmentSession | None:
        return self._session

    @property
    def state(self) -> EnvironmentState:
        if self._session is None:
            return (
                EnvironmentState.CLOSED
                if self._closed_without_session
                else EnvironmentState.CREATED
            )
        return self._session.state

    def init(
        self,
        *,
        session_id: str,
        actor: str,
        branch_id: str = "main",
        initial_observation: str = "",
        workspace_snapshot_ref: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if self._session is not None or self._closed_without_session:
            raise EnvironmentLifecycleError(
                f"init requires created state, got {self.state.value}"
            )
        if not isinstance(initial_observation, str):
            raise TypeError("initial_observation must be a string")
        session = EnvironmentSession(
            session_id=session_id,
            actor=actor,
            branch_id=branch_id,
            workspace_snapshot_ref=workspace_snapshot_ref,
        )
        session.activate()
        self._session = session
        self._emit(
            EnvironmentEventKind.INITIALIZED,
            {
                "has_initial_observation": bool(initial_observation),
                "workspace_snapshot_ref": workspace_snapshot_ref,
            },
        )
        return initial_observation, {"session": session.snapshot()}

    def step(self, action: Any) -> EnvStepOutput:
        session = self._require_session()
        session.require_active()
        self._emit(
            EnvironmentEventKind.ACTION_RECEIVED,
            {"action_type": type(action).__name__},
        )
        try:
            result = self._tool_bridge.dispatch(
                action,
                session.execution_context(timeout_s=self._tool_timeout_s),
            )
        except Exception as exc:
            return self._internal_failure(exc)
        if not isinstance(result, ToolBridgeResult):
            return self._internal_failure(
                TypeError(
                    f"tool bridge returned {type(result).__name__}, expected ToolBridgeResult"
                )
            )

        session.advance()
        if not result.is_tool_call:
            observation = EnvironmentObservation(
                kind="model_output",
                content=result.model_output or "",
            )
            session.terminate("model_output")
            self._emit_observation(observation)
            self._emit(
                EnvironmentEventKind.TERMINATED,
                {"reason": session.termination_reason},
            )
            return self._output(observation, done=True)

        self._emit_tool_result(result)
        observation = self._tool_observation(result)
        done = False
        if self._max_steps is not None and session.step_index >= self._max_steps:
            session.terminate("max_steps")
            done = True
        self._emit_observation(observation)
        if done:
            self._emit(
                EnvironmentEventKind.TERMINATED,
                {"reason": session.termination_reason},
            )
        return self._output(observation, done=done)

    def terminate(self, reason: str = "runtime_requested") -> None:
        session = self._require_session()
        session.terminate(reason)
        self._emit(EnvironmentEventKind.TERMINATED, {"reason": reason})

    def close(self) -> None:
        if self._session is None:
            self._closed_without_session = True
            return
        session = self._session
        if session.state is EnvironmentState.CLOSED:
            return
        if self._cleanup is not None:
            try:
                self._cleanup(session)
            except Exception as exc:
                message = f"{type(exc).__name__}: cleanup failed"
                session.cleanup_errors.append(message)
                logger.exception(
                    "environment cleanup failed for session %s", session.session_id
                )
        session.close()
        try:
            self._emit(
                EnvironmentEventKind.CLOSED,
                {"cleanup_errors": list(session.cleanup_errors)},
            )
        except Exception:
            # Cleanup and lifecycle closure have already happened. A broken audit
            # sink is visible in logs but must not strand resources in ACTIVE.
            logger.exception(
                "failed to record environment closure for session %s",
                session.session_id,
            )

    def _require_session(self) -> EnvironmentSession:
        if self._session is None:
            raise EnvironmentLifecycleError(
                f"operation requires initialized environment, got {self.state.value}"
            )
        return self._session

    def _emit(self, kind: EnvironmentEventKind, payload: dict[str, Any]) -> None:
        self._events.emit(kind, self._require_session(), payload)

    def _emit_tool_result(self, result: ToolBridgeResult) -> None:
        session = self._require_session()
        if result.request is not None:
            self._emit(
                EnvironmentEventKind.TOOL_REQUESTED,
                {
                    "call_id": result.request.call_id,
                    "tool_id": result.request.tool_id,
                    "source": result.request.source,
                },
            )
        if isinstance(result.error, ToolError):
            self._emit(
                EnvironmentEventKind.PREFLIGHT_FAILED,
                {
                    "call_id": result.error.call_id,
                    "tool_id": result.error.tool_id,
                    "stage": result.error.stage,
                    "code": result.error.code,
                    "attempted": False,
                },
            )
            return
        ok = result.response is not None and result.response.exit_code == 0
        payload: dict[str, Any] = {
            "call_id": result.request.call_id if result.request else None,
            "tool_id": result.request.tool_id if result.request else None,
            "ok": ok,
            "attempted": result.attempted,
        }
        if result.response is not None:
            payload["exit_code"] = result.response.exit_code
        elif isinstance(result.error, ToolExecutionError):
            payload["stage"] = result.error.stage
            payload["code"] = result.error.code
        self._events.emit(EnvironmentEventKind.EXECUTION_COMPLETED, session, payload)

    def _emit_observation(self, observation: EnvironmentObservation) -> None:
        # The durable event records shape and outcome, not stdout/model text. Full
        # content belongs in an explicitly governed artifact capture layer.
        self._emit(
            EnvironmentEventKind.OBSERVATION_EMITTED,
            {
                "kind": observation.kind,
                "call_id": observation.call_id,
                "tool_id": observation.tool_id,
                "attempted": observation.attempted,
                "exit_code": observation.exit_code,
                "error_stage": observation.error_stage,
                "error_code": observation.error_code,
            },
        )

    def _tool_observation(self, result: ToolBridgeResult) -> EnvironmentObservation:
        call_id = result.request.call_id if result.request else None
        tool_id = result.request.tool_id if result.request else None
        if isinstance(result.error, ToolError):
            call_id = result.error.call_id or call_id
            tool_id = result.error.tool_id or tool_id
        error = result.error
        error_stage = error.stage if error else None
        error_code = error.code if error else None
        if result.response is not None and result.response.exit_code != 0:
            error_stage = "execute"
            error_code = "nonzero_exit"
        return EnvironmentObservation(
            kind=(
                "tool_response"
                if result.response is not None and result.response.exit_code == 0
                else "tool_error"
            ),
            content=result.observation_text(),
            call_id=call_id,
            tool_id=tool_id,
            attempted=result.attempted,
            exit_code=result.response.exit_code if result.response else None,
            error_stage=error_stage,
            error_code=error_code,
        )

    def _internal_failure(self, exc: Exception) -> EnvStepOutput:
        session = self._require_session()
        logger.error(
            "environment step failed for session %s with %s",
            session.session_id,
            type(exc).__name__,
            exc_info=exc,
        )
        session.fail("internal_error")
        observation = EnvironmentObservation(
            kind="environment_error",
            content="environment internal error",
            error_stage="internal",
            error_code="environment_internal_error",
        )
        self._emit(
            EnvironmentEventKind.FAILED,
            {
                "error_type": type(exc).__name__,
                "error_code": observation.error_code,
            },
        )
        self._emit_observation(observation)
        return self._output(observation, done=True)

    def _output(
        self,
        observation: EnvironmentObservation,
        *,
        done: bool,
    ) -> EnvStepOutput:
        return {
            "observations": observation.content,
            "reward": 0.0,
            "done": done,
            "metadata": {
                "observation": observation.to_dict(),
                "session": self._require_session().snapshot(),
            },
        }


__all__ = ["AgentEnvironment", "Cleanup"]
