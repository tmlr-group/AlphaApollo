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

import copy
import logging
import math
from collections.abc import Callable
from typing import Any

from alphaapollo.common.environment.base import Env, EnvStepOutput
from alphaapollo.common.environment.events import (
    EnvironmentCapture,
    EnvironmentCaptureKind,
    EnvironmentEventKind,
    EnvironmentEventSink,
    NullEnvironmentEventSink,
    ensure_safe_environment_input,
    sanitize_capture_value,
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
from alphaapollo.common.environment.workspace import WorkspaceLease, WorkspaceProvider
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
        execution_mode: str = "default",
        config_snapshot: dict[str, Any] | None = None,
        workspace_provider: WorkspaceProvider | None = None,
    ) -> None:
        if max_steps is not None and (
            isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer when provided")
        if tool_timeout_s is not None and (
            isinstance(tool_timeout_s, bool)
            or not isinstance(tool_timeout_s, (int, float))
            or not math.isfinite(tool_timeout_s)
            or tool_timeout_s <= 0
        ):
            raise ValueError("tool_timeout_s must be finite and positive when provided")
        if not isinstance(execution_mode, str) or not execution_mode.strip():
            raise ValueError("execution_mode must be non-empty")
        if config_snapshot is not None and not isinstance(config_snapshot, dict):
            raise TypeError("config_snapshot must be a dict when provided")
        safe_config_snapshot = copy.deepcopy(config_snapshot or {})
        ensure_safe_environment_input({"environment_config": safe_config_snapshot})
        self._tool_bridge = tool_bridge
        self._events = event_sink or NullEnvironmentEventSink()
        self._max_steps = max_steps
        self._tool_timeout_s = tool_timeout_s
        self._cleanup = cleanup
        self._execution_mode = execution_mode
        self._config_snapshot = safe_config_snapshot
        self._workspace_provider = workspace_provider
        self._workspace_lease: WorkspaceLease | None = None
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
        round_index: int = 0,
        initial_observation: str = "",
        workspace_snapshot_ref: str | None = None,
        episode_context: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if self._session is not None or self._closed_without_session:
            raise EnvironmentLifecycleError(
                f"init requires created state, got {self.state.value}"
            )
        if not isinstance(initial_observation, str):
            raise TypeError("initial_observation must be a string")
        if episode_context is not None and not isinstance(episode_context, dict):
            raise TypeError("episode_context must be a dict when provided")
        combined_context = dict(episode_context or {})
        if self._config_snapshot:
            if "environment_config" in combined_context:
                raise ValueError(
                    "episode_context.environment_config is reserved for the "
                    "factory-owned config snapshot"
                )
            combined_context["environment_config"] = self._config_snapshot
        input_content = {
            "role": "environment",
            "content": initial_observation,
            "episode_context": combined_context,
        }
        ensure_safe_environment_input(
            {
                "model_input": input_content,
                "workspace_snapshot_ref": workspace_snapshot_ref,
            }
        )
        if workspace_snapshot_ref is None and self._workspace_provider is not None:
            lease = self._workspace_provider.acquire(
                session_id=session_id,
                actor=actor,
                branch_id=branch_id,
            )
            if not isinstance(lease, WorkspaceLease):
                raise TypeError("workspace provider must return WorkspaceLease")
            try:
                ensure_safe_environment_input({"workspace_snapshot_ref": lease.ref})
            except Exception:
                lease.close()
                raise
            self._workspace_lease = lease
            workspace_snapshot_ref = lease.ref
        initial_capture = EnvironmentCapture(
            kind=EnvironmentCaptureKind.MODEL_INPUT,
            content=input_content,
        )
        try:
            session = EnvironmentSession(
                session_id=session_id,
                actor=actor,
                branch_id=branch_id,
                round_index=round_index,
                workspace_snapshot_ref=workspace_snapshot_ref,
                execution_mode=self._execution_mode,
            )
            session.activate()
            self._session = session
            self._emit(
                EnvironmentEventKind.INITIALIZED,
                {
                    "has_initial_observation": bool(initial_observation),
                    "workspace_snapshot_ref": workspace_snapshot_ref,
                },
                capture=initial_capture,
            )
        except Exception:
            self._session = None
            if self._workspace_lease is not None:
                self._workspace_lease.close()
                self._workspace_lease = None
            raise
        return initial_observation, {"session": session.snapshot()}

    def reset(self, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        """Configuration-oriented alias for the frozen Common ``init`` contract."""
        return self.init(**kwargs)

    def step(self, action: Any) -> EnvStepOutput:
        session = self._require_session()
        session.require_active()
        session.advance()
        self._emit(
            EnvironmentEventKind.ACTION_RECEIVED,
            {"action_type": type(action).__name__},
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.MODEL_OUTPUT,
                content=_capture_model_action(action),
            ),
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
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.FINAL_OUTPUT,
                    content={
                        "role": "assistant",
                        "content": observation.content,
                    },
                ),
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
        if self._workspace_lease is not None:
            try:
                self._workspace_lease.close()
            except Exception as exc:
                message = f"{type(exc).__name__}: workspace cleanup failed"
                session.cleanup_errors.append(message)
                logger.exception(
                    "workspace cleanup failed for session %s", session.session_id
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

    def _emit(
        self,
        kind: EnvironmentEventKind,
        payload: dict[str, Any],
        *,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        self._events.emit(kind, self._require_session(), payload, capture)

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
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.TOOL_REQUEST,
                    content={
                        "call_id": result.request.call_id,
                        "tool_id": result.request.tool_id,
                        "arguments": result.request.arguments,
                        "source": result.request.source,
                    },
                ),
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
                capture=EnvironmentCapture(
                    kind=EnvironmentCaptureKind.TOOL_ERROR,
                    content={
                        "call_id": result.error.call_id,
                        "tool_id": result.error.tool_id,
                        "stage": result.error.stage,
                        "code": result.error.code,
                        "message": result.error.message,
                        "attempted": False,
                    },
                ),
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
        if result.attempted:
            self._events.emit(
                EnvironmentEventKind.EXECUTION_ATTEMPTED,
                session,
                {
                    "call_id": result.request.call_id if result.request else None,
                    "tool_id": result.request.tool_id if result.request else None,
                    "attempted": True,
                },
            )
        capture_kind = (
            EnvironmentCaptureKind.TOOL_RESPONSE
            if result.response is not None
            else EnvironmentCaptureKind.TOOL_ERROR
        )
        if result.response is not None:
            capture_content: dict[str, Any] = {
                "call_id": result.response.call_id,
                "tool_id": result.response.tool_id,
                "stdout": result.response.stdout,
                "stderr": result.response.stderr,
                "exit_code": result.response.exit_code,
                "artifacts": [
                    ref.model_dump(mode="json") for ref in result.response.artifacts
                ],
                "attempted": True,
            }
        else:
            assert isinstance(result.error, ToolExecutionError)
            capture_content = {
                "call_id": result.request.call_id if result.request else None,
                "tool_id": result.request.tool_id if result.request else None,
                "stage": result.error.stage,
                "code": result.error.code,
                "message": result.error.message,
                "attempted": result.attempted,
            }
        self._events.emit(
            EnvironmentEventKind.EXECUTION_COMPLETED,
            session,
            payload,
            EnvironmentCapture(
                kind=capture_kind,
                content=capture_content,
                artifact_refs=(
                    result.response.artifacts
                    if result.response is not None
                    else ()
                ),
            ),
        )

    def _emit_observation(self, observation: EnvironmentObservation) -> None:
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
                "contamination_flags": list(observation.contamination_flags),
            },
            capture=EnvironmentCapture(
                kind=EnvironmentCaptureKind.ENVIRONMENT_OBSERVATION,
                content=observation.to_dict(),
                contamination_flags=observation.contamination_flags,
            ),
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
        sanitized_payload, contamination_flags, _ = sanitize_capture_value(
            result.observation_payload()
        )
        if not isinstance(sanitized_payload, dict):
            raise TypeError("sanitized tool observation payload must remain an object")
        if contamination_flags:
            sanitized_payload["contamination_flags"] = list(contamination_flags)
        return EnvironmentObservation(
            kind=(
                "tool_response"
                if result.response is not None and result.response.exit_code == 0
                else "tool_error"
            ),
            content=ToolBridgeResult.format_observation(sanitized_payload),
            call_id=call_id,
            tool_id=tool_id,
            attempted=result.attempted,
            exit_code=result.response.exit_code if result.response else None,
            error_stage=error_stage,
            error_code=error_code,
            contamination_flags=contamination_flags,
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


def _capture_model_action(action: Any) -> dict[str, Any]:
    if isinstance(action, str):
        return {"role": "assistant", "content": action}
    if isinstance(action, dict):
        return {"role": "assistant", "provider_response": action}
    model_dump = getattr(action, "model_dump", None)
    if callable(model_dump):
        try:
            dumped = model_dump()
        except (TypeError, ValueError):
            dumped = None
        if isinstance(dumped, dict):
            return {"role": "assistant", "provider_response": dumped}
    return {
        "role": "assistant",
        "capture_omitted": "unsupported_action_type",
        "action_type": type(action).__name__,
    }


__all__ = ["AgentEnvironment", "Cleanup"]
