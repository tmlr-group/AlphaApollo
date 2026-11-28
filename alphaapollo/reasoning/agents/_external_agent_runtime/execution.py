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

"""Per-task Environment/tool socket bridging, execution, and resource retirement."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from alphacore.generation.base import GenerationResponse, SamplingOptions

from alphaapollo.reasoning.agents._external_agent_runtime.contracts import (
    FINAL_RESPONSE_MODES,
    ExternalAgentSession,
    ExternalRunOutcome,
)
from alphaapollo.reasoning.agents._external_agent_runtime.projection import project_outcome
from alphaapollo.reasoning.agents._external_agent_runtime.session import (
    _external_initial_prompt,
    _PostTerminationStop,
    _run_external_session,
)
from alphaapollo.reasoning.agents._external_agent_runtime.transitions import (
    _environment_outcome,
    _has_unbound_generation,
)
from alphaapollo.reasoning.agents._external_environment import _ConfinedEnvironment
from alphaapollo.reasoning.agents.agent_runtime import AgentResult, AgentTask
from alphaapollo.reasoning.agents.environment_lifecycle import EnvironmentInitialization
from alphaapollo.reasoning.agents.evidence import (
    attach_partial_agent_evidence,
    partial_agent_evidence,
    partial_external_outcome,
)
from alphaapollo.records.trajectory.recorder import ensure_safe_environment_input
from alphaapollo.tool_execution.environments.base import EnvironmentTransition


def _notify_agent_exit(environment: Any, reason: str) -> None:
    """Tell an Environment with an ``agent_exited(reason)`` hook that the Agent run ended."""

    def notify(raw: Any) -> None:
        hook = getattr(raw, "agent_exited", None)
        if callable(hook):
            hook(reason)

    environment.submit(notify)


@dataclass(frozen=True, slots=True)
class _TaskExecutionConfig:
    """Immutable per-runtime settings needed to execute one external task."""

    agent: str
    model: str
    sampling: SamplingOptions
    environment_mode: str
    post_termination_grace_s: float
    candidate_file: str | None
    environment_factory: Callable[[AgentTask], Any] | None
    tool_bridge_factory: Callable[[Path], Any] | None
    workspace_prepare: Callable[[AgentTask, Path], None] | None
    workspace_observe: Callable[[AgentTask, Path], None] | None


@dataclass(slots=True)
class _TaskResources:
    """Mutable per-task handles populated incrementally so cleanup never leaks."""

    environment: Any = None
    environment_socket: Any = None
    tool_socket: Any = None
    environment_init: EnvironmentInitialization | None = None
    post_termination_stop: _PostTerminationStop | None = None
    socket_bridge: Any = None


def _prepare_session_prompt_from_environment(
    task: AgentTask,
    session_task: AgentTask,
    session: ExternalAgentSession,
    workspace: Path,
    environment_init: EnvironmentInitialization,
    *,
    environment_mode: str,
) -> AgentTask:
    """Project initial Environment observation and memory context into ``session_task``."""

    initial_observation = environment_init.observation
    if environment_mode in FINAL_RESPONSE_MODES and initial_observation not in (None, ""):
        if not isinstance(initial_observation, str):
            raise TypeError("External Environment init observation must be a string")
        ensure_safe_environment_input(initial_observation)
    if initial_observation not in (None, ""):
        return replace(
            session_task,
            prompt=_external_initial_prompt(
                session,
                initial_observation,
                prompt=session_task.prompt,
                workspace=workspace,
                memory_context=task.metadata.get("agent_memory_context"),
                environment_metadata=environment_init.metadata,
            ),
        )
    memory_context = task.metadata.get("agent_memory_context")
    if isinstance(memory_context, str) and memory_context.strip():
        memory_suffix = f"\n\n{memory_context}"
        if not session_task.prompt.endswith(memory_suffix):
            return replace(session_task, prompt=f"{session_task.prompt}{memory_suffix}")
    return session_task


def _open_task_environment(
    task: AgentTask,
    session_task: AgentTask,
    session: ExternalAgentSession,
    workspace: Path,
    resources: _TaskResources,
    *,
    config: _TaskExecutionConfig,
    environments: list[Any],
    environments_lock: threading.Lock,
) -> AgentTask:
    """Initialize a confined Environment and socket bridge (or final-response prompt)."""

    factory = config.environment_factory
    assert factory is not None
    # Built on its own thread: a simulator Environment binds its render context
    # to the thread that creates it, and the socket serves tool calls from a
    # different one.
    environment = _ConfinedEnvironment(lambda: factory(task))
    if environment.raw is None:
        environment.shutdown()
        raise TypeError("environment_factory must return an Environment")
    with environments_lock:
        if any(environment.raw is existing for existing in environments):
            environment.shutdown()
            raise TypeError("environment_factory must return a distinct Environment for each task")
        environments.append(environment.raw)
    resources.environment = environment

    environment_init = environment.initialize(task, seed=None)
    resources.environment_init = environment_init
    session_task = _prepare_session_prompt_from_environment(
        task,
        session_task,
        session,
        workspace,
        environment_init,
        environment_mode=config.environment_mode,
    )

    from alphaapollo.reasoning.agents.external.bridge import (
        environment_socket as socket_bridge,
    )

    resources.socket_bridge = socket_bridge
    if config.environment_mode == "tool_loop":
        post_termination_stop = _PostTerminationStop(config.post_termination_grace_s)
        resources.post_termination_stop = post_termination_stop
        resources.environment_socket = socket_bridge.RuntimeEnvironmentSocket(
            environment,
            workspace / socket_bridge.ENVIRONMENT_SOCKET_NAME,
            on_terminal=post_termination_stop.arm,
        )
        return session_task

    prompt = session_task.prompt
    memory_context = task.metadata.get("agent_memory_context")
    if isinstance(memory_context, str) and memory_context.strip() and memory_context not in prompt:
        prompt = f"{prompt}\n\n{memory_context}"
    # Empty session.system preserves the harness's native base instructions;
    # role instructions are explicit user context.
    return replace(
        session_task,
        system="",
        prompt="\n\n".join(part for part in (task.system, prompt) if part),
    )


def _finalize_environment_transitions(
    session_task: AgentTask,
    outcome: ExternalRunOutcome,
    resources: _TaskResources,
    *,
    environment_mode: str,
) -> tuple[ExternalRunOutcome, list[EnvironmentTransition], int]:
    """Close the Environment bridge and evaluate any unclosed final response."""

    environment = resources.environment
    environment_socket = resources.environment_socket
    socket_bridge = resources.socket_bridge
    if environment_mode == "tool_loop":
        outcome = _environment_outcome(outcome)
    transitions: list[EnvironmentTransition] = []
    rejected_post_termination_calls = 0
    if environment_socket is not None:
        environment_socket.close()
        if environment_socket.errors:
            raise environment_socket.errors[0]
        rejected_post_termination_calls = environment_socket.rejected_post_termination_calls
        transitions = list(environment_socket.transitions)
    live = not transitions or not transitions[-1].done
    reason = outcome.termination_reason
    completed = reason in {"final", "truncated"}
    if live and not completed:
        # Disable handoff before projecting any partial final generation.
        _notify_agent_exit(environment, reason)
    if live and (
        environment_mode in FINAL_RESPONSE_MODES
        or _has_unbound_generation(
            outcome.events,
            final_text=outcome.final_text,
            termination_reason=outcome.termination_reason,
        )
    ):
        response = GenerationResponse(
            request_id=f"{session_task.task_id}:final",
            content=outcome.final_text,
            group_id=session_task.task_id,
            sample_id=session_task.sample_id,
        )
        projector = getattr(environment, "project_response", None)
        action = projector(response) if callable(projector) else outcome.final_text
        transitions.append(socket_bridge.normalize_environment_transition(environment.step(action)))
    if completed and (not transitions or not transitions[-1].done):
        # An Environment may finish a still-live Episode itself once the Agent
        # has exited. Its own evidence records what it did; the Agent trajectory
        # is unchanged.
        _notify_agent_exit(environment, reason)
    return outcome, transitions, rejected_post_termination_calls


def _cleanup_task_resources(
    resources: _TaskResources,
    *,
    close_tool_socket: Callable[[Any], None],
    defer_environment_cleanup: Callable[..., Any],
    cleanup_blockers: list[Any],
    environments_lock: threading.Lock,
) -> list[BaseException]:
    """Close sockets and schedule/run Environment close, collecting cleanup failures."""

    cleanup_errors: list[BaseException] = []
    if resources.post_termination_stop is not None:
        resources.post_termination_stop.close()
    if resources.tool_socket is not None:
        try:
            close_tool_socket(resources.tool_socket)
        except BaseException as exc:  # noqa: BLE001 - preserve primary error
            cleanup_errors.append(exc)
    if resources.environment_socket is not None:
        try:
            resources.environment_socket.close()
        except BaseException as exc:  # noqa: BLE001 - preserve primary error
            cleanup_errors.append(exc)
    if resources.environment is not None:
        environment_close: Future[Any] | None = None
        try:
            if resources.environment_socket is None:
                resources.environment.close()
            else:
                environment_close = resources.environment_socket.run_after_stopped(
                    resources.environment.close
                )
                # A stopped bridge runs the callback synchronously. An
                # in-flight bridge owns the callback from here and will
                # close the Environment after its last call returns.
                if environment_close.done() and not resources.environment_socket.is_alive:
                    environment_close.result()
                else:
                    pending_env = defer_environment_cleanup(
                        resources.environment_socket, environment_close
                    )
                    with environments_lock:
                        cleanup_blockers.append(pending_env)
        except BaseException as exc:  # noqa: BLE001 - preserve primary error
            cleanup_errors.append(exc)
            if (
                resources.environment_socket is not None
                and environment_close is None
                and resources.environment_socket.is_alive
            ):
                pending_env = defer_environment_cleanup(
                    resources.environment_socket, environment=resources.environment
                )
                with environments_lock:
                    cleanup_blockers.append(pending_env)
    return cleanup_errors


def _finalize_task_result(
    task: AgentTask,
    session_task: AgentTask,
    outcome: ExternalRunOutcome,
    workspace: Path,
    resources: _TaskResources,
    *,
    config: _TaskExecutionConfig,
    runtime_seconds: float,
    transitions: list[EnvironmentTransition] | None,
    rejected_post_termination_calls: int,
    snapshot_candidate: Callable[..., AgentResult],
) -> AgentResult:
    """Project the completed outcome, snapshot any candidate file, and notify hooks."""

    result = project_outcome(
        session_task,
        outcome,
        agent=config.agent,
        model=config.model,
        sampling=config.sampling,
        environment_transitions=transitions,
        environment_init=resources.environment_init,
        environment_mode=config.environment_mode,
        rejected_post_termination_calls=rejected_post_termination_calls,
    )
    result = replace(
        result,
        metadata={**dict(result.metadata), "runtime_seconds": runtime_seconds},
    )
    try:
        if config.candidate_file is not None:
            result = snapshot_candidate(
                result,
                workspace,
                allow_reasoning_only=(
                    resources.environment is None
                    and config.agent == "pi"
                    and task.metadata.get("actor") == "solver"
                    and bool(task.metadata.get("workflow_input_id"))
                    and bool(task.metadata.get("workflow_step_id"))
                ),
            )
        if config.workspace_observe is not None:
            config.workspace_observe(task, workspace)
    except Exception as exc:
        # The invocation still fails; its completed turns travel with the error.
        attach_partial_agent_evidence(exc, task, result)
        raise
    return result


def _attach_rejected_outcome(
    error: BaseException, task: AgentTask, session_task: AgentTask, config: _TaskExecutionConfig
) -> None:
    """Project a harness outcome its session rejected, so its turns stay recorded."""

    outcome = partial_external_outcome(error)
    if not isinstance(outcome, ExternalRunOutcome) or partial_agent_evidence(error):
        return
    try:
        result = project_outcome(
            session_task,
            outcome,
            agent=config.agent,
            model=config.model,
            sampling=config.sampling,
            environment_mode=config.environment_mode,
        )
    except Exception:  # noqa: BLE001 - evidence recovery must not mask the original failure
        return
    attach_partial_agent_evidence(error, task, result)


def execute_task(
    task: AgentTask,
    workspace: Path,
    *,
    config: _TaskExecutionConfig,
    session_for_task: Callable[[AgentTask], tuple[ExternalAgentSession, bool]],
    sessions: list[ExternalAgentSession],
    session_lock: threading.Lock,
    environments: list[Any],
    cleanup_blockers: list[Any],
    environments_lock: threading.Lock,
    close_tool_socket: Callable[[Any], None],
    defer_environment_cleanup: Callable[..., Any],
    snapshot_candidate: Callable[..., AgentResult],
) -> AgentResult:
    """Execute one task end-to-end inside its prepared workspace."""

    session, retained_session = session_for_task(task)
    if not isinstance(session, ExternalAgentSession):
        raise TypeError("session_factory must return an ExternalAgentSession")
    if not retained_session:
        with session_lock:
            sessions.append(session)
    session_task = replace(task, task_payload={})
    resources = _TaskResources()
    rejected_post_termination_calls = 0
    execution_error: BaseException | None = None
    try:
        if config.workspace_prepare is not None:
            config.workspace_prepare(task, workspace)
        if config.environment_factory is not None:
            session_task = _open_task_environment(
                task,
                session_task,
                session,
                workspace,
                resources,
                config=config,
                environments=environments,
                environments_lock=environments_lock,
            )
        if config.tool_bridge_factory is not None:
            resources.tool_socket = config.tool_bridge_factory(workspace)
            with environments_lock:
                cleanup_blockers.append(resources.tool_socket)
        started = time.perf_counter()
        outcome = _run_external_session(
            session,
            session_task,
            workspace=workspace,
            cancel=(
                resources.post_termination_stop.event
                if resources.post_termination_stop is not None
                else None
            ),
        )
        runtime_seconds = time.perf_counter() - started
        # The process has returned; a grace timer is no longer useful and must
        # not fire while the bridge is closing or the outcome is being projected.
        if resources.post_termination_stop is not None:
            resources.post_termination_stop.close()
        if not isinstance(outcome, ExternalRunOutcome):
            raise TypeError(
                f"session for task {task.task_id!r} returned "
                f"{type(outcome).__name__}; expected ExternalRunOutcome"
            )
        if resources.tool_socket is not None:
            close_tool_socket(resources.tool_socket)
            if resources.tool_socket.errors:
                raise resources.tool_socket.errors[0]
        transitions: list[EnvironmentTransition] | None = None
        if resources.environment is not None:
            outcome, transitions, rejected_post_termination_calls = (
                _finalize_environment_transitions(
                    session_task,
                    outcome,
                    resources,
                    environment_mode=config.environment_mode,
                )
            )
        return _finalize_task_result(
            task,
            session_task,
            outcome,
            workspace,
            resources,
            config=config,
            runtime_seconds=runtime_seconds,
            transitions=transitions,
            rejected_post_termination_calls=rejected_post_termination_calls,
            snapshot_candidate=snapshot_candidate,
        )
    except BaseException as exc:
        execution_error = exc
        _attach_rejected_outcome(exc, task, session_task, config)
        raise
    finally:
        cleanup_errors = _cleanup_task_resources(
            resources,
            close_tool_socket=close_tool_socket,
            defer_environment_cleanup=defer_environment_cleanup,
            cleanup_blockers=cleanup_blockers,
            environments_lock=environments_lock,
        )
        if cleanup_errors and execution_error is None:
            raise cleanup_errors[0]
