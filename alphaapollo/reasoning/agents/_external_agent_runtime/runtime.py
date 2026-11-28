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

"""ExternalAgentRuntime batch orchestration and lifecycle management."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from alphacore.generation.base import GenerationResponse, SamplingOptions

from alphaapollo.reasoning.agents._external_agent_runtime.auxiliary import (
    run_auxiliary_generation,
)
from alphaapollo.reasoning.agents._external_agent_runtime.cleanup import (
    _close_all,
    _DeferredCleanupTracker,
    _PendingEnvironmentCleanup,
)
from alphaapollo.reasoning.agents._external_agent_runtime.contracts import ExternalAgentSession
from alphaapollo.reasoning.agents._external_agent_runtime.execution import (
    _TaskExecutionConfig,
    execute_task,
)
from alphaapollo.reasoning.agents._external_agent_runtime.validation import (
    validate_batch_tasks,
    validate_runtime_init_args,
)
from alphaapollo.reasoning.agents._external_agent_runtime.workspace import (
    _workflow_workspace_identity,
    allocate_workspace_base,
    prepare_ephemeral_workspaces,
    snapshot_candidate_file,
    workflow_workspace_path,
)
from alphaapollo.reasoning.agents.agent_runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.tool_execution.control import shutdown_pool_on_interrupt


class ExternalAgentRuntime(AgentRuntime):
    """Run tasks through isolated or explicitly continued external sessions.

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
        candidate_file: str | None = None,
        reuse_workspace: bool = False,
        reuse_session: bool = False,
        concurrency: int = 1,
        environment_factory: Callable[[AgentTask], Any] | None = None,
        tool_bridge_factory: Callable[[Path], Any] | None = None,
        environment_mode: str = "tool_loop",
        temperature: float = 1.0,
        max_tokens: int = 4096,
        top_p: float = 1.0,
        post_termination_grace_s: float = 30.0,
        workspace_prepare: Callable[[AgentTask, Path], None] | None = None,
        workspace_observe: Callable[[AgentTask, Path], None] | None = None,
    ) -> None:
        validate_runtime_init_args(
            session_factory=session_factory,
            agent=agent,
            model=model,
            keep_workspaces=keep_workspaces,
            candidate_file=candidate_file,
            reuse_workspace=reuse_workspace,
            reuse_session=reuse_session,
            concurrency=concurrency,
            environment_factory=environment_factory,
            tool_bridge_factory=tool_bridge_factory,
            environment_mode=environment_mode,
            post_termination_grace_s=post_termination_grace_s,
            workspace_prepare=workspace_prepare,
            workspace_observe=workspace_observe,
        )
        self._candidate_file = candidate_file
        self._session_factory = session_factory
        self._agent = agent
        self._model = model
        self._workspace_root = Path(workspace_root) if workspace_root is not None else None
        self._keep_workspaces = keep_workspaces
        self._reuse_workspace = reuse_workspace
        self._reuse_session = reuse_session
        self._concurrency = concurrency
        self._environment_factory = environment_factory
        self._tool_bridge_factory = tool_bridge_factory
        self._environment_mode = environment_mode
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
        self._session_lock = threading.Lock()
        self._reused_root: Path | None = None
        self._cleanup_reused_root: Callable[[], None] | None = None
        self._reused_workspaces: set[Path] = set()
        self._active_reused_workspaces: set[Path] = set()
        self._reused_sessions: dict[tuple[str, str, int], ExternalAgentSession] = {}
        self._cleanup = _DeferredCleanupTracker()

    def configure_workspace_hooks(
        self,
        *,
        prepare: Callable[[AgentTask, Path], None] | None,
        observe: Callable[[AgentTask, Path], None] | None,
    ) -> None:
        """Bind one composition-owned per-task workspace lifecycle before execution."""

        if self._closed:
            raise RuntimeError("ExternalAgentRuntime is closed")
        if self._workspace_prepare is not None or self._workspace_observe is not None:
            raise RuntimeError("workspace hooks are already configured")
        if prepare is not None and not callable(prepare):
            raise TypeError("prepare must be callable when provided")
        if observe is not None and not callable(observe):
            raise TypeError("observe must be callable when provided")
        self._workspace_prepare = prepare
        self._workspace_observe = observe

    def run_batch(self, tasks: Sequence[AgentTask]) -> list[AgentResult]:
        if self._closed:
            raise RuntimeError("ExternalAgentRuntime is closed")
        pending_errors = self._retry_tool_cleanup()
        if pending_errors:
            raise pending_errors[0]
        materialized = validate_batch_tasks(
            tasks,
            model=self._model,
            environment_factory=self._environment_factory,
            environment_mode=self._environment_mode,
        )
        if not materialized:
            return []

        workspaces, cleanup_workspaces = self._prepare_workspaces(materialized)
        sessions: list[ExternalAgentSession] = []
        environments: list[Any] = []
        cleanup_blockers: list[Any] = []
        environments_lock = threading.Lock()
        primary_error: BaseException | None = None
        config = _TaskExecutionConfig(
            agent=self._agent,
            model=self._model,
            sampling=self._sampling,
            environment_mode=self._environment_mode,
            post_termination_grace_s=self._post_termination_grace_s,
            candidate_file=self._candidate_file,
            environment_factory=self._environment_factory,
            tool_bridge_factory=self._tool_bridge_factory,
            workspace_prepare=self._workspace_prepare,
            workspace_observe=self._workspace_observe,
        )
        try:
            for workspace in workspaces:
                workspace.mkdir(mode=0o700, parents=True, exist_ok=True)

            def execute(index: int) -> AgentResult:
                return execute_task(
                    materialized[index],
                    workspaces[index],
                    config=config,
                    session_for_task=self._session_for_task,
                    sessions=sessions,
                    session_lock=self._session_lock,
                    environments=environments,
                    cleanup_blockers=cleanup_blockers,
                    environments_lock=environments_lock,
                    close_tool_socket=self._close_tool_socket,
                    defer_environment_cleanup=self._defer_environment_cleanup,
                    snapshot_candidate=self._snapshot_candidate,
                )

            if self._concurrency == 1:
                return [execute(index) for index in range(len(materialized))]
            with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
                try:
                    return list(pool.map(execute, range(len(materialized))))
                except (KeyboardInterrupt, SystemExit):
                    # Signals reach only this thread; stop the agents on the workers too.
                    shutdown_pool_on_interrupt(pool)
                    raise
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            errors = _close_all(sessions)
            self._cleanup_workspace_after_tools(cleanup_blockers, cleanup_workspaces)
            # A cleanup failure must never mask the failure that caused it.
            if errors and primary_error is None:
                raise errors[0]

    def _snapshot_candidate(
        self, result: AgentResult, workspace: Path, *, allow_reasoning_only: bool = False
    ) -> AgentResult:
        assert self._candidate_file is not None
        return snapshot_candidate_file(
            result,
            workspace,
            candidate_file=self._candidate_file,
            allow_reasoning_only=allow_reasoning_only,
        )

    def generate_auxiliary(
        self,
        *,
        request_id: str,
        system: str,
        prompt: str,
        response_format: Mapping[str, Any] | None = None,
    ) -> GenerationResponse:
        """Run controller planning through the same harness without a candidate episode.

        Native base instructions remain in force. Structured output is requested
        in user context and validated locally; no provider decoding guarantee is
        implied. Auxiliary workspaces never reuse a candidate branch or its hooks.
        """

        if self._closed:
            raise RuntimeError("ExternalAgentRuntime is closed")
        pending_errors = self._retry_tool_cleanup()
        if pending_errors:
            raise pending_errors[0]
        return run_auxiliary_generation(
            agent=self._agent,
            model=self._model,
            request_id=request_id,
            system=system,
            prompt=prompt,
            response_format=response_format,
            keep_workspaces=self._keep_workspaces,
            session_factory=self._session_factory,
            tool_bridge_factory=self._tool_bridge_factory,
            workspace_base=self._workspace_base,
            close_tool_socket=self._close_tool_socket,
            cleanup_workspace_after_tools=self._cleanup_workspace_after_tools,
        )

    def close(self) -> None:
        errors = self._retry_tool_cleanup()
        if errors:
            # A live tool may still read its workspace. Keep reusable paths and
            # their root callback owned until a later close can release them.
            raise errors[0]
        with self._workspace_lock:
            if self._closed:
                return
            if self._active_reused_workspaces:
                raise RuntimeError("cannot close ExternalAgentRuntime while a batch is active")
            self._closed = True
            if self._reuse_workspace and not self._keep_workspaces:
                for workspace in self._reused_workspaces:
                    shutil.rmtree(workspace, ignore_errors=True)
                if self._cleanup_reused_root is not None:
                    self._cleanup_reused_root()
            self._reused_workspaces.clear()
            self._active_reused_workspaces.clear()
            self._reused_root = None
            self._cleanup_reused_root = None
        with self._session_lock:
            sessions = tuple(self._reused_sessions.values())
            self._reused_sessions.clear()
        errors.extend(_close_all(sessions))
        if errors:
            raise errors[0]

    def _close_tool_socket(self, owner: Any) -> None:
        self._cleanup.close_tool_socket(owner)

    def _defer_environment_cleanup(
        self,
        environment_socket: Any,
        close_future: Future[Any] | None = None,
        *,
        environment: Any = None,
    ) -> _PendingEnvironmentCleanup:
        return self._cleanup.defer_environment_cleanup(
            environment_socket,
            close_future,
            environment=environment,
        )

    def _cleanup_workspace_after_tools(
        self, owners: Sequence[Any], cleanup: Callable[[], None]
    ) -> None:
        self._cleanup.cleanup_workspace_after_tools(owners, cleanup)

    def _retry_tool_cleanup(self) -> list[BaseException]:
        return self._cleanup.retry_tool_cleanup()

    def terminate(self, reason: str = "workflow_shutdown") -> None:
        del reason
        self.close()

    def _session_for_task(
        self,
        task: AgentTask,
    ) -> tuple[ExternalAgentSession, bool]:
        """Return one fresh session or the conversation owned by this branch."""

        if not self._reuse_session:
            return self._session_factory(), False
        identity = _workflow_workspace_identity(task)
        with self._session_lock:
            existing = self._reused_sessions.get(identity)
            if existing is not None:
                return existing, True
            session = self._session_factory()
            if not isinstance(session, ExternalAgentSession):
                raise TypeError("session_factory must return an ExternalAgentSession")
            if getattr(session, "supports_continuation", False) is not True:
                try:
                    session.close()
                finally:
                    raise TypeError(
                        "reuse_session requires an external session with verified "
                        "conversation continuation support"
                    )
            self._reused_sessions[identity] = session
            return session, True

    def _workspace_base(self) -> tuple[Path, Callable[[], None]]:
        return allocate_workspace_base(self._workspace_root)

    def _prepare_workspaces(
        self,
        tasks: Sequence[AgentTask],
    ) -> tuple[list[Path], Callable[[], None]]:
        if not self._reuse_workspace:
            return prepare_ephemeral_workspaces(
                tasks,
                base_factory=self._workspace_base,
                keep_workspaces=self._keep_workspaces,
            )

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
