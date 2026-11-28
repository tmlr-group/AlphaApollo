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

"""PiSession and CodexViaPiSession lifecycle, continuation, and run orchestration."""

from __future__ import annotations

import json
import os
import secrets
import stat
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.reasoning.agents.evidence import attach_partial_external_outcome
from alphaapollo.reasoning.agents.external.agents._pi.config import AUDIT_ENV
from alphaapollo.reasoning.agents.external.agents._pi.failure import round_failure_detail
from alphaapollo.reasoning.agents.external.agents._pi.observation import stage_initial_observation
from alphaapollo.reasoning.agents.external.agents._pi.options import (
    build_pi_argv,
    build_run_env,
    validate_session_options,
)
from alphaapollo.reasoning.agents.external.agents._pi.postprocess import (
    apply_compaction_and_idle_metadata,
    apply_context_budget_metadata,
    apply_sampling_metadata,
    apply_turn_budget_metadata,
    attach_audit_metadata,
    attach_conversation_header_metadata,
    check_initial_content_startup_failure,
    create_audit_capture,
    verify_post_run_guards,
    write_audit_run_artifacts,
)
from alphaapollo.reasoning.agents.external.agents._pi.stream import parse_mode_json
from alphaapollo.reasoning.agents.external.cli import CliSettings, finalize_outcome, run_cli
from alphaapollo.reasoning.agents.external_agent_runtime import ExternalRunOutcome


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    run_id: str
    routing_id: str
    compaction: dict[str, Any]
    settings: CliSettings
    audit: Path | None
    initial_content_path: Path | None


class PiSession:
    """One headless Pi invocation per task step, optionally continuing its conversation."""

    # Constructor and composition share the defaults recorded in run identity.
    CONFIG_DEFAULTS = {"timeout_s": 600}

    def __init__(
        self,
        *,
        cli: str = "pi",
        model: str | None = None,
        provider: str | None = None,
        thinking: str | None = None,
        timeout_s: float | None = CONFIG_DEFAULTS["timeout_s"],
        tool_mode: str = "default",
        tools: Sequence[str] = (),
        mcp_servers: Mapping[str, Any] | None = None,
        isolate_discovery: bool = False,
        configured_default: bool = False,
        image_history_messages: int | None = None,
        image_history_slack: int | None = None,
        sampling: Mapping[str, Any] | None = None,
        context_limit: int | None = None,
        tokenize_timeout_s: float | None = None,
        compaction: Mapping[str, Any] | None = None,
        audit_directory: str | Path | None = None,
        experimental_public_lifecycle_continuation: bool = False,
        continuation: bool = False,
        conversation_header: bool = False,
        max_turns: int | None = None,
        continue_limit: int | None = None,
        extra_args: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        validated = validate_session_options(
            cli=cli,
            model=model,
            provider=provider,
            thinking=thinking,
            timeout_s=timeout_s,
            tool_mode=tool_mode,
            tools=tools,
            mcp_servers=mcp_servers,
            isolate_discovery=isolate_discovery,
            configured_default=configured_default,
            image_history_messages=image_history_messages,
            image_history_slack=image_history_slack,
            sampling=sampling,
            context_limit=context_limit,
            tokenize_timeout_s=tokenize_timeout_s,
            compaction=compaction,
            audit_directory=audit_directory,
            experimental_public_lifecycle_continuation=experimental_public_lifecycle_continuation,
            continuation=continuation,
            conversation_header=conversation_header,
            max_turns=max_turns,
            continue_limit=continue_limit,
            extra_args=extra_args,
            env=env,
            runner=runner,
        )
        self._conversation_header = conversation_header
        self._routing_id: str | None = None
        self._max_turns = max_turns
        self._continue_limit = continue_limit
        self._continuation = continuation
        self._conversation_directory: tempfile.TemporaryDirectory[str] | None = None
        self._conversation_context: tuple[Path, str] | None = None
        self._conversation_id: str | None = None
        self._conversation_failed = False
        self._sampling = validated.sampling
        self._context_limit = validated.context_limit
        # Pi compacts by its own settings file; a declared value is verified per run.
        self._compaction = validated.compaction
        self._tokenize_timeout_ms = validated.tokenize_timeout_ms
        self._audit_directory = validated.audit_directory
        self._public_lifecycle_enabled = experimental_public_lifecycle_continuation
        self._public_lifecycle_context: dict[str, Any] | None = None
        self._settings = validated.settings
        self._bridged = validated.bridged
        self._server_declaration = validated.server_declaration
        self._model = model
        self._provider = provider
        self._thinking = thinking
        self._isolate_discovery = isolate_discovery
        self._configured_default = configured_default
        self._image_history_messages = image_history_messages
        self._tool_mode = tool_mode
        self._tools = validated.tool_names
        self._closed = False
        self._initial_content_path: Path | None = None

    @property
    def supports_continuation(self) -> bool:
        return self._continuation

    def argv(self, task: AgentTask) -> list[str]:
        """Build the exact command line, exposed so tests can assert isolation."""
        needs_extension = bool(
            self._bridged
            or self._initial_content_path is not None
            or self._image_history_messages is not None
            or self._sampling
            or self._context_limit is not None
            or self._max_turns is not None
            or self._continue_limit is not None
            or self._audit_directory is not None
            or self._exact_system_prompt(task)
        )
        return build_pi_argv(
            cli=self._settings.cli,
            task=task,
            conversation_dir=(
                None if self._conversation_directory is None else self._conversation_directory.name
            ),
            conversation_path=(
                None if self._conversation_directory is None else self._conversation_path()
            ),
            isolate_discovery=self._isolate_discovery,
            provider=self._provider,
            model=self._model,
            thinking=self._thinking,
            tool_mode=self._tool_mode,
            tools=self._tools,
            needs_extension=needs_extension,
            extra_args=self._settings.extra_args,
        )

    def _exact_system_prompt(self, task: AgentTask) -> bool:
        return bool(
            task.system and self._isolate_discovery and self._tool_mode in ("none", "no_builtin")
        )

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        if self._closed:
            raise RuntimeError("PiSession is closed")
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask")
        if not self._continuation:
            return self._run_once(task, workspace=workspace, cancel=cancel)
        if self._conversation_failed:
            raise RuntimeError("cannot resume a failed Pi conversation")

        resolved_workspace = workspace.resolve()
        resumed = self._conversation_id is not None
        outcome: ExternalRunOutcome | None = None
        try:
            if resumed:
                if self._conversation_context != (resolved_workspace, task.system):
                    raise RuntimeError(
                        "Pi continuation requires the original workspace and system prompt"
                    )
                if self._saved_conversation_id(resolved_workspace) != self._conversation_id:
                    raise RuntimeError("saved Pi conversation identity changed")
            else:
                self._conversation_directory = tempfile.TemporaryDirectory(
                    prefix="alphaapollo-pi-conversation-"
                )
                self._conversation_context = (resolved_workspace, task.system)
            outcome = self._run_once(task, workspace=workspace, cancel=cancel)
            if outcome.termination_reason not in {"final", "truncated"}:
                raise RuntimeError(
                    f"Pi conversation round failed ({outcome.termination_reason}, "
                    f"run {outcome.provider_metadata['pi_run_id']})"
                    f"{round_failure_detail(outcome.provider_metadata)}"
                )
            identity = self._saved_conversation_id(resolved_workspace)
            if outcome.provider_metadata.get("session_id") != identity or (
                resumed and identity != self._conversation_id
            ):
                raise RuntimeError("Pi returned a different conversation than expected")
            self._conversation_id = identity
            return replace(
                outcome,
                provider_metadata={
                    **outcome.provider_metadata,
                    "conversation_continued": resumed,
                },
            )
        except BaseException as exc:
            self._conversation_failed = True
            if outcome is not None:
                # No partial result is returned, but the turns Pi completed
                # remain evidence of the failed round.
                attach_partial_external_outcome(exc, outcome)
            raise

    def _conversation_path(self) -> Path:
        assert self._conversation_directory is not None
        return Path(self._conversation_directory.name) / "conversation.jsonl"

    def _saved_conversation_id(self, workspace: Path) -> str:
        path = self._conversation_path()
        try:
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(descriptor, encoding="utf-8") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                    raise ValueError("conversation file is not regular")
                header = json.loads(stream.readline(64 * 1024))
        except (OSError, ValueError) as exc:
            raise RuntimeError("Pi continuation requires an intact saved conversation") from exc
        if (
            not isinstance(header, dict)
            or header.get("type") != "session"
            or header.get("cwd") != str(workspace)
            or not isinstance(header.get("id"), str)
            or not header["id"]
        ):
            raise RuntimeError("saved Pi conversation header does not match the workspace")
        return header["id"]

    def _prepare_run(self, task: AgentTask, workspace: Path) -> _PreparedRun:
        # A session object can run several tasks. Bind routing to this CLI
        # invocation, keeping one ID through its provider retries/compaction.
        run_id = secrets.token_hex(16)
        routing_id = run_id
        if self._continuation:
            # Rounds of one continued conversation resend the same prefix: keep
            # their routing ID so they reach the replica that already cached it.
            routing_id = self._routing_id = self._routing_id or run_id
        lifecycle = None
        if self._public_lifecycle_enabled:
            lifecycle = self._public_lifecycle_context
            self._public_lifecycle_context = None
        initial_content_path = self._initial_content_path
        run_env, compaction = build_run_env(
            base_env=self._settings.env,
            run_id=run_id,
            routing_id=routing_id,
            conversation_header=self._conversation_header,
            declared_compaction=self._compaction,
            max_turns=self._max_turns,
            continue_limit=self._continue_limit,
            public_lifecycle_enabled=self._public_lifecycle_enabled,
            public_lifecycle_context=lifecycle,
            exact_system_prompt=task.system if self._exact_system_prompt(task) else None,
            initial_content_path=initial_content_path,
            workspace=workspace,
            server_declaration=self._server_declaration,
        )
        audit = None
        if self._audit_directory is not None:
            audit = create_audit_capture(self._audit_directory, task, run_id)
            run_env[AUDIT_ENV] = str(audit / "events.jsonl")
        return _PreparedRun(
            run_id=run_id,
            routing_id=routing_id,
            compaction=compaction,
            settings=replace(self._settings, env=run_env),
            audit=audit,
            initial_content_path=initial_content_path,
        )

    def _run_once(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None,
    ) -> ExternalRunOutcome:
        prepared = self._prepare_run(task, workspace)
        try:
            run = run_cli(
                self.argv(task),
                prompt=task.prompt,
                workspace=workspace,
                settings=prepared.settings,
                cancel=cancel,
            )
        except BaseException:
            if prepared.initial_content_path is not None:
                prepared.initial_content_path.unlink(missing_ok=True)
                self._initial_content_path = None
            raise

        if prepared.audit is not None:
            write_audit_run_artifacts(prepared.audit, run)
        consumed_initial_content: bool | None = None
        if prepared.initial_content_path is not None:
            consumed_initial_content = not os.path.lexists(prepared.initial_content_path)
            prepared.initial_content_path.unlink(missing_ok=True)
            self._initial_content_path = None
        check_initial_content_startup_failure(consumed_initial_content, run)

        outcome = parse_mode_json(run.stdout)
        outcome = replace(
            outcome,
            provider_metadata={**outcome.provider_metadata, "pi_run_id": prepared.run_id},
        )
        if self._conversation_header:
            outcome = attach_conversation_header_metadata(outcome, run.stderr, prepared.routing_id)
        if prepared.audit is not None:
            outcome = attach_audit_metadata(outcome, prepared.audit, run)
        outcome = apply_context_budget_metadata(
            outcome,
            stderr=run.stderr,
            run=run,
            context_limit=self._context_limit,
            compaction=self._compaction,
            tokenize_timeout_ms=self._tokenize_timeout_ms,
            audit_enabled=self._audit_directory is not None,
        )
        outcome = apply_compaction_and_idle_metadata(
            outcome, stderr=run.stderr, run=run, compaction=prepared.compaction
        )
        if self._sampling:
            outcome = apply_sampling_metadata(
                outcome, stderr=run.stderr, run=run, sampling=self._sampling
            )
        outcome = verify_post_run_guards(
            outcome,
            stderr=run.stderr,
            configured_default=self._configured_default,
            initial_content_path=prepared.initial_content_path,
            consumed_initial_content=consumed_initial_content,
        )
        # Parsed tool events have already replaced inline pixels with bounded
        # placeholders. Do not retain the original JSONL-sized image copies
        # through outcome finalization.
        run = replace(run, stdout="")
        finalized = finalize_outcome(outcome, run, timeout_s=self._settings.timeout_s)
        return apply_turn_budget_metadata(
            finalized, stderr=run.stderr, run=run, max_turns=self._max_turns
        )

    def prepare_initial_observation(
        self,
        observation: Any,
        *,
        prompt: str,
        workspace: Path,
        environment_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Stage rich Environment input for the extension's first-turn hook."""

        if self._closed:
            raise RuntimeError("PiSession is closed")
        if self._initial_content_path is not None:
            raise RuntimeError("PiSession already has a pending initial observation")
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        if not isinstance(workspace, Path):
            raise TypeError("workspace must be a Path")

        initial_prompt, sidecar_path, lifecycle_context = stage_initial_observation(
            observation,
            prompt=prompt,
            workspace=workspace,
            bridged=self._bridged,
            tool_mode=self._tool_mode,
            public_lifecycle_enabled=self._public_lifecycle_enabled,
            environment_metadata=environment_metadata,
        )
        if lifecycle_context is not None:
            self._public_lifecycle_context = lifecycle_context
        self._initial_content_path = sidecar_path
        return initial_prompt

    def close(self) -> None:
        if self._initial_content_path is not None:
            self._initial_content_path.unlink(missing_ok=True)
            self._initial_content_path = None
        if self._conversation_directory is not None:
            self._conversation_directory.cleanup()
            self._conversation_directory = None
        self._closed = True


class CodexViaPiSession(PiSession):
    """Run an OpenAI Codex provider through pi's exclusive tool loop.

    Native ``codex exec`` still exposes Codex-owned execution tools.  pi can
    select the same ``openai-codex`` provider while ``--no-builtin-tools``
    leaves only the AlphaApollo extension visible, so Environment-backed runs
    use this explicit adapter instead of claiming the native CLI is bounded.
    """

    def __init__(self, *, provider: str = "openai-codex", **options: Any) -> None:
        if provider != "openai-codex":
            raise ValueError("CodexViaPiSession provider is fixed to 'openai-codex'")
        super().__init__(provider=provider, **options)

    def run(
        self,
        task: AgentTask,
        *,
        workspace: Path,
        cancel: threading.Event | None = None,
    ) -> ExternalRunOutcome:
        outcome = super().run(task, workspace=workspace, cancel=cancel)
        return ExternalRunOutcome(
            final_text=outcome.final_text,
            events=outcome.events,
            termination_reason=outcome.termination_reason,
            usage=outcome.usage,
            provider_metadata={
                **outcome.provider_metadata,
                "agent": "codex_via_pi",
                "runner": "pi",
            },
        )
