# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compose the optional episode workspace through existing Environment routes."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.tool_execution.environments.base import EnvironmentSession
from alphaapollo.tool_execution.environments.default.bridge import (
    ExecutorToolBridge,
    RoutedToolBridge,
    ToolBridge,
)
from alphaapollo.tool_execution.tools import ToolCatalog

if TYPE_CHECKING:
    from alphaapollo.domains.robotics.environment._harness_journal import HarnessJournal
    from alphaapollo.tool_execution.tools.readonly_podman import PodmanReadOnlyWorkspaceExecutor


@dataclass(slots=True)
class WorkspaceRuntime:
    """Own one episode's optional workspace, journal, and pending observation."""

    _executor: PodmanReadOnlyWorkspaceExecutor | None
    _evidence_key: str
    _journal: HarnessJournal | None
    _archive_dir: str | None
    compaction_guide: str | None
    _observation: Any = None

    def claim_for_setup(
        self, owner_id: str, *, has_owned_resources: Callable[[], bool] | None = None
    ) -> AbstractContextManager[None]:
        """Reserve ownership while the environment binds its loader and relay."""

        if self._executor is None:
            return nullcontext()
        if has_owned_resources is None:
            return self._executor.claim_environment_for_setup(owner_id)
        return self._executor.claim_environment_for_setup(
            owner_id, has_owned_resources=has_owned_resources
        )

    def prepare(self, session: EnvironmentSession, *, timeout_s: float | None) -> None:
        if self._executor is None:
            return
        # Container setup may take longer than one robot tool call on a loaded host.
        setup_s = getattr(self._executor, "setup_timeout_s", None)
        if setup_s is not None and timeout_s is not None:
            timeout_s = max(timeout_s, setup_s)
        self._executor.prepare(session.execution_context(timeout_s=timeout_s))

    def call_timeout_s(self, tool_id: str) -> float | None:
        own_limit = getattr(self._executor, "call_timeout_s", None)
        return own_limit(tool_id) if callable(own_limit) else None

    def close(self) -> None:
        if self._executor is not None:
            self._executor.close()

    @property
    def execution_evidence(self) -> dict[str, Any]:
        """Keep the caller's workspace spelling and journal completeness in one snapshot."""

        if self._executor is None:
            return {}
        evidence = self._executor.execution_evidence
        if self._journal is not None:
            evidence["harness_errors"] = self._journal.errors
            evidence["harness_complete"] = not evidence["harness_errors"]
        return {self._evidence_key: evidence}

    @property
    def close_evidence(self) -> dict[str, Any]:
        # CLOSED events historically contain only the executor snapshot.
        if self._executor is None:
            return {}
        return {self._evidence_key: self._executor.execution_evidence}

    @property
    def records_compaction_summary(self) -> bool:
        return self._journal is not None

    def record_compaction_summary(self, summary: str) -> bool:
        return self._journal.summary(summary) if self._journal is not None else False

    def start_recording(
        self,
        *,
        instruction: str,
        payload: Mapping[str, Any],
        observation: Any,
        context: Mapping[str, Any] | None,
    ) -> dict[str, str] | None:
        if self._journal is None:
            return None
        self._journal.start(
            instruction=instruction, payload=payload, observation=observation, context=context
        )
        return self._journal.take_image_pointer()

    def observe(self, observation: Any) -> None:
        self._observation = observation

    def record_turn(self, evidence: Mapping[str, Any], transition: Any) -> dict[str, str] | None:
        if self._journal is None:
            return None
        self._journal.turn(evidence, transition, self._observation)
        self._observation = None
        return self._journal.take_image_pointer()

    def image_blocks(self, request: Any) -> tuple[Mapping[str, Any], ...] | None:
        return self._journal.image_blocks(request) if self._journal is not None else None

    def finish_recording(self, execution_id: str) -> None:
        if self._journal is None:
            return
        if self._archive_dir is not None:
            # Archive before the workspace container and its files are removed.
            self._journal.export(Path(self._archive_dir) / execution_id)
        self._journal.report_incomplete()


def build_workspace(
    bridge: ToolBridge,
    catalog: ToolCatalog,
    *,
    readonly_workspace: PodmanReadOnlyWorkspaceExecutor | None,
    workspace: PodmanReadOnlyWorkspaceExecutor | None,
    archive_dir: str | None,
    image_pointers: bool,
    compaction_guide: str | None,
    load_artifact: Callable[[Any], bytes] | None,
    image_frame: str,
) -> tuple[WorkspaceRuntime, ToolBridge, ToolCatalog]:
    """Build routes and journal while the caller still owns the workspace."""

    if readonly_workspace is not None and workspace is not None:
        raise ValueError("supply only one episode workspace")
    evidence_key = "workspace" if workspace is not None else "readonly_workspace"
    executor = readonly_workspace if workspace is None else workspace
    if executor is not None:
        bridge, catalog = workspace_routes(bridge, catalog, executor)
    journal = None
    if callable(getattr(workspace, "append", None)):
        from alphaapollo.domains.robotics.environment._harness_journal import HarnessJournal

        journal = HarnessJournal(
            workspace,
            load_artifact=load_artifact,
            image_frame=image_frame,
            image_pointers=image_pointers,
        )
    if image_pointers and journal is None:
        raise ValueError("workspace_image_pointers requires an episode workspace")
    if compaction_guide is not None and journal is None:
        raise ValueError("workspace_compaction_guide requires an episode workspace")
    return (
        WorkspaceRuntime(executor, evidence_key, journal, archive_dir, compaction_guide),
        bridge,
        catalog,
    )


class _WorkspaceBridge(ExecutorToolBridge):
    def dispatch(self, action, context):
        result = super().dispatch(action, context)
        if result.record is not None:
            evidence = self._executor.execution_evidence
            evidence["calls"] = evidence["calls"][-1:]
            record = result.record.model_copy(update={"sandbox": evidence})
            return replace(result, record=record)
        return result


class _WorkspaceRoutes(RoutedToolBridge):
    """Also retain lifecycle ownership when the native catalog is empty."""

    def __init__(self, *args, unrouted=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._unrouted = unrouted

    @property
    def closed(self):
        return super().closed and self._unrouted is None

    def close(self):
        errors = []
        try:
            super().close()
        except BaseException as error:
            errors.append(error)
        if self._unrouted is not None:
            try:
                close = getattr(self._unrouted, "close", None)
                if callable(close):
                    close()
            except BaseException as error:
                errors.append(error)
            else:
                self._unrouted = None
        if errors:
            raise errors[0]


def workspace_routes(
    bridge: ToolBridge,
    catalog: ToolCatalog,
    workspace: PodmanReadOnlyWorkspaceExecutor,
) -> tuple[ToolBridge, ToolCatalog]:
    from alphaapollo.tool_execution.tools.readonly_podman import PodmanReadOnlyWorkspaceExecutor

    if not isinstance(workspace, PodmanReadOnlyWorkspaceExecutor):
        raise TypeError("workspace requires a rootless Podman workspace executor")
    native = catalog.list_specs(include_internal=True)
    readonly = workspace.catalog.list_specs()
    if {spec.tool_id for spec in native} & {spec.tool_id for spec in readonly}:
        raise ValueError("workspace tool ids collide with the supplied robotics catalog")
    combined = ToolCatalog((*native, *readonly))
    workspace_bridge = _WorkspaceBridge(
        workspace, allowed_tool_ids=tuple(spec.tool_id for spec in readonly)
    )
    routed = _WorkspaceRoutes(
        {
            **{spec.tool_id: bridge for spec in native},
            **{spec.tool_id: workspace_bridge for spec in readonly},
        },
        catalog=combined,
        unrouted=bridge if not native else None,
    )
    return routed, combined
