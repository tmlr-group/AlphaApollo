# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Compose the optional episode workspace through existing Environment routes."""

from dataclasses import replace

from alphaapollo.tool_execution.environments.default.bridge import (
    ExecutorToolBridge,
    RoutedToolBridge,
)
from alphaapollo.tool_execution.tools import ToolCatalog
from alphaapollo.tool_execution.tools.readonly_podman import PodmanReadOnlyWorkspaceExecutor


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


def workspace_routes(bridge, catalog, workspace, owner_id):
    if not isinstance(workspace, PodmanReadOnlyWorkspaceExecutor):
        raise TypeError("workspace requires a rootless Podman workspace executor")
    native = catalog.list_specs(include_internal=True)
    readonly = workspace.catalog.list_specs()
    if {spec.tool_id for spec in native} & {spec.tool_id for spec in readonly}:
        raise ValueError("workspace tool ids collide with the supplied robotics catalog")
    combined = ToolCatalog((*native, *readonly))
    workspace.claim_environment(owner_id)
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
