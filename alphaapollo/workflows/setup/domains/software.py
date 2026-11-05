"""Compose one software repair task with caller-owned workspace snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from alphacore.execution.workspace import WorkspaceSnapshotter

from alphaapollo.domains.software.workspace import WorkspaceResult, workspace_identity
from alphaapollo.records.workflow import WorkflowResult
from alphaapollo.workflows import WorkflowInput, WorkflowWorkspaceBinding, run_workflow
from alphaapollo.workflows.config import ConfigError, RunConfig


@dataclass(frozen=True, slots=True)
class SoftwareRunResult:
    workflows: tuple[WorkflowResult, ...]
    source_ref: str
    workspaces: tuple[WorkspaceResult, ...]


def repair_workspace(
    config: RunConfig,
    *,
    runtime: str,
    task_id: str,
    instruction: str,
    snapshotter: WorkspaceSnapshotter,
    source_ref: str,
    control=None,
    event_observer=None,
) -> SoftwareRunResult:
    """Run one ordinary repair step in isolated Runtime-owned workspaces.

    The caller supplies a Core snapshotter and source snapshot; a persistent
    snapshotter retains returned workspace bytes after Runtime cleanup. The
    configured external agent owns native tool authority and its sandbox. This
    function neither broadens that authority nor claims Core bridge coverage.
    Caller acceptance tests determine whether the resulting repair is correct.
    """
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    if not isinstance(snapshotter, WorkspaceSnapshotter):
        raise TypeError("snapshotter must be Core WorkspaceSnapshotter")
    identity = workspace_identity(source_ref)
    steps = config.workflow.steps
    roles = {role.id: role for role in config.workflow.roles}
    if len(steps) != 1 or steps[0].kind != "agent" or roles[steps[0].role].target != runtime:
        raise ConfigError("software repair requires one agent step targeting the selected runtime")
    snapshots = []
    lock = Lock()

    def prepare(_task, workspace):
        snapshotter.restore(workspace, source_ref)
        # The store is caller-supplied: do not treat its filename as evidence
        # that the loaded bytes match the declared immutable input.
        if snapshotter.snapshot(workspace) != source_ref:
            raise ValueError("restored workspace bytes do not match source_ref")

    def observe(task, workspace):
        result = WorkspaceResult(task.task_id, snapshotter.snapshot(workspace))
        with lock:
            snapshots.append(result)

    binding = WorkflowWorkspaceBinding(runtime, identity, prepare, observe)
    results = run_workflow(
        config,
        inputs=[WorkflowInput(task_id, instruction)],
        workspace_binding=binding,
        execution_control=control,
        event_observer=event_observer,
    )
    return SoftwareRunResult(
        tuple(results), source_ref, tuple(sorted(snapshots, key=lambda row: row.task_id))
    )
