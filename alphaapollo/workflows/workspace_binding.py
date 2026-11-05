"""Explicit ordinary workspace hooks for the existing external-agent Runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.agent_runtime import AgentTask
from alphaapollo.records.values import _freeze_json_mapping, _thaw_json
from alphaapollo.workflows.config import ConfigError, RunConfig

WorkspaceHook = Callable[[AgentTask, Path], None]
IDENTITY_OPTION = "workspace_binding_identity"


@dataclass(frozen=True, slots=True)
class WorkflowWorkspaceBinding:
    """Prepare and inspect one selected external Runtime's ordinary workspaces.

    Runtime owns its workspace/session lifetime, including cleanup if a hook
    raises. Hooks own any resources they acquire outside that workspace. Observe
    runs after a completed result, before workspace cleanup; it is not a finally
    hook or a promise of cancelled-process output. Identity is caller attribution.
    """

    runtime: str
    identity: Mapping[str, Any]
    prepare: WorkspaceHook
    observe: WorkspaceHook | None = None

    def __post_init__(self):
        if not isinstance(self.runtime, str) or not self.runtime.strip():
            raise ValueError("workspace binding requires a runtime name")
        if not isinstance(self.identity, Mapping) or not self.identity:
            raise TypeError("workspace binding identity must be a nonempty JSON mapping")
        if not callable(self.prepare) or (self.observe is not None and not callable(self.observe)):
            raise TypeError("workspace prepare/observe hooks must be callable")
        object.__setattr__(
            self, "identity", _freeze_json_mapping(self.identity, "workspace identity")
        )

    def attach(self, runtime, execution_control=None):
        def prepare(task, workspace):
            if not isinstance(task, AgentTask) or task.task_payload:
                raise ConfigError("workspace binding requires an ordinary AgentTask")
            if execution_control is not None:
                execution_control.check()
            self.prepare(task, workspace)

        runtime.configure_workspace_hooks(prepare=prepare, observe=self.observe)


def validate_workspace_binding(config: RunConfig, binding: WorkflowWorkspaceBinding | None):
    declared = {
        name: resource.options[IDENTITY_OPTION]
        for name, resource in config.runtimes.items()
        if IDENTITY_OPTION in resource.options
    }
    if binding is None:
        if declared:
            raise ConfigError("workspace_binding_identity requires WorkflowWorkspaceBinding")
        return
    if not isinstance(binding, WorkflowWorkspaceBinding):
        raise ConfigError("workspace_binding must be WorkflowWorkspaceBinding")
    if set(declared) != {binding.runtime}:
        raise ConfigError("workspace binding must match exactly one declared runtime identity")
    if _thaw_json(declared[binding.runtime]) != _thaw_json(binding.identity):
        raise ConfigError("workspace binding identity does not match its declaration")
    if config.runtimes[binding.runtime].type != "external":
        raise ConfigError("workspace binding requires an external-agent runtime")
    roles = {role.id: role for role in config.workflow.roles}
    if not any(
        step.kind == "agent" and roles[step.role].target == binding.runtime
        for step in config.workflow.steps
    ):
        raise ConfigError("workspace binding runtime must be used by an agent step")
    if config.environment.type != "none":
        raise ConfigError("workspace binding requires environment.type='none'")
    if config.memory is not None:
        raise ConfigError("workspace binding cannot replace memory-managed workspaces")
    if config.scoring is not None or config.grading is not None:
        raise ConfigError("workspace binding does not accept scoring or grading")
    if config.dataset.task_payload_path is not None:
        raise ConfigError("workspace binding does not accept private task_payload")
