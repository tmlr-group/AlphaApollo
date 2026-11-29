"""Strict configuration-driven Reasoning workflow orchestration.

The package entry point is :mod:`alphaapollo.workflows.main`. Importing this
module exposes only immutable configuration and execution contracts; it does
not construct backends, Environments, or other runtime resources."""

from importlib import import_module

__all__ = [
    "CONFIG_VERSION",
    "ConfigError",
    "DatasetConfig",
    "ExecutionConfig",
    "EnsembleConfig",
    "OutputConfig",
    "ResourceConfig",
    "RoleConfig",
    "RunConfig",
    "ScoringConfig",
    "StepConfig",
    "StepResult",
    "TransitionConfig",
    "Workflow",
    "WorkflowEnvironmentBinding",
    "WorkflowGenerationBinding",
    "WorkflowWorkspaceBinding",
    "WorkflowConfig",
    "WorkflowPlan",
    "WorkflowExecutionError",
    "WorkflowExecutor",
    "WorkflowInput",
    "WorkflowResult",
    "load_run_config",
    "load_workflow_config",
    "run_workflow",
]

_EXPORTS = {
    "CONFIG_VERSION": "alphaapollo.workflows.config",
    "ConfigError": "alphaapollo.workflows.config",
    "DatasetConfig": "alphaapollo.workflows.config",
    "EnsembleConfig": "alphaapollo.workflows.config",
    "ExecutionConfig": "alphaapollo.workflows.config",
    "OutputConfig": "alphaapollo.workflows.config",
    "ResourceConfig": "alphaapollo.workflows.config",
    "RoleConfig": "alphaapollo.workflows.config",
    "RunConfig": "alphaapollo.workflows.config",
    "ScoringConfig": "alphaapollo.workflows.config",
    "StepConfig": "alphaapollo.workflows.config",
    "TransitionConfig": "alphaapollo.workflows.config",
    "WorkflowConfig": "alphaapollo.workflows.config",
    "load_run_config": "alphaapollo.workflows.config",
    "load_workflow_config": "alphaapollo.workflows.config",
    "WorkflowEnvironmentBinding": "alphaapollo.workflows.environment_binding",
    "WorkflowGenerationBinding": "alphaapollo.workflows.generation_binding",
    "WorkflowExecutionError": "alphaapollo.workflows.executor",
    "WorkflowExecutor": "alphaapollo.workflows.executor",
    "WorkflowPlan": "alphaapollo.workflows.plans",
    "StepResult": "alphaapollo.records.workflow",
    "Workflow": "alphaapollo.workflows.plans",
    "WorkflowInput": "alphaapollo.records.workflow",
    "WorkflowResult": "alphaapollo.records.workflow",
    "run_workflow": "alphaapollo.workflows.run",
    "WorkflowWorkspaceBinding": "alphaapollo.workflows.workspace_binding",
}


def __getattr__(name: str):
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module), "WorkflowPlan" if name == "Workflow" else name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
