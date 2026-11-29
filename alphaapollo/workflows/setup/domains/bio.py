"""Compose ordinary chemistry capabilities with the Workflow lifecycle."""

from __future__ import annotations

from alphaapollo.domains.bio.chemistry import ChemistryCatalog
from alphaapollo.domains.bio.execution import (
    CHEMISTRY_TOOLS,
    _ChemistryExecutor,
    chemistry_identity,
)
from alphaapollo.tool_execution.environments.default import DefaultEnvironment, ExecutorToolBridge
from alphaapollo.workflows import WorkflowEnvironmentBinding, WorkflowInput, run_workflow
from alphaapollo.workflows.setup.domains.admission import require_single_task


def run_chemistry(
    config,
    *,
    task_id: str,
    instruction: str,
    catalog: ChemistryCatalog,
    max_tool_calls: int = 2,
    control=None,
    event_observer=None,
):
    """Run one public chemistry task; no task labels, benchmark or grader are loaded."""
    require_single_task(config)
    identity = chemistry_identity(catalog, max_tool_calls=max_tool_calls)
    environment = DefaultEnvironment(
        tool_bridge=ExecutorToolBridge(
            _ChemistryExecutor(catalog),
            max_tool_calls=max_tool_calls,
            allowed_tool_ids=(spec.tool_id for spec in CHEMISTRY_TOOLS),
        )
    )
    binding = WorkflowEnvironmentBinding.for_environment(
        environment, tool_specs=CHEMISTRY_TOOLS, identity=identity
    )
    return run_workflow(
        config,
        inputs=[WorkflowInput(task_id, instruction)],
        environment_binding=binding,
        execution_control=control,
        event_observer=event_observer,
    )
