"""The math domain selects existing exact-program approval, not another agent loop."""

from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.setup.domains.admission import require_single_task


def solve_math(config, *, task_id: str, problem: str, control, event_observer=None):
    """Run one ordinary task using the configured immutable local Python image.

    The caller's control must provide the existing exact-program proposal and
    receipt protocol. This function cannot grant arbitrary generated programs.
    Mathematical correctness is determined by caller acceptance checks.
    """
    require_single_task(config)
    if config.environment.type != "local_python":
        raise ConfigError("solve_math requires the explicit local_python environment")
    if not callable(getattr(control, "propose", None)) or not callable(
        getattr(control, "receipt", None)
    ):
        raise TypeError("solve_math requires exact-program approval and receipt control")
    return run_workflow(
        config,
        inputs=[WorkflowInput(task_id, problem)],
        execution_control=control,
        event_observer=event_observer,
    )
