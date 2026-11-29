"""Admission for one ordinary domain task; execution stays in Workflow."""

from alphaapollo.workflows.config import ConfigError, RunConfig


def require_single_task(config: RunConfig) -> None:
    if not isinstance(config, RunConfig):
        raise TypeError("config must be RunConfig")
    if (
        len(config.workflow.steps) != 1
        or config.workflow.steps[0].kind != "agent"
        or config.workflow.transitions
        or config.workflow.ensemble is not None
        or config.execution.samples != 1
        or config.execution.concurrency != 1
        or config.memory is not None
        or config.scoring is not None
        or config.grading is not None
        or config.dataset.task_payload_path is not None
    ):
        raise ConfigError("domain task requires one ordinary agent step without private evaluation")
