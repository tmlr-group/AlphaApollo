"""Admit deadline-aware native execution without detached timeout workers."""

from alphaapollo.common.execution.control import RunControl
from alphaapollo.workflows.config import RunConfig


def trial_control(config: RunConfig, timeout_s: float | None) -> RunControl | None:
    if timeout_s is None:
        return None
    control = RunControl(timeout_s=timeout_s)
    if config.verifiers or config.memory or config.scoring or config.grading:
        raise ValueError("bounded optimization requires native execution without evaluation hooks")
    if config.environment.type not in {
        "none",
        "text_only",
        "local_readonly",
        "local_python",
        "circle_packing",
    }:
        raise ValueError(f"environment {config.environment.type!r} has no deadline contract")
    for runtime in config.runtimes.values():
        backend = runtime.options.get("backend", {})
        if runtime.type != "alphaapollo" or backend.get("type") not in {
            "fake",
            "openai_compatible",
        }:
            raise ValueError("bounded optimization requires a deadline-aware native backend")
        if backend.get("options", {}).get("local_profile") is not None:
            raise ValueError("local-profile admission is not covered by the trial deadline")
    return control
