# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Public Robotics planning API and single-run/ensemble execution routing.

Run composition and persistence live in :mod:`alphaapollo.workflows.setup.robotics.run`.
The public entry validates the recipe before selecting either execution route.
"""

from __future__ import annotations

import signal
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.setup.robotics import run as run_module
from alphaapollo.workflows.setup.robotics.config import (
    RoboticsRunConfig,
    load_robotics_run_config,
    parse_robotics_run_config,
)
from alphaapollo.workflows.setup.robotics.config import coerce_robotics_config as coerce_config
from alphaapollo.workflows.setup.robotics.export import (
    export_robotics_bundle as export_robotics_bundle,
)
from alphaapollo.workflows.setup.robotics.records import (
    EpisodeReadback,
    RoboticsRecord,
    read_episode,
    read_robotics_episode_plan,
)
from alphaapollo.workflows.setup.robotics.report import build_report_from_directory
from alphaapollo.workflows.setup.robotics.report import every_run_failed as robotics_report_failed
from alphaapollo.workflows.setup.robotics.report import (
    format_report_markdown as format_robotics_report,
)
from alphaapollo.workflows.setup.robotics.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from alphaapollo.workflows.setup.robotics.run import (
    build_robotics_episode_plan as build_robotics_episode_plan,
)

__all__ = [
    "RoboticsRunConfig",
    "RoboticsRecord",
    "build_report_from_directory",
    "export_robotics_bundle",
    "format_robotics_report",
    "robotics_report_failed",
    "load_configured_robotics",
    "compose_robotics_evaluation_resources",
    "load_robotics_run_config",
    "parse_robotics_run_config",
    "main",
    "EpisodeReadback",
    "read_episode",
    "read_robotics_episode_plan",
    "build_robotics_episode_plan",
    "run_robotics_evaluation",
]


def run_robotics_evaluation(
    config: RoboticsRunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
    workdir: str | Path | None = None,
    resume: bool | None = None,
) -> dict[str, Any]:
    """Compose one manifest-bound run and call the Reasoning evaluator."""

    normalized = coerce_config(config)

    validate_composition_config(normalized)
    if normalized.workflow is not None and normalized.workflow.ensemble is not None:
        from alphaapollo.workflows.setup.robotics.ensemble import run_robotics_ensemble

        return run_robotics_ensemble(normalized, inputs=inputs, workdir=workdir, resume=resume)
    return run_module._run_robotics_evaluation_replica(
        normalized, inputs=inputs, workdir=workdir, resume=resume
    )


def load_configured_robotics(
    path: str | Path, *, overrides: Sequence[str] = ()
) -> RoboticsRunConfig:
    """Bind recipe-relative resources and explicit overrides for one Robotics run."""
    from alphaapollo.workflows.config import compose_config_mapping

    source = Path(path).resolve()
    raw = compose_config_mapping(source, overrides)
    return parse_robotics_run_config(raw, base_dir=source.parent)


@contextmanager
def _unwind_on_sigterm() -> Iterator[None]:
    """Turn SIGTERM into stack unwinding so the run's owned services are released.

    Python's default SIGTERM action ends the process without running ``finally``
    blocks. A serial run's simulator worker, policy server, Pi process and episode
    container live in their own process groups, so ``kill <pid>`` (or a scheduler's
    timeout) would otherwise leave them running.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGTERM)

    def interrupt(signum: int, _frame: object) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def main(argv: Sequence[str] | None = None) -> int:
    """Forward the legacy command to its Core application owner."""
    from alphacore_cli.robotics import main as command

    with _unwind_on_sigterm():
        return command(argv)


if __name__ == "__main__":
    raise SystemExit(main())
