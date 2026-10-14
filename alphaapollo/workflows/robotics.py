# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Public Robotics planning API and single-run/ensemble execution routing.

Run composition and persistence live in :mod:`alphaapollo.workflows._robotics.run`.
The public entry validates the recipe before selecting either execution route.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from alphaapollo.workflows._robotics import run as run_module
from alphaapollo.workflows._robotics.config import (
    RoboticsRunConfig,
    load_robotics_run_config,
    parse_robotics_run_config,
)
from alphaapollo.workflows._robotics.config import coerce_robotics_config as coerce_config
from alphaapollo.workflows._robotics.records import EpisodeReadback, RoboticsRecord, read_episode
from alphaapollo.workflows._robotics.report import build_report_from_directory
from alphaapollo.workflows._robotics.resources import (
    compose_robotics_evaluation_resources,
    validate_composition_config,
)
from alphaapollo.workflows._robotics.run import (
    build_robotics_episode_plan as build_robotics_episode_plan,
)
from alphaapollo.workflows.records import WorkflowInput

__all__ = [
    "RoboticsRunConfig",
    "RoboticsRecord",
    "build_report_from_directory",
    "compose_robotics_evaluation_resources",
    "load_robotics_run_config",
    "parse_robotics_run_config",
    "main",
    "EpisodeReadback",
    "read_episode",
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
        from alphaapollo.workflows._robotics.ensemble import run_robotics_ensemble

        return run_robotics_ensemble(normalized, inputs=inputs, workdir=workdir, resume=resume)
    return run_module._run_robotics_evaluation_replica(
        normalized, inputs=inputs, workdir=workdir, resume=resume
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run Robotics or reconstruct its report without entering the general runner."""
    import argparse
    import asyncio
    import sys

    from alphaapollo.workflows._robotics.config import parse_robotics_run_config
    from alphaapollo.workflows._robotics.report import every_run_failed
    from alphaapollo.workflows.config import ConfigError, _apply_override, compose_config_mapping
    from alphaapollo.workflows.data import InputDataError

    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["report"]:
        from alphaapollo.workflows._robotics.report import main as report_main

        return report_main(arguments[1:])
    parser = argparse.ArgumentParser(
        prog="python -m alphaapollo.workflows.robotics", allow_abbrev=False
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--workdir")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="A.B=VALUE")
    try:
        args = parser.parse_args(arguments)
    except SystemExit as exc:
        return int(exc.code)
    try:
        source = Path(args.config).resolve()
        raw = compose_config_mapping(source)
        for override in args.overrides:
            _apply_override(raw, override)
        config = parse_robotics_run_config(raw, base_dir=source.parent)
        report = run_robotics_evaluation(
            config, workdir=args.workdir, resume=config.execution.resume and not args.no_resume
        )
    except (ConfigError, InputDataError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("robotics cancelled", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"robotics failed: {exc}", file=sys.stderr)
        return 1
    if report.get("type") == "robotics_ensemble" and report.get("status") in {
        "NO_SELECTION",
        "PARTIAL_SELECTION",
    }:
        print(
            f"{len(report['abstentions'])} scheduled Episode(s) have no eligible candidates; "
            "valid replica results are preserved; see abstentions in the ensemble report",
            file=sys.stderr,
        )
        return 1
    if every_run_failed(report):
        print(
            "robotics run has no complete validated measurement; inspect its report and evidence",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
