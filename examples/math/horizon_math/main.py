"""Select one HorizonMath task, preflight it, then use the native Workflow runner."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alphaapollo.workflows.config import ConfigError, compose_config_mapping, parse_run_config
from alphaapollo.workflows.run import run
from examples.math.horizon_math.problem import UPSTREAM_REVISION, load_tasks
from examples.math.horizon_math.qualification import load_qualification
from examples.math.horizon_math.verifier import HorizonMathEvaluationError, create_verifier
from examples.math.registry import register_math_verifiers

_PACKAGE = Path(__file__).resolve().parent


def main(argv: Sequence[str] | None = None) -> int:
    """List the audit or run exactly one explicit task; never launch a catalog sweep."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_PACKAGE / "config.yaml")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--list", action="store_true", help="print the qualification index as JSON"
    )
    selection.add_argument("--task-index", type=int, help="zero-based pinned catalog index, 0–135")
    selection.add_argument("--task-id", help="exact official string ID")
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--python-executable", help="Python in the official evaluator environment")
    parser.add_argument(
        "--sage-command", help="explicit SageMath command; never read from SAGE_CMD"
    )
    parser.add_argument("--model", help="external solver model override")
    parser.add_argument(
        "--output-directory", type=Path, help="output root; each run creates a unique child"
    )
    parser.add_argument(
        "--preflight", action="store_true", help="check setup without calling a solver"
    )
    parser.add_argument(
        "--allow-unsafe-host-execution",
        action="store_true",
        help="acknowledge candidate execution risk; use only inside an external disposable sandbox",
    )
    args = parser.parse_args(argv)
    selected_task_id = None
    try:
        source = args.config.resolve()
        raw = compose_config_mapping(source)
        options = raw["verifiers"]["horizon_math_verifier"]["options"]["config"]
        upstream = (args.upstream_root or Path(options["upstream_root"])).resolve()
        rows = load_qualification(upstream)
        if args.list:
            if args.preflight:
                raise ValueError("--preflight requires one selected task, not --list")
            print(json.dumps(rows, indent=2))
            return 0

        tasks = load_tasks(upstream)
        if args.task_index is not None:
            if not 0 <= args.task_index < len(tasks):
                raise ValueError(f"task index must be in [0, {len(tasks) - 1}]")
            task = tasks[args.task_index]
        else:
            task = next((task for task in tasks if task.input_id == args.task_id), None)
            if task is None:
                raise ValueError(f"unknown HorizonMath task ID: {args.task_id!r}")
        selected_task_id = task.input_id

        options["upstream_root"] = str(upstream)
        raw["dataset"]["path"] = str(upstream / "data" / "problems_full.json")
        if args.python_executable:
            options["python_executable"] = args.python_executable
        if args.sage_command:
            options["sage_command"] = args.sage_command
        if args.allow_unsafe_host_execution:
            options["allow_unsafe_host_execution"] = True
        if args.model:
            runtime_options = raw["runtimes"]["solver"]["options"]
            runtime_options["model"] = args.model
            runtime_options.setdefault("session", {})["model"] = args.model
        if args.output_directory:
            output_root = args.output_directory.resolve()
        else:
            output_root = (source.parent / raw["output"]["directory"]).resolve()
        # Both caller-supplied and configured roots contain independent native runs.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        raw["output"]["directory"] = str(output_root / f"{stamp}-{uuid4().hex}")
        config = parse_run_config(raw, base_dir=source.parent)
        if config.execution.samples != 1 or config.execution.limit is not None or config.scoring:
            raise ConfigError(
                "the task selector supports one native run, not repeated/scored recipes"
            )

        # This happens before run() composes any external solver runtime.
        verifier = create_verifier(options)
        verifier.preflight(task.input_id)
        row = next(row for row in rows if row["task_id"] == task.input_id)
        print(json.dumps({"task": row, "preflight": "passed"}))
        if args.preflight:
            return 0
        register_math_verifiers()
        # Reserve only the new leaf; never claim or clean another run's directory.
        config.output.directory.mkdir(parents=True, exist_ok=False)
        try:
            results = run(config, inputs=(task,))
        finally:
            if not any(config.output.directory.iterdir()):
                config.output.directory.rmdir()
        print(f"Native Workflow results: {config.output.directory}")
        return 0 if results and all(result.status == "completed" for result in results) else 1
    except (ConfigError, HorizonMathEvaluationError, OSError, ValueError, KeyError) as exc:
        context = (
            f" for task {selected_task_id!r} at pinned revision {UPSTREAM_REVISION}"
            if selected_task_id is not None
            else ""
        )
        print(f"HorizonMath setup/execution error{context}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
