"""Select and preflight one ALE-Bench task, then use the native Workflow runner."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from alphaapollo.workflows.config import (
    ConfigError,
    compose_config_mapping,
    parse_run_config,
)
from alphaapollo.workflows.run import run
from examples.math.ale_bench.problem import ALE_BENCH_SOURCE_REVISION, load_catalog
from examples.math.ale_bench.unified_verifier import create_verifier
from examples.math.registry import register_math_verifiers

_PACKAGE = Path(__file__).resolve().parent
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_QUALIFICATION_EVIDENCE = "https://github.com/tmlr-group/AlphaApollo/issues/478"


def main(argv: Sequence[str] | None = None) -> int:
    """List the catalog or run exactly one explicit task; never launch a sweep."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=_PACKAGE / "config.yaml")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true", help="print task metadata as JSON")
    selection.add_argument(
        "--task-index", type=int, help="zero-based index in the selected catalog"
    )
    selection.add_argument("--task-id", help="exact official ALE-Bench task ID")
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--lite", action="store_true", help="use the official 10-task Lite catalog")
    parser.add_argument("--evaluation-split", choices=("public", "private"), default="public")
    parser.add_argument("--model", help="external solver model override")
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="validate source, data, toolkit, and official judge startup without scoring",
    )
    args = parser.parse_args(argv)
    selected_task_id: str | None = None
    verifier = None
    try:
        source = args.config.resolve()
        raw = compose_config_mapping(source)
        options = raw["verifiers"]["ale_bench_verifier"]["options"]["config"]
        upstream = _resource_path(args.upstream_root, options["upstream_root"])
        data_dir = _resource_path(args.data_dir, options["data_dir"])
        catalog_filename = "problem_ids_lite.txt" if args.lite else "problem_ids.txt"
        tasks = load_catalog(data_dir, catalog_filename=catalog_filename)
        rows = tuple(_task_row(index, task.metadata) for index, task in enumerate(tasks))
        if args.list:
            if args.preflight:
                raise ValueError("--preflight requires one selected task, not --list")
            print(json.dumps(rows, indent=2))
            return 0

        if args.task_index is not None:
            if not 0 <= args.task_index < len(tasks):
                raise ValueError(f"task index must be in [0, {len(tasks) - 1}]")
            task = tasks[args.task_index]
        else:
            task = next((item for item in tasks if item.input_id == args.task_id), None)
            if task is None:
                raise ValueError(f"task {args.task_id!r} is not in the selected {catalog_filename}")
        selected_task_id = task.input_id

        options.update(
            mode="official",
            upstream_root=str(upstream),
            data_dir=str(data_dir),
            evaluation_split=args.evaluation_split,
            lite_version=args.lite,
        )
        if args.model:
            raw["runtimes"]["solver"]["options"]["model"] = args.model
        if args.output_directory:
            raw["output"]["directory"] = str(args.output_directory.resolve())
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            output = (source.parent / raw["output"]["directory"]).resolve()
            raw["output"]["directory"] = str(output / f"{stamp}-{uuid4().hex[:8]}")
        config = parse_run_config(raw, base_dir=source.parent)
        if config.execution.samples != 1 or config.execution.limit is not None or config.scoring:
            raise ConfigError(
                "the task selector supports one native run, not repeated/scored recipes"
            )

        # Preflight precedes registry composition and therefore any solver call.
        verifier = create_verifier(options)
        preflight = getattr(verifier, "preflight", None)
        if not callable(preflight):
            raise RuntimeError("selected ALE-Bench Verifier has no preflight contract")
        ready = preflight(task.input_id)
        print(json.dumps({"task": rows[tasks.index(task)], "preflight": ready}, indent=2))
        close = getattr(verifier, "close", None)
        if callable(close):
            close()
        verifier = None
        if args.preflight:
            return 0

        register_math_verifiers()
        results = run(config, inputs=(task,))
        print(f"Native Workflow results: {config.output.directory}")
        return 0 if results and all(result.status == "completed" for result in results) else 1
    except (ConfigError, OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        context = (
            f" for task {selected_task_id!r} at pinned revision {ALE_BENCH_SOURCE_REVISION}"
            if selected_task_id is not None
            else ""
        )
        print(f"ALE-Bench setup/execution error{context}: {exc}", file=sys.stderr)
        return 2
    finally:
        if verifier is not None:
            close = getattr(verifier, "close", None)
            if callable(close):
                close()


def _task_row(index: int, metadata: object) -> dict[str, object]:
    if not isinstance(metadata, dict):
        metadata = dict(metadata)
    return {
        "task_index": index,
        "task_id": metadata["task_id"],
        "problem_type": metadata["problem_type"],
        "score_direction": metadata["score_direction"],
        "source_url": metadata["contest_url"],
        "verification": "official ALE-Bench v1.6.1 judge",
        "evidence": _QUALIFICATION_EVIDENCE,
    }


def _resource_path(override: Path | None, configured: object) -> Path:
    """Resolve CLI overrides from the shell and recipe paths from the repository."""

    if override is not None:
        return override.expanduser().resolve()
    if isinstance(configured, Path):
        path = configured.expanduser()
    elif isinstance(configured, str) and configured.strip():
        path = Path(configured).expanduser()
    else:
        raise ValueError("ALE-Bench resource paths must be non-empty strings or Paths")
    if not path.is_absolute():
        path = _REPOSITORY_ROOT / path
    return path.resolve()


if __name__ == "__main__":
    raise SystemExit(main())
