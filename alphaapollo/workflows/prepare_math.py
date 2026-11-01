"""Prepare public Math data and a native Workflow run recipe.

The data layer owns catalog loading, task selection, public assets and provenance.
This application owns Workflow configuration, iteration, private-final topology,
runtime workspaces and the generated run.yaml. It never runs a solver.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from alphaapollo.data_preprocess.math import prepare as math_data
from alphaapollo.workflows.config import compose_config_mapping, parse_run_config


def prepare(
    config_path,
    output,
    *,
    indices=None,
    official_ids=None,
    all_tasks=False,
    list_tasks=False,
    rounds=None,
):
    source = Path(config_path).resolve()
    raw = compose_config_mapping(source)
    if isinstance(raw["workflow"], str):
        raw["workflow"] = compose_config_mapping(source.parent / raw["workflow"])
    if rounds is not None:
        if type(rounds) is not int or rounds < 1:
            raise ValueError("rounds must be a positive integer")
        resource = next(iter(raw["verifiers"].values()))
        options = resource["options"]["config"]
        if options.get("mode", "official") != "iterative":
            raise ValueError("--rounds requires an iterative recipe")
        options["revision_budget"] = rounds - 1
        workflow = raw["workflow"]
        revisions = [edge for edge in workflow["transitions"] if edge["target"] == "revise"]
        if len(revisions) != 1:
            raise ValueError("iterative recipe must have one bounded edge to revise")
        revisions[0]["max_iterations"] = rounds - 1
        if rounds == 1:
            workflow["steps"] = [step for step in workflow["steps"] if step["id"] != "revise"]
            workflow["transitions"] = [
                edge
                for edge in workflow["transitions"]
                if "revise" not in (edge["source"], edge["target"])
            ]
    config = parse_run_config(raw, base_dir=source.parent)
    if len(config.verifiers) != 1:
        raise ValueError("Math recipe requires exactly one official verifier")
    resource = next(iter(raw["verifiers"].values()))
    name = resource["options"]["name"]
    if name not in {"math." + benchmark for benchmark in math_data.BENCHMARKS}:
        raise ValueError("recipe must select a packaged Math verifier")
    benchmark = name.removeprefix("math.")
    options = resource["options"]["config"]
    if options.get("private_final"):
        from alphaapollo.workflows._math.resources import validate_private_final

        validate_private_final(config.workflow, next(iter(config.verifiers)))
    for key in ("upstream_root", "data_dir", "generation_file"):
        if key in options:
            path = Path(options[key]).expanduser()
            options[key] = str((source.parent / path).resolve())
    catalog = math_data.load_catalog(benchmark, options)
    if list_tasks:
        return [{"task_id": i, "official_task_id": t.input_id} for i, t in enumerate(catalog)]
    selected = math_data.select_tasks(
        catalog, indices=indices, official_ids=official_ids, all_tasks=all_tasks
    )
    output = Path(output).resolve()
    data, keys, dataset_sha256 = math_data.write_dataset(
        benchmark, catalog, selected, output, options
    )
    try:
        raw["dataset"] = {
            "path": str(data),
            "format": "jsonl",
            "id_key": "id",
            "input_key": "problem",
            "metadata_keys": list(keys),
        }
        options["prepared_inputs"] = str(data)
        options["prepared_sha256"] = dataset_sha256
        raw.setdefault("execution", {})["limit"] = len(selected)
        raw["output"] = {"directory": str(output / "runs"), "format": "jsonl"}
        # Resolve any pre-existing runtime workspace relative to this preparation.
        for runtime in raw.get("runtimes", {}).values():
            if runtime["type"] == "external":
                runtime["options"]["workspace_root"] = str(output / "workspaces")
        parse_run_config(raw, base_dir=output)
        (output / "run.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    except BaseException:
        shutil.rmtree(output)
        raise
    return {"config": str(output / "run.yaml"), "tasks": len(selected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-ids", nargs="+", type=int)
    selection.add_argument("--official-task-ids", nargs="+")
    selection.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument("--rounds", type=int, help="Total proposals in an iterative recipe")
    args = parser.parse_args(argv)
    if not args.list_tasks and args.output is None:
        parser.error("--output is required when preparing data")
    try:
        result = prepare(
            args.config,
            args.output,
            indices=args.task_ids,
            official_ids=args.official_task_ids,
            all_tasks=args.all_tasks,
            list_tasks=args.list_tasks,
            rounds=args.rounds,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Math data preparation failed: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
