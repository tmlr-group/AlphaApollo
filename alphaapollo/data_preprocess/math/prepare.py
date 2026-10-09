"""Prepare selected official Math tasks for the canonical Workflow CLI.

This command writes public JSONL and a native RunConfig. It never runs a solver,
implements repetition, or creates a second evaluation configuration schema.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

from alphaapollo.workflows.config import _jsonable, compose_config_mapping, parse_run_config

BENCHMARKS = ("ale_bench", "horizon_math", "algotune")


def load_catalog(benchmark, options):
    if benchmark == "ale_bench":
        from alphaapollo.data_preprocess.math.ale_bench import load_catalog as load

        return load(
            Path(options["data_dir"]),
            catalog_filename="problem_ids_lite.txt"
            if options.get("lite_version", False)
            else "problem_ids.txt",
        )
    if benchmark == "horizon_math":
        from alphaapollo.data_preprocess.math.horizon_math.problem import load_tasks
        from alphaapollo.data_preprocess.math.horizon_math.qualification import load_qualification

        root = Path(options["upstream_root"])
        tasks = load_tasks(root)
        qualification = load_qualification(root)
        if tuple(row["task_id"] for row in qualification) != tuple(t.input_id for t in tasks):
            raise ValueError("HorizonMath qualification differs from catalog order")
        return tasks
    if benchmark == "algotune":
        from alphaapollo.data_preprocess.math.algotune import load_tasks

        return load_tasks(Path(options["upstream_root"]))
    raise ValueError(f"unknown Math benchmark {benchmark!r}")


def select_tasks(catalog, *, indices=None, official_ids=None, all_tasks=False):
    if sum((indices is not None, official_ids is not None, all_tasks)) != 1:
        raise ValueError("select exactly one of task indices, official IDs, or all tasks")
    identifiers = [t.input_id for t in catalog]
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("official catalog must contain unique task IDs")
    if all_tasks:
        return tuple(range(len(catalog)))
    if official_ids is not None:
        if any(value not in identifiers for value in official_ids):
            raise ValueError("unknown official task ID")
        indices = [identifiers.index(value) for value in official_ids]
    if not indices or len(set(indices)) != len(indices):
        raise ValueError("task selection must be nonempty and contain no duplicates")
    if any(type(i) is not int or i < 0 or i >= len(catalog) for i in indices):
        raise ValueError("task index outside zero-based official catalog")
    return tuple(indices)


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
    if name not in {"math." + benchmark for benchmark in BENCHMARKS}:
        raise ValueError("recipe must select a packaged Math verifier")
    benchmark = name.removeprefix("math.")
    options = resource["options"]["config"]
    if options.get("private_final"):
        from alphaapollo.reasoning.verification.math.native import validate_private_final

        validate_private_final(config.workflow, next(iter(config.verifiers)))
    for key in ("upstream_root", "data_dir", "generation_file"):
        if key in options:
            path = Path(options[key]).expanduser()
            options[key] = str((source.parent / path).resolve())
    catalog = load_catalog(benchmark, options)
    if list_tasks:
        return [{"task_id": i, "official_task_id": t.input_id} for i, t in enumerate(catalog)]
    selected = select_tasks(
        catalog, indices=indices, official_ids=official_ids, all_tasks=all_tasks
    )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        rows = []
        for i in selected:
            task = catalog[i]
            metadata = _jsonable(task.metadata)
            # Persist only public image files; never copy the official task zip.
            public_dir = metadata.get("public_asset_directory")
            if public_dir:
                from alphaapollo.data_preprocess.math.ale_bench import (
                    load_task,
                    release_public_asset_directory,
                )

                materialized = load_task(
                    Path(options["data_dir"]), task.input_id, _materialize_public_assets=True
                )
                public_dir = materialized.metadata["public_asset_directory"]
                destination = output / "public-assets" / task.input_id
                try:
                    shutil.copytree(public_dir, destination)
                finally:
                    release_public_asset_directory(public_dir)
                metadata["public_asset_directory"] = str(destination)
            rows.append({"id": task.input_id, "problem": task.problem, **metadata})
        keys = sorted(set().union(*(set(row) - {"id", "problem"} for row in rows)))
        for row in rows:
            for key in keys:
                row.setdefault(key, None)
        data = output / "tasks.jsonl"
        data.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        manifest = {
            "version": 1,
            "benchmark": benchmark,
            "catalog": [
                {"task_id": i, "official_task_id": t.input_id} for i, t in enumerate(catalog)
            ],
            "selected": list(selected),
            "dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        }
        (output / "task_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if isinstance(raw["workflow"], str):
            raw["workflow"] = compose_config_mapping(source.parent / raw["workflow"])
        raw["dataset"] = {
            "path": str(data),
            "format": "jsonl",
            "id_key": "id",
            "input_key": "problem",
            "metadata_keys": keys,
        }
        options["prepared_inputs"] = str(data)
        options["prepared_sha256"] = manifest["dataset_sha256"]
        raw.setdefault("execution", {})["limit"] = len(rows)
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
    return {"config": str(output / "run.yaml"), "tasks": len(rows)}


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
