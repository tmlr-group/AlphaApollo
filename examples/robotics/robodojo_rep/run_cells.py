#!/usr/bin/env python3
"""Run cells of the RoboDojo representative subset, one fresh process per cell.

usage: run_cells.py RECIPE OUT_ROOT [--cells CSV] [--profile PROFILE] [--system NAME] [--repeat N]
                    [--shard I/N] [--worker-port PORT] [--dry-run]
                    [-- arguments passed on to alphaapollo.workflows.robotics]

RECIPE is a run recipe: a name under examples/robotics/configs/runs, or a path to a recipe file
(including external recipes such as AlphaDiana's general baselines that inherit AlphaApollo's run
recipes). The recipe's own environment variables apply (docs/domains/robotics/setup.md). The cells
default to cells-68.csv, the subset; cells-136.csv is the four-layouts-per-task version. The
profile defaults to robodojo/rep_v1; pass --profile robodojo/rep_officialloop_v1 for the official
50-step Direct VLA control. ALPHAAPOLLO_ROBODOJO_DATASET must point at the official dataset of
layout group 1: prepare(..., eval_seed=1, official_full=True).

One process per cell, because inside one run a task's layouts have to follow each other from the
worker's layout cursor, and the subset's layouts do not. Each cell gets its own directory
OUT_ROOT/<system>/<task>-s<slot>-p<repeat>/ holding config.yaml, meta.json, run.log, exit.json,
out/ (the run directory) and artifacts/. A cell that already has a completed exit.json is skipped,
so a stopped invocation can be started again; cells stopped by SIGINT/SIGTERM are marked stopped
and re-run cleanly on resume. `--shard I/N` takes every N-th cell starting at cell I, so N
invocations, each with its own --worker-port and GPU, share the list. Non-interrupted failures are
never retried: failed and invalid episodes stay on record and collect.py lists them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPES = HERE.parent / "configs" / "runs"
DEFAULT_PROFILE = "robodojo/rep_v1"
INTERRUPTED_CODES = frozenset({130, 143, -int(signal.SIGINT), -int(signal.SIGTERM)})

CONFIG = """\
hydra:
  searchpath:
{searchpaths}
defaults:
  - {recipe}
  - override /domains/robotics/profiles@evaluation_profile: {profile}
  - _self_

environment:
  options:
    backend:
      options:
        port: {port}
        startup_timeout_s: 900
        require_exact_layout: true
        worker_command: {worker_command}
execution:
  run_id: {run_id}
  coverage:
    suites: [robodojo]
    tasks: ["{task_uid}"]
    rollouts: [{slot}]
"""


def cell_config(
    recipe: Path,
    cell: dict,
    port: int,
    run_id: str,
    profile: str = DEFAULT_PROFILE,
) -> str:
    """The run config of one cell: the recipe under the subset profile, limited to that cell.

    A layout other than 0 needs the worker's layout cursor; for a random variant that is the
    layout id, not the rollout slot. External recipes (for example AlphaDiana's general baselines)
    may inherit AlphaApollo's run recipes, so ``RECIPES`` stays on the Hydra search path after the
    recipe's own directory.
    """
    command = ["${oc.env:APOLLO_ROBODOJO_WORKER_LAUNCHER}"]
    if int(cell["layout"]):
        command += ["--resume-layout-cursor", str(int(cell["layout"]))]
    recipe_dir = recipe.parent.resolve()
    apollo_recipes = RECIPES.resolve()
    paths = [recipe_dir] if recipe_dir == apollo_recipes else [recipe_dir, apollo_recipes]
    searchpaths = "\n".join(f"    - file://{path}" for path in paths)
    return CONFIG.format(
        searchpaths=searchpaths,
        recipe=recipe.stem,
        profile=profile,
        port=port,
        worker_command=json.dumps(command),
        run_id=run_id,
        task_uid=cell["task_uid"],
        slot=int(cell["rollout_index"]),
    )


def _selected_gpu() -> str | None:
    """The GPU selector used for this shard: ROBODOJO_GPU, else the first CUDA_VISIBLE_DEVICES."""
    if os.environ.get("ROBODOJO_GPU"):
        return os.environ["ROBODOJO_GPU"].strip()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible and visible.lower() not in ("none", "nodevfiles", "-1"):
        first = visible.split(",")[0].strip()
        if first:
            return first
    return None


def gpu_identity() -> dict:
    """Name and driver of the GPU the worker launcher will use, for the per-episode table."""
    gpu = _selected_gpu()
    query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    if gpu is not None:
        query += ["-i", gpu]
    try:
        name, driver = (
            subprocess.run(query, capture_output=True, text=True, check=True)
            .stdout.splitlines()[0]
            .split(", ")
        )
    except (OSError, subprocess.CalledProcessError, IndexError, ValueError):
        return {"gpu": gpu} if gpu is not None else {}
    return {"gpu": gpu, "gpu_name": name, "driver": driver}


def _is_completed(exit_path: Path) -> bool:
    """True when a prior run finished normally or failed on its own (not stopped by a signal)."""
    if not exit_path.exists():
        return False
    try:
        info = json.loads(exit_path.read_text())
    except (OSError, ValueError):
        return False
    return not info.get("stopped") and info.get("exit_code") not in INTERRUPTED_CODES


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recipe")
    parser.add_argument("out_root", type=Path)
    parser.add_argument("--cells", type=Path, default=HERE / "cells-68.csv")
    parser.add_argument(
        "--profile",
        default=DEFAULT_PROFILE,
        help="profile override under domains/robotics/profiles (default: robodojo/rep_v1)",
    )
    parser.add_argument("--system", help="label of the evaluated system (default: the recipe name)")
    parser.add_argument(
        "--repeat", type=int, default=1, help="label of this repetition of the subset"
    )
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--worker-port", type=int, default=19113)
    parser.add_argument(
        "--dry-run", action="store_true", help="only write the per-cell config files"
    )
    # Everything after "--" goes to alphaapollo.workflows.robotics unparsed. Split it off by hand:
    # an optional positional would be filled (empty) before argparse ever reaches the "--".
    argv = sys.argv[1:] if argv is None else list(argv)
    passthrough = argv[argv.index("--") + 1 :] if "--" in argv else []
    args = parser.parse_args(argv[: argv.index("--")] if "--" in argv else argv)

    recipe = Path(args.recipe)
    recipe = (
        recipe.resolve()
        if recipe.is_file()
        else RECIPES / f"{recipe.name.removesuffix('.yaml')}.yaml"
    )
    if not recipe.is_file():
        parser.error(f"no recipe {recipe}")
    system = args.system or recipe.stem
    try:
        first, count = (int(part) for part in args.shard.split("/"))
    except ValueError:
        parser.error(f"invalid --shard {args.shard!r}; expected I/N")
    if count < 1 or not 0 <= first < count:
        parser.error(f"invalid --shard {args.shard!r}; expected 0 <= I < N with N >= 1")
    with args.cells.open(newline="") as handle:
        cells = [
            cell for index, cell in enumerate(csv.DictReader(handle)) if index % count == first
        ]

    failed = 0
    for cell in cells:
        name = f"{cell['task']}-s{cell['rollout_index']}-p{args.repeat}"
        run = (args.out_root / system / name).resolve()
        exit_path = run / "exit.json"
        if _is_completed(exit_path):
            continue
        run.mkdir(parents=True, exist_ok=True)
        config = run / "config.yaml"
        config.write_text(
            cell_config(recipe, cell, args.worker_port, f"rep-{system}-{name}", args.profile)
        )
        if args.dry_run:
            continue
        # Remove stale artifacts from an interrupted prior attempt before relaunching.
        if exit_path.exists():
            exit_path.unlink()
        for stale in (run / "out", run / "artifacts"):
            if stale.exists():
                shutil.rmtree(stale)
        meta = {
            "batch": args.out_root.name,
            "system": system,
            "recipe": recipe.stem,
            "task_uid": cell["task_uid"],
            "task": cell["task"],
            "slot": int(cell["rollout_index"]),
            "layout": int(cell["layout"]),
            "pass": args.repeat,
            "host": socket.gethostname(),
            "worker_port": args.worker_port,
            "started": time.strftime("%F %T %Z"),
            **gpu_identity(),
        }
        (run / "meta.json").write_text(json.dumps(meta))
        environment = dict(
            os.environ,
            ALPHAAPOLLO_ROBOTICS_RUN_DIR=str(run / "out"),
            ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=str(run / "artifacts"),
        )
        start = time.time()
        with (run / "run.log").open("w") as log:
            code = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "alphaapollo.workflows.robotics",
                    "--config",
                    str(config),
                    *passthrough,
                ],
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        stopped = "signal" if code in INTERRUPTED_CODES else ""
        exit_info = {
            "exit_code": code,
            "ended": time.strftime("%F %T %Z"),
            "wall_s": round(time.time() - start),
        }
        if stopped:
            exit_info["stopped"] = stopped
        exit_path.write_text(json.dumps(exit_info))
        if stopped:  # interrupted or stopped: do not count as a result or start the next cell
            print(f"{name}: stopped (exit {code}) after {round(time.time() - start)} s", flush=True)
            return code
        failed += code != 0
        print(f"{name}: exit {code} after {round(time.time() - start)} s", flush=True)
    print(f"{len(cells)} cells in this shard, {failed} with a non-zero exit code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
