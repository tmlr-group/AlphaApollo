#!/usr/bin/env python3
"""Build the per-episode table of runs made with run_cells.py: one row per launched cell.

usage: collect.py OUT_ROOT [OUT_ROOT ...] > episodes.csv
Reads only the small JSON files written by run_cells.py and by the evaluation itself. A cell that
produced no episode record still gets a row, so denominators stay fixed.
"""

import csv
import glob
import json
import os
import sys

FIELDS = [
    "batch",
    "system",
    "recipe",
    "task_uid",
    "task",
    "slot",
    "layout",
    "pass",
    "host",
    "gpu",
    "gpu_name",
    "driver",
    "started",
    "ended",
    "process_wall_s",
    "exit_code",
    "state",
    "validity",
    "invalid_reason",
    "stopped",
    "outcome",
    "success",
    "native_success",
    "native_score",
    "native_score_raw",
    "score_tiers_completed",
    "native_status",
    "actual_layout",
    "env_steps",
    "env_step_limit",
    "terminal_reason",
    "episode_wall_s",
    "model_turns",
    "tool_calls",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "model_time_s",
    "wall_budget_exhausted",
    "run_dir",
]


def load(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def first(pattern):
    found = sorted(glob.glob(pattern))
    return found[0] if found else None


def row_for(meta_path):
    run = os.path.dirname(meta_path)
    meta = load(meta_path)
    exit_info = load(os.path.join(run, "exit.json"))
    result = load(first(os.path.join(run, "out/episodes/*/result.json")) or "")
    episode = load(first(os.path.join(run, "out/episodes/*/episode.json")) or "")
    outcome = load(first(os.path.join(run, "out/native/*/worker/evaluation_outcome.json")) or "")
    evaluation = result.get("evaluation", {})
    episode_result = episode.get("result", {})
    boundaries = episode.get("execution", {}).get("boundaries", {})
    metrics = boundaries.get("robodojo", {}).get("process_metrics", {})
    budget = boundaries.get("wall_time_budget", {})
    if not exit_info:
        state = "running"
    elif not result:
        state = "no_episode_record"
    else:
        state = "finished"
    correct = result.get("correct")
    return {
        "batch": meta.get("batch"),
        "system": meta.get("system"),
        "recipe": meta.get("recipe"),
        "task_uid": meta.get("task_uid"),
        "task": meta.get("task"),
        "slot": meta.get("slot"),
        "layout": meta.get("layout"),
        "pass": meta.get("pass"),
        "host": meta.get("host"),
        "gpu": meta.get("gpu"),
        "gpu_name": meta.get("gpu_name"),
        "driver": meta.get("driver"),
        "started": meta.get("started"),
        "ended": exit_info.get("ended"),
        "process_wall_s": exit_info.get("wall_s"),
        "exit_code": exit_info.get("exit_code"),
        "state": state,
        "validity": evaluation.get("validity") or episode_result.get("validity"),
        "invalid_reason": evaluation.get("invalid_reason") or result.get("error"),
        "stopped": exit_info.get("stopped", ""),
        "outcome": episode_result.get("outcome") or result.get("verdict"),
        "success": "" if correct is None else int(bool(correct)),
        "native_success": outcome.get("native_success"),
        "native_score": outcome.get("native_score"),
        "native_score_raw": outcome.get("native_score_raw"),
        "score_tiers_completed": outcome.get("score_tiers_completed"),
        "native_status": outcome.get("status"),
        "actual_layout": outcome.get("layout_id"),
        "env_steps": metrics.get("env_steps", outcome.get("native_control_steps")),
        "env_step_limit": metrics.get("env_step_limit", outcome.get("native_step_limit")),
        "terminal_reason": result.get("termination_reason")
        or episode_result.get("terminal_reason"),
        "episode_wall_s": result.get("wall_seconds"),
        "model_turns": metrics.get("model_turns"),
        "tool_calls": metrics.get("tool_calls"),
        "input_tokens": metrics.get("input_tokens", result.get("prompt_tokens")),
        "cached_input_tokens": metrics.get("cached_input_tokens"),
        "output_tokens": metrics.get("output_tokens", result.get("completion_tokens")),
        "model_time_s": metrics.get("model_time_s"),
        "wall_budget_exhausted": budget.get("exhausted"),
        "run_dir": run,
    }


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    rows = [
        row_for(path)
        for root in sys.argv[1:]
        for path in sorted(glob.glob(os.path.join(root, "*", "*", "meta.json")))
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    print(f"{len(rows)} rows", file=sys.stderr)


if __name__ == "__main__":
    main()
