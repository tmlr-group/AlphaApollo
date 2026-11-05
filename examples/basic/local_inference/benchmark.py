"""Bounded developer experiment using run_workflow and existing trajectory metrics."""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import subprocess
import threading
import time
from pathlib import Path

from alphaapollo.reasoning.agents.model.local import bounded, diagnose_exception
from alphaapollo.workflows import WorkflowInput, run_workflow
from alphaapollo.workflows.config import compose_config_mapping, config_digest, parse_run_config
from alphaapollo.workflows.setup.composition import validate_composition_config


def quality(text, fixture):
    text = text.strip()
    if "exact" in fixture:
        return text == fixture["exact"]
    if "integers" in fixture:
        return text == " ".join(str(n) for n in range(1, fixture["integers"] + 1))
    return (
        fixture["words_min"] <= len(text.split()) <= fixture["words_max"]
        and fixture["contains"] in text.lower()
    )


def observations(directory, fixtures):
    path = directory / "trajectories.jsonl"
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        trajectory = json.loads(line)
        response = trajectory["turns"][0]["generation_response"]
        timing = response["backend_metadata"]["request_timing"]
        fixture = fixtures[trajectory["metadata"]["workflow_input_id"]]
        rows.append(
            {
                "id": fixture["id"],
                "text": trajectory["final_text"],
                "quality_pass": quality(trajectory["final_text"], fixture),
                "truncated": trajectory["output_truncated"],
                "finish_reason": response["finish_reason"],
                "usage": response.get("usage"),
                "timing": timing,
                "batch_timing": response["backend_metadata"]["batch_timing"],
                "response_id": response["backend_metadata"].get("response_id"),
            }
        )
    return rows


def summarize(rows, wall_s):
    latencies = sorted(row["timing"]["service_s"] for row in rows)
    output = [row["usage"].get("completion_tokens") if row["usage"] else None for row in rows]
    known = [n for n in output if isinstance(n, int)]
    batches = {
        row["batch_timing"]["started_monotonic_s"]: row["batch_timing"]["elapsed_s"] for row in rows
    }
    generation_wall = sum(batches.values()) if batches else None
    events = [(row["timing"]["dispatch_started_monotonic_s"], 1) for row in rows]
    events += [(row["timing"]["completed_monotonic_s"], -1) for row in rows]
    active = maximum = 0
    for _, delta in sorted(events):
        active += delta
        maximum = max(maximum, active)
    return {
        "wall_s": wall_s,
        "generation_wall_s": generation_wall,
        "generation_requests_per_s": len(rows) / generation_wall if generation_wall else None,
        "completed": len(rows),
        "quality_pass": sum(r["quality_pass"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "service_median_s": statistics.median(latencies) if latencies else None,
        "service_p95_s": latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None,
        "requests_per_s": len(rows) / wall_s if wall_s else None,
        "completion_tokens": sum(known) if len(known) == len(rows) and rows else None,
        "known_completion_tokens": sum(known) if known else None,
        "usage_samples": len(known),
        "completion_tokens_per_s": sum(known) / wall_s
        if rows and len(known) == len(rows) and wall_s
        else None,
        "max_observed_client_overlap": maximum,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=Path(__file__).with_name("workflow.yaml"))
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("benchmark.json"))
    parser.add_argument("--artifact-path", type=Path, required=True)
    parser.add_argument("--server-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=int, default=2700)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    raw = compose_config_mapping(args.recipe)
    profile = raw["runtimes"]["solver"]["options"]["backend"]["options"]["local_profile"]
    limits = profile["limits"]
    bounded(args.budget_seconds, limits["experiment_s"], "experiment seconds")
    bounded(args.repetitions, 2, "repetitions")
    fixtures = json.loads(args.prompts.read_text())
    if not 8 <= len(fixtures) <= 12 or len({f["id"] for f in fixtures}) != len(fixtures):
        raise ValueError("experiment requires 8–12 uniquely identified public fixtures")
    bounded(3 + len(fixtures) * 6 * args.repetitions, limits["inputs"], "pilot + main requests")
    bounded(
        3 * 256 + len(fixtures) * 3 * (128 + 256) * args.repetitions,
        limits["total_output_tokens"],
        "experiment reserved output tokens",
    )
    profile.update(
        artifact_path=str(args.artifact_path.resolve()),
        server_manifest=str(args.server_manifest.resolve()),
    )
    # Validate every requested cell before artifact hashing or the pilot.
    for tokens in (128, 256):
        for concurrency in (1, 2, 4):
            candidate = copy.deepcopy(raw)
            runtime = candidate["runtimes"]["solver"]["options"]
            runtime["sampling"]["max_tokens"] = tokens
            runtime["backend"]["options"]["max_concurrency"] = concurrency
            validate_composition_config(parse_run_config(candidate, base_dir=args.recipe.parent))
    manifest = json.loads(args.server_manifest.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("output must be empty; preserve previous evidence")
    (args.output / "prompts.json").write_text(json.dumps(fixtures, indent=2))
    by_id = {f["id"]: f for f in fixtures}

    def batch(label, concurrency, tokens, prompts, deadline=None):
        recipe = copy.deepcopy(raw)
        runtime = recipe["runtimes"]["solver"]["options"]
        runtime["sampling"]["max_tokens"] = tokens
        runtime["backend"]["options"]["max_concurrency"] = concurrency
        if deadline is not None:
            runtime["backend"]["options"]["local_profile"]["dispatch_deadline"] = deadline
        directory = args.output / label
        recipe["output"]["directory"] = str(directory.resolve())
        config = parse_run_config(recipe, base_dir=args.recipe.resolve().parent)
        validate_composition_config(config)
        started = time.monotonic()
        error = None
        statuses = []
        try:
            results = run_workflow(
                config, inputs=[WorkflowInput(f["id"], f["question"]) for f in prompts]
            )
            statuses = [r.status for r in results]
        except Exception as exc:
            error = diagnose_exception(exc)
        elapsed = time.monotonic() - started
        rows = observations(directory, by_id)
        record = {
            "label": label,
            "concurrency": concurrency,
            "max_tokens": tokens,
            "config_digest": config_digest(config),
            "attempted_inputs": len(prompts),
            "statuses": statuses,
            "execution_errors": sum(status != "completed" for status in statuses),
            "unaccounted_inputs": len(prompts) - len(rows),
            "error": error,
            "rows": rows,
            **summarize(rows, elapsed),
        }
        (args.output / f"{label}.json").write_text(json.dumps(record, indent=2))
        print(json.dumps({k: v for k, v in record.items() if k != "rows"}), flush=True)
        return record

    experiment_started = time.monotonic()
    deadline = experiment_started + args.budget_seconds
    pilot = batch("pilot", 1, 256, [fixtures[0], fixtures[-2], fixtures[-1]], deadline)
    if pilot["error"] or pilot["execution_errors"] or pilot["completed"] != 3:
        raise RuntimeError("pilot failed; evidence preserved; main experiment not started")
    repetitions = args.repetitions
    estimated_s = pilot["wall_s"] / 3 * len(fixtures) * 6 * repetitions * 2
    remaining_s = max(0, deadline - time.monotonic())
    if estimated_s > remaining_s:
        repetitions = 1
        estimated_s /= args.repetitions
    plan = {
        "concurrencies": [1, 2, 4],
        "output_budgets": [128, 256],
        "prompts": len(fixtures),
        "repetitions": repetitions,
        "requested_repetitions": args.repetitions,
        "reduced_before_main": repetitions != args.repetitions,
        "requests": len(fixtures) * 6 * repetitions,
        "pilot_requests": 3,
        "total_requests_including_pilot": 3 + len(fixtures) * 6 * repetitions,
        "budget_s": args.budget_seconds,
        "budget_scope": "pilot/main share a dispatch deadline; in-flight cleanup may finish later",
        "main_budget_remaining_s": remaining_s,
        "pilot_estimate_with_2x_margin_s": estimated_s,
        "order": "budget, concurrency, repetition; sequential cells; no competing experiments",
        "cache": "warmed after pilot; filesystem cache not controlled",
        "server": manifest,
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2))
    if estimated_s > remaining_s:
        raise RuntimeError(
            "uniform single repetition exceeds budget estimate; main experiment not started"
        )
    cells = []
    rss = []
    stop = threading.Event()

    def sample_rss():
        while not stop.is_set():
            try:
                value = subprocess.check_output(
                    ["ps", "-p", str(manifest["pid"]), "-o", "rss="], text=True, timeout=2
                ).strip()
                rss.append(int(value))
            except (KeyError, ValueError, OSError, subprocess.SubprocessError):
                pass
            stop.wait(0.25)

    sampler = threading.Thread(target=sample_rss, daemon=True)
    sampler.start()
    started = time.monotonic()
    try:
        for tokens in (128, 256):
            for concurrency in (1, 2, 4):
                for repeat in range(repetitions):
                    if time.monotonic() >= deadline or (
                        cells and (cells[-1]["error"] or cells[-1]["execution_errors"])
                    ):
                        break
                    cells.append(
                        batch(
                            f"t{tokens}-c{concurrency}-r{repeat + 1}",
                            concurrency,
                            tokens,
                            fixtures,
                            deadline,
                        )
                    )
    finally:
        stop.set()
        sampler.join(timeout=3)
    summaries = []
    for tokens in (128, 256):
        for concurrency in (1, 2, 4):
            group = [
                c for c in cells if c["max_tokens"] == tokens and c["concurrency"] == concurrency
            ]
            summaries.append(
                {
                    "max_tokens": tokens,
                    "concurrency": concurrency,
                    "errors": sum((c["error"] is not None) + c["execution_errors"] for c in group),
                    "unaccounted_inputs": sum(c["unaccounted_inputs"] for c in group),
                    "not_dispatched_inputs": (repetitions - len(group)) * len(fixtures),
                    "status": "not_run"
                    if not group
                    else "complete"
                    if len(group) == repetitions
                    and all(
                        not c["error"]
                        and not c["execution_errors"]
                        and c["completed"] == len(fixtures)
                        for c in group
                    )
                    else "partial",
                    "repetitions_attempted": len(group),
                    "repetitions_completed": sum(
                        not c["error"]
                        and not c["execution_errors"]
                        and c["completed"] == len(fixtures)
                        for c in group
                    ),
                    **summarize(
                        [r for c in group for r in c["rows"]], sum(c["wall_s"] for c in group)
                    ),
                }
            )
    summary = {
        "plan": plan,
        "main_wall_s": time.monotonic() - started,
        "pilot_and_main_wall_s": time.monotonic() - experiment_started,
        "status": "complete" if all(c["status"] == "complete" for c in summaries) else "partial",
        "stop_reason": "execution_error"
        if any(c["error"] or c["execution_errors"] for c in cells)
        else "budget"
        if any(c["status"] != "complete" for c in summaries)
        else "plan_completed",
        "cells": summaries,
        "server_rss_kib": {
            "max_sampled": max(rss) if rss else None,
            "samples": len(rss),
            "scope": "ps RSS for server PID only; not physical unified/GPU memory",
        },
        "definitions": {
            "wall_s": "sum of run_workflow times including client setup and artifact checks",
            "service_s": "dispatch to complete response including HTTP/server queue; not TTFT",
            "p95": "nearest rank; sample count equals completed",
            "throughput": "completed requests or reported completion tokens / wall_s",
        },
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "| Tokens | Client concurrency | Completed | Quality pass | Truncated | Errors | "
        "Wall s | Requests/s | Output tokens | Median / p95 s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for c in summaries:
        lines.append(
            f"| {c['max_tokens']} | {c['concurrency']} | {c['completed']} | {c['quality_pass']} | "
            f"{c['truncated']} | {c['errors']} | {c['wall_s']:.3f} | {c['requests_per_s']} | "
            f"{c['completion_tokens']} | {c['service_median_s']} / {c['service_p95_s']} |"
        )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    return (
        0
        if sum(c["completed"] for c in cells) == plan["requests"]
        and not any(c["error"] or c["execution_errors"] for c in cells)
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
