"""Run one matched Issue #423 seed serially, with resumable arm boundaries."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from examples.appworld.gepa_combee_protocol import Arm, read_arms, repository_root

_QUOTA_MARKERS = (
    "usage limit",
    "rate limit",
    "rate_limit",
    "quota",
    "too many requests",
    "limit reached",
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected an object on line {line_number}: {path}")
        rows.append(value)
    return rows


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(dict(value), ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _state_path(manifest: Path, seed: int) -> Path:
    return manifest.resolve().parent / "state" / f"seed-{seed}.json"


def _load_state(manifest: Path, seed: int) -> dict[str, Any]:
    path = _state_path(manifest, seed)
    if path.exists():
        state = _read_json(path)
        if state.get("seed") != seed:
            raise ValueError(f"state seed does not match: {path}")
        return state
    return {
        "schema_version": 1,
        "seed": seed,
        "status": "pending",
        "started_at_unix_s": time.time(),
        "arms": {},
    }


def _save_state(manifest: Path, state: Mapping[str, Any]) -> None:
    _write_json(_state_path(manifest, int(state["seed"])), state)


def _next_attempt(arm: Arm) -> tuple[int, Path]:
    attempts = arm.arm_root / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    indexes = [
        int(path.name.split("-", 1)[1])
        for path in attempts.glob("attempt-*")
        if path.is_dir() and path.name.split("-", 1)[1].isdigit()
    ]
    index = max(indexes, default=0) + 1
    return index, attempts / f"attempt-{index:03d}"


def _quota_failure(*paths: Path) -> bool:
    text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")[-200_000:]
        for path in paths
        if path.is_file()
    ).casefold()
    return any(marker in text for marker in _QUOTA_MARKERS)


def _selected_prompt(config: Path, result_path: Path) -> str:
    import yaml

    result = _read_json(result_path)
    if result.get("selected") == "candidate":
        try:
            prompt = result["proposal"]["patch"]["after_text"]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"candidate result has no selected prompt: {result_path}") from exc
    elif result.get("selected") == "incumbent":
        recipe = yaml.safe_load(config.read_text(encoding="utf-8"))
        prompt = recipe["run"]["workflow"]["roles"][0]["system_prompt"]
    else:
        raise ValueError(f"unknown selected result in {result_path}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"selected prompt is empty: {result_path}")
    return prompt


def _runtime_config(arm: Arm, attempt_root: Path, *, resume: bool) -> Path:
    import yaml

    recipe = yaml.safe_load(arm.config.read_text(encoding="utf-8"))
    recipe["alphahebe"]["prompt_search"]["optimizer_config"]["resume"] = resume
    target = attempt_root / "runtime-config.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    return target


def _terminal_result(result: Any) -> tuple[bool, int | None, bool, bool]:
    from alphaapollo.applications.optimization.adapters.workflow.runtime import (
        _terminal_transition,
    )

    if result.status != "completed" or result.output is None:
        return False, None, False, True
    try:
        transition = _terminal_transition(result)
    except ValueError:
        return False, None, True, False
    evaluation = transition.metadata.get("official_evaluation")
    if not isinstance(evaluation, Mapping):
        return False, None, True, False
    success = evaluation.get("success") is True
    difficulty = evaluation.get("difficulty")
    reason = transition.termination_reason
    return (
        success,
        difficulty if isinstance(difficulty, int) else None,
        reason == "internal_error",
        reason == "invalid_response_format",
    )


def _usage(results: Sequence[Any]) -> dict[str, int]:
    counts = {
        "calls": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
    }
    for result in results:
        for step in result.steps:
            agent = getattr(step.output, "agent_result", None) or step.output
            for turn in getattr(agent, "turns", ()):
                usage = turn.generation_response.usage
                counts["calls"] += 1
                counts["input_tokens"] += int(usage.get("prompt_tokens", 0) or 0)
                counts["cached_input_tokens"] += int(usage.get("cached_input_tokens", 0) or 0)
                counts["output_tokens"] += int(usage.get("completion_tokens", 0) or 0)
    return counts


def aggregate_successes(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """Apply AppWorld's official TGC/SGC strict-success aggregation."""

    if not rows:
        raise ValueError("cannot aggregate an empty AppWorld result set")
    successes = [bool(row["success"]) for row in rows]
    scenarios: dict[str, list[bool]] = {}
    for row in rows:
        task_id = str(row["task_id"]).split(":", 1)[0]
        if task_id.count("_") != 1:
            raise ValueError(f"invalid AppWorld task id: {task_id}")
        scenarios.setdefault(task_id.split("_", 1)[0], []).append(bool(row["success"]))
    tgc = round(100.0 * sum(successes) / len(successes), 1)
    sgc = round(
        100.0 * sum(all(values) for values in scenarios.values()) / len(scenarios),
        1,
    )
    return {
        "task_goal_completion": tgc,
        "scenario_goal_completion": sgc,
        "mean_score": round((tgc + sgc) / 2.0, 2),
        "num_tasks": len(rows),
        "num_scenarios": len(scenarios),
    }


def _test_task_rows(path: Path, *, expected_ids: Sequence[str]) -> list[dict[str, Any]]:
    rows = _read_jsonl(path)
    ids = [str(row.get("task_id", "")) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate completed test_normal task in {path}")
    unexpected = sorted(set(ids) - set(expected_ids))
    if unexpected:
        raise ValueError(f"unexpected completed test_normal tasks in {path}: {unexpected}")
    return rows


def _run_test_normal(arm: Arm, result_path: Path) -> Path:
    from alphaapollo.applications.optimization.adapters.workflow.runtime import (
        _replace_role_prompt,
    )
    from alphaapollo.applications.optimization.config import load_config
    from alphaapollo.workflows.data import load_prepared_inputs
    from alphaapollo.workflows.run import run_workflow

    resolved = load_config(arm.config)
    prompt = _selected_prompt(arm.config, result_path)
    base = resolved.search.run_config
    test_path = base.dataset.path.parent / "test_normal.jsonl"
    test_root = arm.arm_root / "test-normal"
    run_config = _replace_role_prompt(base, role_id=resolved.mutable_role, prompt=prompt)
    run_config = replace(
        run_config,
        dataset=replace(run_config.dataset, path=test_path),
        execution=replace(
            run_config.execution,
            samples=1,
            seed=arm.seed,
            limit=None,
            concurrency=1,
            resume=False,
        ),
    )
    inputs = load_prepared_inputs(run_config)
    rows_path = test_root / "tasks.jsonl"
    rows = _test_task_rows(rows_path, expected_ids=[item.input_id for item in inputs])
    completed = {str(row["task_id"]) for row in rows}
    for index, workflow_input in enumerate(inputs):
        if workflow_input.input_id in completed:
            continue
        task_config = replace(
            run_config,
            output=replace(
                run_config.output,
                directory=test_root / "workflow" / f"{index:03d}-{workflow_input.input_id}",
            ),
        )
        started = time.monotonic()
        result = run_workflow(task_config, inputs=[workflow_input])[0]
        wall_seconds = time.monotonic() - started
        success, difficulty, environment_failure, model_failure = _terminal_result(result)
        row = {
            "task_id": result.input_id,
            "success": success,
            "difficulty": difficulty,
            "runtime_status": result.status,
            "environment_failure": environment_failure,
            "model_failure": model_failure,
            "usage": _usage([result]),
            "wall_time_s": round(wall_seconds, 3),
        }
        _append_jsonl(rows_path, row)
        rows.append(row)
        completed.add(workflow_input.input_id)
    aggregate = aggregate_successes(rows)
    usage = {
        key: sum(int(row.get("usage", {}).get(key, 0)) for row in rows)
        for key in ("calls", "input_tokens", "cached_input_tokens", "output_tokens")
    }
    record = {
        "schema_version": 1,
        "seed": arm.seed,
        "method": arm.method,
        "split": "test_normal",
        "metrics": aggregate,
        "usage": usage,
        "wall_time_s": round(sum(float(row.get("wall_time_s", 0.0)) for row in rows), 3),
        "environment_failures": sum(bool(row.get("environment_failure")) for row in rows),
        "model_failures": sum(bool(row.get("model_failure")) for row in rows),
        "tasks": [
            {
                "task_id": row["task_id"],
                "success": row["success"],
                "difficulty": row.get("difficulty"),
                "runtime_status": row["runtime_status"],
            }
            for row in rows
        ],
    }
    target = test_root / "result.json"
    _write_json(target, record)
    test_root.mkdir(parents=True, exist_ok=True)
    with (test_root / "tasks.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("task_id", "success", "difficulty", "runtime_status"),
        )
        writer.writeheader()
        writer.writerows(record["tasks"])
    return target


def _run_arm(manifest: Path, arm: Arm, state: dict[str, Any]) -> int:
    arm_state = state["arms"].setdefault(arm.method, {})
    if arm_state.get("status") == "complete":
        return 0
    if arm_state.get("status") == "search_complete":
        result_path = Path(arm_state["optimization_result"])
    else:
        attempt_index, attempt_root = _next_attempt(arm)
        attempt_root.mkdir(parents=True)
        stdout_path = attempt_root / "driver.stdout.log"
        stderr_path = attempt_root / "driver.stderr.log"
        resume = (arm.arm_root / "gepa" / "gepa_state.bin").is_file()
        arm_state.update(
            status="running",
            attempt=attempt_index,
            started_at_unix_s=time.time(),
            resumed=resume,
        )
        state["status"] = "running"
        _save_state(manifest, state)
        runtime_config = _runtime_config(arm, attempt_root, resume=resume)
        command = [
            sys.executable,
            "-m",
            "alphaapollo.applications.optimization.main",
            str(runtime_config),
            "--output-directory",
            str(attempt_root / "outputs"),
        ]
        with stdout_path.open("w", encoding="utf-8") as stdout:
            with stderr_path.open("w", encoding="utf-8") as stderr:
                completed = subprocess.run(
                    command,
                    cwd=repository_root(),
                    stdout=stdout,
                    stderr=stderr,
                    check=False,
                )
        arm_state["search_exit_code"] = completed.returncode
        arm_state["search_finished_at_unix_s"] = time.time()
        if completed.returncode != 0:
            paused = _quota_failure(stdout_path, stderr_path)
            arm_state["status"] = "paused" if paused else "failed"
            arm_state["logs"] = [str(stdout_path), str(stderr_path)]
            state["status"] = arm_state["status"]
            _save_state(manifest, state)
            return 75 if paused else 1
        result_path = attempt_root / "outputs" / "optimization-result.json"
        if not result_path.is_file():
            raise RuntimeError(f"optimization produced no result: {result_path}")
        arm_state.update(status="search_complete", optimization_result=str(result_path))
        _save_state(manifest, state)

    try:
        test_result = _run_test_normal(arm, result_path)
    except Exception as exc:
        error_path = arm.arm_root / "test-normal" / "driver.error.log"
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        paused = any(marker in str(exc).casefold() for marker in _QUOTA_MARKERS)
        arm_state["status"] = "paused" if paused else "failed"
        arm_state["test_error"] = str(error_path)
        state["status"] = arm_state["status"]
        _save_state(manifest, state)
        return 75 if paused else 1
    arm_state.update(
        status="complete",
        test_result=str(test_result),
        finished_at_unix_s=time.time(),
    )
    _save_state(manifest, state)
    return 0


def run_seed(manifest: Path, *, seed: int, dry_run: bool = False) -> int:
    """Run GEPA and ComBEE in the frozen order for one seed only."""

    if seed not in range(4):
        raise ValueError("seed must be one of 0, 1, 2, or 3")
    arms = [arm for arm in read_arms(manifest) if arm.seed == seed]
    if dry_run:
        for arm in arms:
            print(f"seed={seed} method={arm.method} config={arm.config}")
        return 0
    state = _load_state(manifest, seed)
    for arm in arms:
        result = _run_arm(manifest, arm, state)
        if result:
            return result
    state["status"] = "complete"
    state["finished_at_unix_s"] = time.time()
    _save_state(manifest, state)
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=range(4))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return run_seed(args.manifest, seed=args.seed, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
