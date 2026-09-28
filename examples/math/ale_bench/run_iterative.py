#!/usr/bin/env python3
"""Run one ALE-Bench task through AlphaApollo's bounded public-feedback loop."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from alphaapollo.reasoning.runtime.external_agent_runtime import workflow_workspace_path
from alphaapollo.workflows.config import parse_run_config, read_config_mapping
from alphaapollo.workflows.records import WorkflowResult
from alphaapollo.workflows.run import run_workflow
from examples.math.ale_bench.problem import load_catalog
from examples.math.registry import register_math_verifiers
from examples.math.run_metrics import (
    agent_results,
    agent_seconds,
    codex_version,
    tool_call_count,
    unique_run_id,
    usage,
)

PACKAGE_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def configured_run(
    *,
    task_id: str,
    upstream_root: Path,
    data_dir: Path,
    run_root: Path,
    model: str,
    round_budget: int,
    n_public_cases: int | None,
    lite_version: bool,
    judge_version: str,
    num_workers: int,
    reuse_containers: bool,
    private_final: bool,
    keep_workspace: bool,
    agent_timeout_s: float,
):
    raw = read_config_mapping(PACKAGE_ROOT / "config_iterative.yaml")
    workflow = read_config_mapping(PACKAGE_ROOT / "workflow_iterative.yaml")
    if round_budget == 1:
        workflow["steps"] = [step for step in workflow["steps"] if step.get("id") != "revise"]
        workflow["transitions"] = [
            edge
            for edge in workflow["transitions"]
            if edge.get("source") != "revise" and edge.get("target") != "revise"
        ]
    else:
        revision_edge = next(
            edge
            for edge in workflow["transitions"]
            if edge.get("source") == "evaluate" and edge.get("target") == "revise"
        )
        revision_edge["max_iterations"] = round_budget - 1
    raw["workflow"] = workflow

    workspace_root = run_root / "workspaces"
    workspace = workflow_workspace_path(
        workspace_root,
        workflow_name=workflow["name"],
        input_id=task_id,
        branch_index=0,
    )
    runtime = raw["runtimes"]["solver"]["options"]
    runtime.update(
        model=model,
        workspace_root=str(workspace_root),
        reuse_workspace=True,
        keep_workspaces=keep_workspace,
    )
    runtime["session"].update(model=model, timeout_s=agent_timeout_s)

    verifier = raw["verifiers"]["ale_bench_feedback_verifier"]["options"]["config"]
    verifier.update(
        upstream_root=str(upstream_root),
        data_dir=str(data_dir),
        workspace=str(workspace),
        algorithm_versions=str(run_root / "algorithm-versions"),
        evidence_path=str(run_root / "verification.json"),
        round_budget=round_budget,
        lite_version=lite_version,
        judge_version=judge_version,
        num_workers=num_workers,
        reuse_containers=reuse_containers,
        private_final=private_final,
    )
    if n_public_cases is None:
        verifier.pop("n_public_cases", None)
    else:
        verifier["n_public_cases"] = n_public_cases
    raw["output"]["directory"] = str(run_root / "apollo")
    return parse_run_config(raw, base_dir=PACKAGE_ROOT)


def run_task(arguments: argparse.Namespace) -> Path:
    upstream_root = arguments.upstream_root.expanduser().resolve()
    data_dir = arguments.data_dir.expanduser().resolve()
    catalog_filename = "problem_ids_lite.txt" if arguments.lite else "problem_ids.txt"
    tasks = load_catalog(data_dir, catalog_filename=catalog_filename)
    try:
        task = next(item for item in tasks if item.input_id == arguments.task_id)
    except StopIteration as exc:
        raise ValueError(
            f"task {arguments.task_id!r} is not in {catalog_filename}; "
            "use the full catalog or choose a listed task"
        ) from exc

    run_id = unique_run_id()
    run_root = REPOSITORY_ROOT / "runs" / "math" / "ale_bench_iterative" / run_id
    config = configured_run(
        task_id=task.input_id,
        upstream_root=upstream_root,
        data_dir=data_dir,
        run_root=run_root,
        model=arguments.model,
        round_budget=arguments.round_budget,
        n_public_cases=None if arguments.full_public else arguments.n_public_cases,
        lite_version=arguments.lite,
        judge_version=arguments.judge_version,
        num_workers=arguments.num_workers,
        reuse_containers=arguments.reuse_containers,
        private_final=arguments.private_final,
        keep_workspace=arguments.keep_workspace,
        agent_timeout_s=arguments.agent_timeout_s,
    )
    register_math_verifiers()
    results = run_workflow(config, inputs=(task,))
    if len(results) != 1 or not isinstance(results[0], WorkflowResult):
        raise RuntimeError("ALE-Bench iterative run did not return one WorkflowResult")
    if results[0].status != "completed":
        raise RuntimeError(f"ALE-Bench iterative workflow ended as {results[0].status!r}")

    evidence_path = run_root / "verification.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    retained = agent_results(results[0])
    evidence["run"] = {
        "run_id": run_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": arguments.model,
        "codex_cli": codex_version(),
        "trajectory_refs": list(results[0].trajectory_refs),
        "agent_invocations": len(retained),
        "turns": sum(len(item.turns) for item in retained),
        "tool_calls": tool_call_count(retained),
        "agent_seconds": agent_seconds(retained),
        **usage(retained),
    }
    evidence_path.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "task_id": task.input_id,
                "run_root": str(run_root),
                "rounds": arguments.round_budget,
                "public_cases": "full" if arguments.full_public else arguments.n_public_cases,
                "private_final": arguments.private_final,
            },
            indent=2,
        )
    )
    return run_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument(
        "--upstream-root",
        type=Path,
        default=PACKAGE_ROOT / "upstream",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PACKAGE_ROOT / "data",
    )
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--round-budget", type=int, default=4)
    parser.add_argument("--n-public-cases", type=int, default=5)
    parser.add_argument("--full-public", action="store_true")
    parser.add_argument("--lite", action="store_true")
    parser.add_argument("--judge-version", default="202301")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--reuse-containers",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--private-final",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--keep-workspace",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--agent-timeout-s", type=float, default=1800.0)
    arguments = parser.parse_args()
    if arguments.round_budget < 1:
        parser.error("--round-budget must be positive")
    if arguments.n_public_cases < 1:
        parser.error("--n-public-cases must be positive")
    if arguments.num_workers < 1:
        parser.error("--num-workers must be positive")
    if arguments.lite and not arguments.full_public and arguments.n_public_cases > 5:
        parser.error("Lite mode has at most five public cases")
    run_task(arguments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
