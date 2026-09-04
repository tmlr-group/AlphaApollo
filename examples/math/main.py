#!/usr/bin/env python3
"""Run one registered Math Workflow and optionally publish its replay bundle."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.runtime.external_agent_runtime import workflow_workspace_path
from alphaapollo.workflows.config import (
    RunConfig,
    compose_config_mapping,
    load_workflow_config,
    parse_run_config,
)
from alphaapollo.workflows.records import WorkflowResult
from alphaapollo.workflows.resources import validate_composition_config
from alphaapollo.workflows.run import run as run_workflow
from examples.math.registry import register_math_verifiers
from examples.math.run_metrics import (
    agent_results,
    agent_seconds,
    codex_version,
    tool_call_count,
    unique_run_id,
    usage,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class MathTask:
    name: str
    directory: str
    input_id: str
    verifier_key: str
    bundle: str
    required_tool: str | None = None

    @property
    def root(self) -> Path:
        return REPOSITORY_ROOT / "examples" / "math" / self.directory

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def publish_path(self) -> Path:
        return REPOSITORY_ROOT / "demo" / "bundles" / "math" / self.bundle / "run-data.js"


TASKS = {
    task.name: task
    for task in (
        MathTask(
            "steiner",
            "steiner",
            "euclidean-steiner-scale-suite",
            "steiner_verifier",
            "steiner-scale",
        ),
        MathTask(
            "robot-routing",
            "robot_routing",
            "warehouse-mapf-scale-suite",
            "robot_routing_verifier",
            "warehouse-mapf",
        ),
        MathTask(
            "non-obtuse-mesh",
            "non_obtuse_mesh",
            "non-obtuse-delaunay-mesh",
            "mesh_verifier",
            "non-obtuse-mesh",
        ),
        MathTask(
            "jobshop",
            "jobshop",
            "flexible-job-shop-scheduling",
            "jobshop_verifier",
            "jobshop",
        ),
        MathTask(
            "cgal-remeshing",
            "cgal_remeshing",
            "cgal-feature-remeshing",
            "cgal_verifier",
            "cgal-remeshing",
            "cgal_surface_remesh",
        ),
        MathTask(
            "matlab-topology",
            "matlab_topology",
            "fixed-material-multiload-topology",
            "matlab_topology_verifier",
            "matlab-topology",
            "matlab_execute",
        ),
        MathTask(
            "sage-spectral",
            "sage_spectral",
            "fixed-budget-spectral-network",
            "sage_spectral_verifier",
            "sage-spectral",
            "sage_execute",
        ),
    )
}


def configured_run(
    task: MathTask,
    *,
    run_root: Path,
    model: str | None,
    agent_timeout_s: float | None,
    verifier_timeout_s: float | None,
    keep_workspaces: bool,
) -> RunConfig:
    """Bind one versioned example recipe to an isolated concrete run directory."""

    raw = compose_config_mapping(task.config_path)
    workflow = load_workflow_config(task.root / "workflow.yaml")
    workspace_root = run_root / "workspaces"
    workspace = workflow_workspace_path(
        workspace_root,
        workflow_name=workflow.name,
        input_id=task.input_id,
        branch_index=0,
    )

    runtime_options = raw["runtimes"]["solver"]["options"]
    runtime_options["model"] = model or runtime_options["model"]
    runtime_options["workspace_root"] = str(workspace_root)
    runtime_options["reuse_workspace"] = True
    runtime_options["keep_workspaces"] = keep_workspaces
    session_options = runtime_options.setdefault("session", {})
    if agent_timeout_s is not None:
        session_options["timeout_s"] = agent_timeout_s
    if model is not None:
        session_options["model"] = model

    verifier_options = raw["verifiers"][task.verifier_key]["options"]["config"]
    verifier_options.update(
        suite=str(task.root / "instances" / "suite.json"),
        workspace=str(workspace),
        algorithm_versions=str(run_root / "algorithm-versions"),
        evidence_path=str(run_root / "verification.json"),
    )
    if verifier_timeout_s is not None:
        verifier_options["timeout_s"] = verifier_timeout_s
    raw["output"]["directory"] = str(run_root / "apollo")
    return parse_run_config(raw, base_dir=task.root)


def run_task(
    task: MathTask,
    *,
    model: str | None,
    agent_timeout_s: float | None,
    verifier_timeout_s: float | None,
    keep_workspaces: bool,
    publish_path: Path | None,
) -> Path:
    """Execute the native RunConfig path and return its unique evidence directory."""

    register_math_verifiers()
    run_id = unique_run_id()
    run_root = REPOSITORY_ROOT / "runs" / "math" / task.name / run_id
    config = configured_run(
        task,
        run_root=run_root,
        model=model,
        agent_timeout_s=agent_timeout_s,
        verifier_timeout_s=verifier_timeout_s,
        keep_workspaces=keep_workspaces,
    )
    raw_results = run_workflow(config)
    if not isinstance(raw_results, list) or len(raw_results) != 1:
        raise RuntimeError("Math Workflow must produce exactly one WorkflowResult")
    result = raw_results[0]
    if not isinstance(result, WorkflowResult) or result.status != "completed":
        raise RuntimeError("Math Workflow did not complete")

    evidence_path = run_root / "verification.json"
    payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    retained = agent_results(result)
    required_tool_calls = _require_direct_tool_use(retained, task.required_tool)
    payload["run"].update(
        {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": str(config.runtimes["solver"].options["model"]),
            "reasoning_effort": _reasoning_effort(config),
            "codex_cli": codex_version(),
            "trajectory_refs": list(result.trajectory_refs),
            "agent_invocations": len(retained),
            "turns": sum(len(item.turns) for item in retained),
            "tool_calls": tool_call_count(retained),
            "required_tool": task.required_tool,
            "required_tool_calls": required_tool_calls,
            "agent_seconds": agent_seconds(retained),
            **usage(retained),
        }
    )
    if task.name == "cgal-remeshing":
        from examples.math.cgal_remeshing.preview import build_mesh_previews

        payload["mesh_previews"] = build_mesh_previews(run_root / "algorithm-versions")
    evidence_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if publish_path is not None:
        _write_replay(task, payload, publish_path)

    print(
        json.dumps(
            {
                "run_id": run_id,
                "task": task.name,
                "run_root": _display_path(run_root),
                "agent_invocations": len(retained),
                "published": None if publish_path is None else _display_path(publish_path),
            },
            indent=2,
        )
    )
    return run_root


def _reasoning_effort(config: RunConfig) -> str | None:
    session = config.runtimes["solver"].options.get("session", {})
    for override in session.get("config_overrides", ()):
        key, _, value = str(override).partition("=")
        if key == "model_reasoning_effort":
            return value.strip("\"'")
    return None


def _require_direct_tool_use(results: tuple[Any, ...], tool_id: str | None) -> int:
    """Fail an evidence run when a required model-callable tool was bypassed."""

    if tool_id is None:
        return 0
    total = 0
    missing: list[int] = []
    for index, result in enumerate(results, start=1):
        names = [call.name for turn in result.turns for call in turn.generation_response.tool_calls]
        calls = sum(name == tool_id or name.endswith(f".{tool_id}") for name in names)
        total += calls
        if calls == 0:
            missing.append(index)
    if missing:
        raise RuntimeError(
            f"Math task requires Agent tool {tool_id!r} in every invocation; "
            f"missing from calls {missing}"
        )
    return total


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPOSITORY_ROOT))
    except ValueError:
        return str(path)


def _write_replay(task: MathTask, payload: dict[str, Any], path: Path) -> None:
    if task.name == "steiner":
        from examples.math.steiner.problem import write_demo_javascript
    elif task.name == "robot-routing":
        from examples.math.robot_routing.problem import write_demo_javascript
    elif task.name == "non-obtuse-mesh":
        from examples.math.non_obtuse_mesh.problem import write_demo_javascript
    elif task.name == "jobshop":
        from examples.math.jobshop.problem import write_demo_javascript
    elif task.name == "cgal-remeshing":
        from examples.math.cgal_remeshing.problem import write_demo_javascript
    elif task.name == "matlab-topology":
        from examples.math.matlab_topology.problem import write_demo_javascript
    elif task.name == "sage-spectral":
        from examples.math.sage_spectral.problem import write_demo_javascript
    else:
        raise ValueError(f"Math task {task.name!r} has no replay writer")
    write_demo_javascript(payload, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(TASKS))
    parser.add_argument("--model", default=None)
    parser.add_argument("--agent-timeout-s", type=float, default=None)
    parser.add_argument("--verifier-timeout-s", type=float, default=None)
    parser.add_argument(
        "--keep-workspaces",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    publishing = parser.add_mutually_exclusive_group()
    publishing.add_argument("--publish", type=Path, default=None)
    publishing.add_argument("--no-publish", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    arguments = parser.parse_args()
    task = TASKS[arguments.task]
    publish_path = None
    if not arguments.no_publish:
        publish_path = (arguments.publish or task.publish_path).resolve()
    try:
        if arguments.validate_only:
            register_math_verifiers()
            config = configured_run(
                task,
                run_root=REPOSITORY_ROOT / "runs" / "math" / task.name / "validation-only",
                model=arguments.model,
                agent_timeout_s=arguments.agent_timeout_s,
                verifier_timeout_s=arguments.verifier_timeout_s,
                keep_workspaces=arguments.keep_workspaces,
            )
            validate_composition_config(config)
            print(f"valid Math RunConfig: {task.config_path.relative_to(REPOSITORY_ROOT)}")
            return 0
        run_task(
            task,
            model=arguments.model,
            agent_timeout_s=arguments.agent_timeout_s,
            verifier_timeout_s=arguments.verifier_timeout_s,
            keep_workspaces=arguments.keep_workspaces,
            publish_path=publish_path,
        )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Math Workflow failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
