#!/usr/bin/env python3
"""Run one registered Math Workflow and optionally publish its replay bundle."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.agents.external_agent_runtime import workflow_workspace_path
from alphaapollo.records.workflow import WorkflowResult
from alphaapollo.workflows.config import (
    RunConfig,
    compose_config_mapping,
    load_workflow_config,
    parse_run_config,
)
from alphaapollo.workflows.run import run as run_workflow
from alphaapollo.workflows.setup.composition import validate_composition_config
from examples.math import register_math_verifiers
from examples.math.run_metrics import (
    agent_results,
    agent_seconds,
    codex_version,
    tool_call_activity,
    tool_call_count,
    unique_run_id,
    usage,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_REGINA_TOOL_IDS = frozenset({"regina_inspect", "regina_propose_or_apply"})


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
        return (
            REPOSITORY_ROOT
            / "examples"
            / "basic"
            / "replay"
            / "bundles"
            / "math"
            / self.bundle
            / "run-data.js"
        )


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
        MathTask(
            "knot-simplification",
            "knot_simplification",
            "regina-monster-knot-simplification",
            "knot_verifier",
            "knot-simplification",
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
    runtime_options["model"] = model or os.environ.get(
        "ALPHAAPOLLO_MODEL", runtime_options["model"]
    )
    if raw["runtimes"]["solver"]["type"] == "external":
        runtime_options["workspace_root"] = str(workspace_root)
        runtime_options["reuse_workspace"] = True
        runtime_options["keep_workspaces"] = keep_workspaces
        session_options = runtime_options.setdefault("session", {})
        if agent_timeout_s is not None:
            session_options["timeout_s"] = agent_timeout_s
        # Keep the external session and runtime identities synchronized,
        # including when ALPHAAPOLLO_MODEL supplies the runtime override.
        session_options["model"] = runtime_options["model"]
    else:
        backend_options = runtime_options["backend"]["options"]
        backend_options["base_url"] = os.environ.get(
            "ALPHAAPOLLO_BASE_URL", backend_options["base_url"]
        )
        backend_options["api_key"] = os.environ.get(
            "ALPHAAPOLLO_API_KEY", backend_options.get("api_key", "EMPTY")
        )
        if agent_timeout_s is not None:
            backend_options["timeout"] = agent_timeout_s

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
    runtime = config.runtimes["solver"]
    required_tool_calls = _require_direct_tool_use(retained, task.required_tool)
    payload["run"].update(
        {
            "run_id": run_id,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": str(runtime.options["model"]),
            "runtime_type": runtime.type,
            "reasoning_effort": _reasoning_effort(config),
            "codex_cli": codex_version() if runtime.type == "external" else None,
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
    if task.name == "knot-simplification":
        _record_knot_tool_activity(payload, retained)
        _validate_knot_result(payload, retained)
    evidence_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if publish_path is not None:
        if task.name == "knot-simplification":
            _validate_knot_publication(payload, retained)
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


def _validate_knot_result(payload: dict[str, Any], retained: tuple[Any, ...]) -> None:
    """Reject a normal-looking knot result whose trusted replay record is incomplete."""

    run = payload.get("run")
    cases = payload.get("cases")
    if not isinstance(run, dict) or not isinstance(cases, list) or len(cases) != 1:
        raise RuntimeError("knot result omitted its trusted run or case record")
    iterations = run.get("iterations")
    solutions = cases[0].get("solutions") if isinstance(cases[0], dict) else None
    round_budget = run.get("round_budget")
    if isinstance(round_budget, bool) or not isinstance(round_budget, int) or round_budget < 1:
        raise RuntimeError("knot result omitted its trusted round budget")
    if not isinstance(iterations, list) or len(iterations) != round_budget:
        raise RuntimeError("knot result does not contain the configured optimization rounds")
    if len(retained) != round_budget:
        raise RuntimeError("knot result does not match the Agent invocation count")
    if not isinstance(solutions, list) or len(solutions) != round_budget + 1:
        raise RuntimeError("knot result does not contain one solution record per round")

    valid_replays = sum(isinstance(row, dict) and row.get("valid") is True for row in iterations)
    invalid_rounds = round_budget - valid_replays
    if run.get("optimization_rounds") != round_budget:
        raise RuntimeError("knot result reported the wrong optimization-round count")
    if run.get("valid_replays") != valid_replays or run.get("invalid_rounds") != invalid_rounds:
        raise RuntimeError("knot result reported inconsistent replay counts")
    if valid_replays == 0:
        raise RuntimeError("knot result contains no successful trusted certificate replay")

    for expected, (iteration, solution) in enumerate(
        zip(iterations, solutions[1:], strict=True),
        start=1,
    ):
        if (
            not isinstance(iteration, dict)
            or not isinstance(solution, dict)
            or iteration.get("iteration") != expected
            or solution.get("iteration") != expected
        ):
            raise RuntimeError("knot result iteration records are misaligned")
        candidate = solution.get("candidate")
        if iteration.get("valid") is True:
            if not isinstance(candidate, dict):
                raise RuntimeError(f"knot round {expected} is valid but omitted its candidate")
        elif candidate is not None:
            raise RuntimeError(f"knot round {expected} is invalid but retained a candidate")


def _validate_knot_publication(payload: dict[str, Any], retained: tuple[Any, ...]) -> None:
    """Refuse to label a deterministic or partial trace as the model demo."""

    _validate_knot_result(payload, retained)
    round_budget = payload["run"]["round_budget"]
    if round_budget < 6:
        raise RuntimeError("knot publication requires at least six model invocations")
    if len(retained) != round_budget:
        raise RuntimeError("knot publication does not match the configured round budget")
    activity = tool_call_activity(retained)
    for row, result in zip(activity, retained, strict=True):
        index = row["iteration"]
        unexpected = sorted(
            {
                call.name
                for turn in result.turns
                for call in turn.generation_response.tool_calls
                if call.name not in _REGINA_TOOL_IDS
            }
        )
        if unexpected:
            raise RuntimeError(f"knot round {index} used non-Regina tools: {unexpected}")
        if row["successful_tool_calls"] < 1:
            raise RuntimeError(f"knot round {index} has no successful executed Regina tool call")
        if row["unmatched_tool_calls"]:
            raise RuntimeError(f"knot round {index} has unmatched tool-call evidence")
    rounds = payload.get("run", {}).get("iterations", [])
    all_solutions = payload.get("cases", [{}])[0].get("solutions", [])
    solutions = all_solutions[1:]
    if (
        len(rounds) != round_budget
        or len(solutions) != round_budget
        or len(all_solutions) != round_budget + 1
    ):
        raise RuntimeError("knot publication requires one trusted record per configured round")
    provenance = _knot_certificate_provenance(solutions, retained)
    for row in provenance:
        if row["certificate_tool_trace_matched"] is False:
            raise RuntimeError(
                f"knot round {row['iteration']} certificate does not match same-round "
                "Agent-observed Regina apply results"
            )
    initial = all_solutions[0].get("best") or {}
    final = all_solutions[-1].get("best") or {}
    initial_crossings = initial.get("crossing_count")
    final_crossings = final.get("crossing_count")
    if (
        not isinstance(initial_crossings, int)
        or isinstance(initial_crossings, bool)
        or not isinstance(final_crossings, int)
        or isinstance(final_crossings, bool)
        or final_crossings >= initial_crossings
    ):
        raise RuntimeError("knot publication requires a trusted retained improvement")


def _record_knot_tool_activity(payload: dict[str, Any], retained: tuple[Any, ...]) -> None:
    """Attach execution-authoritative Regina counts to the model-run evidence."""

    activity = tool_call_activity(retained)
    iterations = payload.get("run", {}).get("iterations", [])
    if len(iterations) != len(activity):
        raise RuntimeError("knot tool activity does not match Verifier iteration count")
    for iteration, row in zip(iterations, activity, strict=True):
        if iteration.get("iteration") != row["iteration"]:
            raise RuntimeError("knot tool activity is not aligned with Verifier iterations")
        iteration.update({key: value for key, value in row.items() if key != "iteration"})
    run = payload["run"]
    for key in (
        "tool_call_attempts",
        "executed_tool_calls",
        "successful_tool_calls",
        "failed_tool_calls",
        "refused_tool_calls",
        "unmatched_tool_calls",
    ):
        run[key] = sum(row[key] for row in activity)
    solutions = payload.get("cases", [{}])[0].get("solutions", [])[1:]
    provenance = _knot_certificate_provenance(solutions, retained)
    for iteration, row in zip(iterations, provenance, strict=True):
        iteration.update({key: value for key, value in row.items() if key != "iteration"})
    run["submitted_certificate_steps"] = sum(
        row["submitted_certificate_steps"] for row in provenance
    )
    run["matched_certificate_steps"] = sum(row["matched_certificate_steps"] for row in provenance)


def _knot_certificate_provenance(
    solutions: list[Any],
    retained: tuple[Any, ...],
) -> tuple[dict[str, Any], ...]:
    if len(solutions) != len(retained):
        raise RuntimeError("knot solutions do not align with model invocations")
    rows: list[dict[str, Any]] = []
    for iteration, (solution, result) in enumerate(zip(solutions, retained, strict=True), start=1):
        expected = _trusted_candidate_steps(solution, iteration=iteration)
        actual = _successful_knot_apply_steps(result)
        matched = _ordered_match_count(expected, actual)
        rows.append(
            {
                "iteration": iteration,
                "submitted_certificate_steps": 0 if expected is None else len(expected),
                "matched_certificate_steps": matched,
                "certificate_tool_trace_matched": None
                if expected is None
                else matched == len(expected),
            }
        )
    return tuple(rows)


def _trusted_candidate_steps(solution: Any, *, iteration: int) -> list[dict[str, Any]] | None:
    if not isinstance(solution, Mapping):
        raise RuntimeError(f"knot round {iteration} solution evidence is not an object")
    candidate = solution.get("candidate")
    if candidate is None:
        if solution.get("status") != "invalid":
            raise RuntimeError(f"knot round {iteration} omitted a non-invalid candidate")
        return None
    if not isinstance(candidate, Mapping):
        raise RuntimeError(f"knot round {iteration} candidate evidence is not an object")
    moves = candidate.get("moves")
    trace = candidate.get("trace")
    if not isinstance(moves, list) or not moves:
        raise RuntimeError(f"knot round {iteration} candidate has no certificate moves")
    if not isinstance(trace, list) or len(trace) != len(moves) + 1:
        raise RuntimeError(f"knot round {iteration} candidate trace is not step-aligned")
    steps: list[dict[str, Any]] = []
    for index, move in enumerate(moves):
        before = trace[index]
        after = trace[index + 1]
        before_state = before.get("state") if isinstance(before, Mapping) else None
        after_state = after.get("state") if isinstance(after, Mapping) else None
        if (
            not isinstance(move, Mapping)
            or not isinstance(before_state, Mapping)
            or not isinstance(after_state, Mapping)
        ):
            raise RuntimeError(f"knot round {iteration} candidate step {index + 1} is malformed")
        steps.append(
            {
                "move": dict(move),
                "before_digest": before_state.get("digest"),
                "after_digest": after_state.get("digest"),
                "after_state": dict(after_state),
            }
        )
    return steps


def _successful_knot_apply_steps(result: Any) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for turn in result.turns:
        calls = tuple(turn.generation_response.tool_calls)
        metadata = turn.environment_transition.metadata
        request = metadata.get("tool_request")
        response = metadata.get("tool_response")
        record = metadata.get("tool_record")
        if not all(isinstance(value, Mapping) for value in (request, response, record)):
            continue
        assert isinstance(request, Mapping)
        assert isinstance(response, Mapping)
        assert isinstance(record, Mapping)
        matching_calls = [
            call
            for call in calls
            if call.name == "regina_propose_or_apply"
            and call.id == request.get("call_id") == response.get("call_id")
        ]
        if len(matching_calls) != 1:
            continue
        if (
            request.get("tool_id") != "regina_propose_or_apply"
            or response.get("tool_id") != "regina_propose_or_apply"
        ):
            continue
        if record.get("tool_id") != "regina_propose_or_apply":
            continue
        if response.get("exit_code") != 0 or record.get("exit_code") != 0:
            continue
        arguments = request.get("arguments")
        if not isinstance(arguments, Mapping) or arguments.get("mode") != "apply":
            continue
        if record.get("args") != arguments or record.get("stdout") != response.get("stdout"):
            continue
        stdout = response.get("stdout")
        if not isinstance(stdout, str):
            continue
        try:
            envelope = json.loads(stdout)
        except (json.JSONDecodeError, ValueError):
            continue
        tool_result = envelope.get("result") if isinstance(envelope, Mapping) else None
        if not isinstance(tool_result, Mapping) or envelope.get("ok") is not True:
            continue
        before_state = arguments.get("state")
        move = arguments.get("move")
        result_move = tool_result.get("move")
        after_state = tool_result.get("after_state")
        receipt = tool_result.get("receipt")
        if not all(
            isinstance(value, Mapping)
            for value in (before_state, move, result_move, after_state, receipt)
        ):
            continue
        assert isinstance(before_state, Mapping)
        assert isinstance(move, Mapping)
        assert isinstance(result_move, Mapping)
        assert isinstance(after_state, Mapping)
        assert isinstance(receipt, Mapping)
        if dict(move) != dict(result_move):
            continue
        before_digest = before_state.get("digest")
        after_digest = after_state.get("digest")
        input_state_digest = tool_result.get("input_state_digest", receipt.get("before_digest"))
        if (
            input_state_digest != before_digest
            or receipt.get("operation") != move.get("operation")
            or receipt.get("before_digest") != before_digest
            or receipt.get("after_digest") != after_digest
        ):
            continue
        steps.append(
            {
                "move": dict(move),
                "before_digest": before_digest,
                "after_digest": after_digest,
                "after_state": dict(after_state),
            }
        )
    return steps


def _ordered_match_count(
    expected: list[dict[str, Any]] | None,
    actual: list[dict[str, Any]],
) -> int:
    if expected is None:
        return 0
    matched = 0
    for step in actual:
        if matched < len(expected) and step == expected[matched]:
            matched += 1
    return matched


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
    elif task.name == "knot-simplification":
        from examples.math.knot_simplification.problem import write_demo_javascript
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
