"""Independent Robotics Workflow replicas, selected by the shared voting policy.

Each replica is a complete, independently persisted evaluation run. Selection
references an actual episode; it never combines actions from separate simulators
or replaces an episode's oracle verdict with a vote. Episodes without eligible
text remain recorded even when the ensemble cannot select a candidate.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from alphaapollo.reasoning.verification.answers.declared import (
    declared_answer_key,
    extract_declared_answer,
)
from alphaapollo.records._json import _thaw_json
from alphaapollo.records.workflow.models import WorkflowInput
from alphaapollo.workflows.config import ConfigError
from alphaapollo.workflows.selection import majority_vote
from alphaapollo.workflows.setup.robotics.config import RoboticsRunConfig
from alphaapollo.workflows.setup.robotics.config import robotics_config_digest as config_digest
from alphaapollo.workflows.setup.robotics.records import load_run_record
from alphaapollo.workflows.setup.robotics.report import format_report_markdown


def _vote_key(output: Mapping[str, Any], selection_key: str) -> object | None:
    # Same keys as the shared selector, applied to its durable output projection.
    if output["kind"] == "agent":
        text, kind = output["final_text"].strip(), "agent"
    else:
        if output["verdict"] != "pass":
            return None
        text, kind = output["candidate"].strip(), "verification-candidate"
    if not text:
        return None
    if selection_key == "exact_text":
        return (f"{kind}-text", text)
    answer = extract_declared_answer(text)
    return None if answer is None else (f"{kind}-answer", declared_answer_key(answer))


def _replica_config(config: RoboticsRunConfig, index: int, root: Path) -> RoboticsRunConfig:
    assert config.workflow is not None
    options = _thaw_json(config.environment.options)
    options["artifact_root"] = str(Path(options["artifact_root"]) / f"replica-{index}")
    backend_options = options["backend"].get("options", {})
    if backend_options.get("record_dir"):
        backend_options["record_dir"] = str(
            Path(backend_options["record_dir"]) / f"replica-{index}"
        )
    return replace(
        config,
        environment=replace(config.environment, options=options),
        execution=replace(config.execution, run_id=f"{config.execution.run_id}:replica-{index}"),
        output=replace(config.output, directory=root),
    )


def _replica_episodes(root: Path) -> list[dict[str, Any]]:
    episodes = []
    for path in root.glob("episodes/*/result.json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        record = load_run_record(
            path,
            problem_id=raw["problem_id"],
            identity_digest=raw["config_digest"],
            fingerprint=raw["problem_fingerprint"],
            evaluator_identity=raw["evaluator_identity"],
            expected_trajectory_location=path.with_name("episode.json"),
            expected_problem_index=raw["problem_index"],
            expected_suite_task_count=raw["evaluation"]["suite_task_count"],
            expected_rollouts_per_task=raw["evaluation"]["rollouts_per_task"],
            expected_formal_suites=tuple(raw["evaluation"]["formal_suites"]),
        )
        if record is None:
            raise RuntimeError("Robotics ensemble replica has unverifiable episode evidence")
        if record.evaluation.validity != "VALID":
            raise RuntimeError("Robotics ensemble replica contains an invalid episode")
        trace = json.loads(path.with_name("episode.json").read_text(encoding="utf-8"))
        agent = trace["driver_attempts"][0]["decision"]["evidence"]["agent"]
        output = agent["workflow"]["output"]
        if output is None:
            raise RuntimeError("Robotics ensemble replica has no Workflow output")
        evaluation = record.evaluation
        episodes.append(
            {
                "problem_index": record.problem_index,
                "episode_id": record.problem_id,
                "task_uid": evaluation.task_uid,
                "rollout_index": evaluation.rollout_index,
                "initial_state_index": evaluation.initial_state_index,
                "correct": record.correct,
                "output": output,
                "evidence_digest": evaluation.evidence_digest,
                "evidence": str(path.with_name("episode.json").relative_to(root.parent.parent)),
                "usage": trace["driver_attempts"][0]["decision"]["usage"],
                "policy_steps": sum(
                    item["phase"] == "policy" and item["consumed"]
                    for item in trace["action_attempts"]
                ),
            }
        )
    return sorted(episodes, key=lambda episode: episode["problem_index"])


def _run_ensemble_replicas(
    config: RoboticsRunConfig,
    *,
    run_module: Any,
    root: Path,
    materialized: list[WorkflowInput],
    schedule: Sequence[Any],
    report: dict[str, Any],
    persist_index: Any,
) -> list[list[dict[str, Any]]]:
    assert config.workflow is not None and config.workflow.ensemble is not None
    attempts: list[list[dict[str, Any]]] = []
    for index in range(config.workflow.ensemble.replicas):
        replica_root = root / "replicas" / str(index)
        # Register the attempt before resource construction or execution:
        # failures can leave useful evidence before producing a valid row.
        replica_record: dict[str, Any] = {
            "index": index,
            "directory": str(replica_root.relative_to(root)),
            "status": "RUNNING",
        }
        report["replicas"].append(replica_record)
        persist_index()
        replica = _replica_config(config, index, replica_root)
        run_module._run_robotics_evaluation_replica(
            replica, inputs=materialized, resume=False, replica_index=index
        )
        manifest = json.loads((replica_root / "run_manifest.json").read_text())
        replica_record["method_identity"] = manifest["method_identity"]
        episodes = _replica_episodes(replica_root)
        if len(episodes) != len(schedule):
            raise RuntimeError("Robotics ensemble replica did not execute the full schedule")
        attempts.append(episodes)
        replica_record.update(status="COMPLETE", episodes=episodes)
        persist_index()
    return attempts


def _select_ensemble_episodes(
    ensemble: Any,
    schedule: Sequence[Any],
    attempts: Sequence[Sequence[dict[str, Any]]],
    report: dict[str, Any],
) -> None:
    report["total_attempts"] = sum(len(replica) for replica in attempts)
    report["total_policy_steps"] = sum(
        item["policy_steps"] for replica in attempts for item in replica
    )
    for ordinal, spec in enumerate(schedule):
        candidates = [replica[ordinal] for replica in attempts]
        expected = (spec.task_uid, spec.rollout_index, spec.initial_state_index)
        if any(
            (
                candidate["task_uid"],
                candidate["rollout_index"],
                candidate["initial_state_index"],
            )
            != expected
            for candidate in candidates
        ):
            raise RuntimeError("Robotics ensemble replica schedules do not match")
        if ensemble.strategy == "first":
            selected = candidates[0]
        else:
            eligible = [
                item
                for item in candidates
                if _vote_key(item["output"], ensemble.selection_key) is not None
            ]
            if not eligible:
                report["abstentions"].append(
                    {
                        "problem_index": candidates[0]["problem_index"],
                        "task_uid": spec.task_uid,
                        "rollout_index": spec.rollout_index,
                        "initial_state_index": spec.initial_state_index,
                        "reason": "no_eligible_candidates",
                    }
                )
                continue
            selected = majority_vote(
                eligible, key=lambda item: _vote_key(item["output"], ensemble.selection_key)
            )
        report["selections"].append(
            {
                **selected,
                "replica": next(i for i, item in enumerate(candidates) if item is selected),
            }
        )
    if report["abstentions"]:
        report["status"] = "PARTIAL_SELECTION" if report["selections"] else "NO_SELECTION"
    else:
        report["status"] = "COMPLETE"
    report["selected_successes"] = (
        sum(item["correct"] for item in report["selections"]) if report["selections"] else None
    )
    # An unselected episode is unmeasured, not an oracle failure. Neither
    # count it as zero nor inflate the rate by excluding it from the schedule.
    report["selected_success_rate"] = (
        None if report["abstentions"] else report["selected_successes"] / len(schedule)
    )


def run_robotics_ensemble(
    config: RoboticsRunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None,
    workdir: str | Path | None,
    resume: bool | None,
) -> dict[str, Any]:
    from alphaapollo.workflows.setup.robotics import run as run_module

    assert config.workflow is not None and config.workflow.ensemble is not None
    ensemble = config.workflow.ensemble
    if config.execution.resume if resume is None else resume:
        raise ConfigError("real robotics evaluation does not support resume")
    root = Path(workdir or config.output.directory)
    report_name = config.scoring.report_name if config.scoring else "report.json"
    run_module._reject_existing_real_robotics_artifacts(root, report_name=report_name)
    if (root / "replicas").exists() or (root / "ensemble.json").exists():
        raise ConfigError("Robotics ensemble requires fresh output directories")
    materialized = list(inputs) if inputs is not None else run_module.load_prepared_inputs(config)
    # Reject a malformed/empty schedule before any replica acquires resources.
    schedule = run_module.build_robotics_episode_plan(
        config, materialized, driver_identity="ensemble"
    )
    root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "type": "robotics_ensemble",
        "ensemble_schema_version": 2,
        "status": "RUNNING",
        "requested_scope": "diagnostic",
        "config_digest": config_digest(config),
        "strategy": ensemble.strategy,
        "selection_key": ensemble.selection_key,
        "replicas": [],
        "selections": [],
        "abstentions": [],
    }

    def persist_index() -> None:
        (root / "ensemble.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    persist_index()
    try:
        attempts = _run_ensemble_replicas(
            config,
            run_module=run_module,
            root=root,
            materialized=materialized,
            schedule=schedule,
            report=report,
            persist_index=persist_index,
        )
        _select_ensemble_episodes(ensemble, schedule, attempts, report)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if report["replicas"] and report["replicas"][-1]["status"] == "RUNNING":
            report["replicas"][-1].update(status="FAILED", error=error)
        report.update(status="FAILED", error=error)
        persist_index()
        raise
    persist_index()
    (root / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "report.md").write_text(format_report_markdown(report), encoding="utf-8")
    return report


def format_robotics_ensemble_report(report: Mapping[str, Any]) -> str:
    lines = [
        "# Robotics Workflow ensemble",
        "",
        f"Status: {report['status']}. Diagnostic independent attempts; no formal score.",
        f"Selection: {report['strategy']} ({report['selection_key']}).",
        f"Actual attempts: {report.get('total_attempts', 'unavailable')}; "
        f"policy steps across all replicas: {report.get('total_policy_steps', 'unavailable')}.",
    ]
    if report.get("error"):
        lines.extend(["", f"Error: {report['error']}"])
    abstentions = report.get("abstentions", ())
    if abstentions:
        lines.extend(
            [
                "",
                f"Selection incomplete: {len(abstentions)} scheduled episode(s) have no "
                "eligible candidate. Replica results and evidence are retained; the "
                "ensemble success rate is unavailable.",
            ]
        )
    lines.extend(
        [
            "",
            "| Replica | Status | Artifacts |",
            "| --- | --- | --- |",
        ]
    )
    lines.extend(
        f"| {item['index']} | {item['status']} | [directory]({item['directory']}/) |"
        for item in report["replicas"]
    )
    lines.extend(
        [
            "",
            "| Task | Rollout | Selected replica | Oracle success | Evidence |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    lines.extend(
        f"| {item['task_uid']} | {item['rollout_index']} | {item['replica']} | "
        f"{item['correct']} | [episode]({item['evidence']}) |"
        for item in report["selections"]
    )
    if abstentions:
        lines.extend(
            [
                "",
                "| Task | Rollout | Initial state | Selection outcome |",
                "| --- | --- | --- | --- |",
            ]
        )
        lines.extend(
            f"| {item['task_uid']} | {item['rollout_index']} | "
            f"{item['initial_state_index']} | {item['reason']} |"
            for item in abstentions
        )
    return "\n".join(lines) + "\n"
