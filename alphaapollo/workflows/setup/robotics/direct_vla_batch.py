"""Workflow orchestration and evidence projection for the Direct VLA batch process."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from alphaapollo.domains.robotics.execution import DIRECT_VLA_API_VERSION, DirectVLABatchError


def _verified_protocol_fields(episode: dict, metadata: dict) -> dict:
    """Validate requested protocol fields against the planned execution.

    ``source_revision`` and ``extra_episode_steps`` are optional protocol
    fields: consumers treat a missing value as the default (none, zero). When
    a consumer requests an explicit value, it must equal the value the plan
    will actually execute, and the batch result must return the verified value
    so an otherwise successful episode stays scoreable.
    """

    if "source_revision" in episode:
        planned = metadata.get("source_revision")
        if (
            not isinstance(episode["source_revision"], str)
            or not isinstance(planned, str)
            or planned != episode["source_revision"]
        ):
            raise ValueError("Diana and Apollo source revisions disagree")
    requested_extra = episode.get("extra_episode_steps", 0)
    planned_extra = metadata.get("extra_episode_steps", 0)
    if type(requested_extra) is not type(planned_extra) or requested_extra != planned_extra:
        raise ValueError("Diana and Apollo extra_episode_steps disagree")
    return {
        "extra_episode_steps": planned_extra,
        **(
            {"source_revision": metadata["source_revision"]} if "source_revision" in episode else {}
        ),
    }


_ROBODOJO_CASE_KEYS = frozenset(
    {
        "case_id",
        "task",
        "runtime_task",
        "variant",
        "replica_id",
        "rollout_index",
        "eval_seed",
        "layout_id",
        "reset_seed",
        "simulator_initial_seed",
        "policy_rng_seed",
    }
)

_EPISODE_IDENTITY_KEYS = ("benchmark", "suite", "task_name", "seed", "episode_index")


def _validate_matched_episode(spec, episode: dict, *, benchmark: str) -> dict:
    if (
        spec.reset_seed != episode.get("seed")
        or spec.policy_horizon != episode.get("horizon")
        or benchmark != episode.get("benchmark")
    ):
        raise ValueError("Diana and Apollo protocol parameters disagree")
    if episode.get("task_index", spec.task_index) != spec.task_index:
        raise ValueError("Diana and Apollo task indices disagree")
    metadata = dict(spec.task.backend_metadata)
    if "split" in episode and episode["split"] != metadata.get("split"):
        raise ValueError("Diana and Apollo scene splits disagree")
    if "asset_sha256" in episode and episode["asset_sha256"] != {
        "bddl": metadata.get("asset_bddl_sha256"),
        "init_states": metadata.get("asset_init_states_sha256"),
    }:
        raise ValueError("Diana and Apollo initial-state or BDDL assets disagree")
    if episode.get("benchmark") == "robodojo":
        if episode.get("protocol") != metadata.get("protocol"):
            raise ValueError("Diana and Apollo RoboDojo panels disagree")
        expected_case = episode.get("case")
        if (
            not isinstance(expected_case, dict)
            or not _ROBODOJO_CASE_KEYS.issubset(expected_case)
            or any(
                type(metadata.get("case", {}).get(key)) is not type(value)
                or metadata["case"][key] != value
                for key, value in expected_case.items()
            )
        ):
            raise ValueError("Diana and Apollo RoboDojo cases disagree")
    return _verified_protocol_fields(episode, metadata)


def _match_requested_episodes(
    request: dict, plan, *, benchmark: str
) -> dict[str, tuple[str, dict, dict]]:
    requested = {}
    for item in request["episodes"]:
        if not isinstance(item.get("task_id"), str) or not item["task_id"]:
            raise ValueError("Every requested episode needs a task_id")
        if item["task_id"] in requested:
            raise ValueError("Duplicate requested task_id")
        requested[item["task_id"]] = item["episode"]
    actual = {}
    for spec in plan:
        metadata = dict(spec.task.backend_metadata)
        key = (spec.suite, metadata["task_name"], spec.rollout_index)
        if key in actual:
            raise ValueError("Duplicate planned episode")
        actual[key] = spec
    matched = {}
    for task_id, episode in requested.items():
        key = (episode.get("suite"), episode.get("task_name"), episode.get("episode_index"))
        spec = actual.pop(key, None)
        if spec is None:
            raise ValueError("Diana episode differs from the configured Apollo schedule")
        verified = _validate_matched_episode(spec, episode, benchmark=benchmark)
        matched[spec.episode_id] = (task_id, episode, verified)
    if actual:
        raise ValueError("Apollo schedule contains episodes outside Diana's requested batch")
    return matched


def _project_finalized_episode(
    path: Path,
    *,
    directory: Path,
    episode: dict,
    verified: dict,
    evidence: dict,
    record: dict,
    profile_id: str,
) -> dict:
    native = evidence["result"]
    valid = native["validity"] == "VALID" and type(native["correct"]) is bool
    entry = {
        "schema_version": 2,
        **{key: episode.get(key) for key in _EPISODE_IDENTITY_KEYS},
        **verified,
        "completed": valid,
        "success": native["correct"] if valid else None,
        "stop_reason": ("native_success" if native["correct"] else "horizon") if valid else "error",
        "action_count": native["policy_steps"],
        "native_terminal_reason": native["terminal_reason"],
        "wall_seconds": record["wall_seconds"],
        "inference_count": len(evidence["driver_attempts"]),
        "error": native.get("error"),
        "evidence_path": str(path.relative_to(directory)),
        "profile_id": profile_id,
    }
    if episode["benchmark"] == "robodojo":
        native_outcome = (
            evidence["execution"]["boundaries"].get("robodojo", {}).get("native_outcome")
        )
        reset_info = (evidence.get("reset") or {}).get("info", {})
        selected = reset_info.get("native_reset", {}).get("metadata", {})
        entry.update(
            protocol=episode["protocol"],
            case=episode["case"],
            actual_case=selected.get("evaluation_case"),
            native_outcome=native_outcome,
        )
        if valid:
            entry["stop_reason"] = "native_terminal"
    return entry


def _collect_batch_results(
    directory: Path,
    matched: dict[str, tuple[str, dict, dict]],
    *,
    profile_id: str,
) -> tuple[dict[str, dict], list[str]]:
    remaining = dict(matched)
    results = {}
    unexpected = []
    for path in (directory / "run/episodes").glob("*/episode.json"):
        try:
            evidence = json.loads(path.read_text(encoding="utf-8"))
            episode_id = evidence["episode"]["episode_id"]
            record = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
            if episode_id not in remaining:
                unexpected.append(episode_id)
                continue
            task_id, episode, verified = remaining.pop(episode_id)
            results[task_id] = _project_finalized_episode(
                path,
                directory=directory,
                episode=episode,
                verified=verified,
                evidence=evidence,
                record=record,
                profile_id=profile_id,
            )
        except (OSError, ValueError, KeyError, TypeError):
            # An interrupted episode has no finalized evidence to project; it
            # keeps its explicit incomplete entry below.
            continue
    for task_id, episode, verified in remaining.values():
        results[task_id] = {
            "schema_version": 2,
            **{key: episode.get(key) for key in _EPISODE_IDENTITY_KEYS},
            **verified,
            "completed": False,
            "success": None,
            "stop_reason": "error",
            "action_count": 0,
            "native_terminal_reason": None,
            "wall_seconds": 0.0,
            "inference_count": 0,
            "error": "episode did not finalize before the batch ended",
            "evidence_path": None,
            "profile_id": profile_id,
        }
    return results, unexpected


def execute_request(request: dict, directory: Path) -> dict:
    from alphaapollo.workflows.data import load_prepared_inputs
    from alphaapollo.workflows.robotics import (
        build_robotics_episode_plan,
        load_configured_robotics,
        run_robotics_evaluation,
    )
    from alphaapollo.workflows.setup.robotics.native import configure_execution

    config = configure_execution(
        load_configured_robotics(request["config_path"]), request["concurrency"]
    )
    plan = build_robotics_episode_plan(
        config, load_prepared_inputs(config), driver_identity="pending-run-manifest"
    )
    matched = _match_requested_episodes(
        request, plan, benchmark=config.evaluation_profile.benchmark
    )
    config = replace(
        config,
        environment=replace(
            config.environment,
            options={
                **config.environment.options,
                "artifact_root": str(directory / "artifacts"),
            },
        ),
    )
    from alphaapollo.workflows.setup.robotics.native import policy_service

    failure: Exception | None = None
    try:
        with policy_service(config, directory) as attached:
            run_robotics_evaluation(attached, workdir=directory / "run", resume=False)
    except Exception as error:  # finalized episodes must stay readable past the failure
        failure = error
    results, unexpected = _collect_batch_results(
        directory, matched, profile_id=config.evaluation_profile.profile_id
    )
    complete = (
        failure is None and not unexpected and all(entry["completed"] for entry in results.values())
    )
    batch = {"api_version": DIRECT_VLA_API_VERSION, "completed": complete, "episodes": results}
    if complete:
        return batch
    if failure is not None:
        raise DirectVLABatchError(f"Direct VLA batch failed: {failure}", batch) from failure
    if unexpected:
        raise DirectVLABatchError(
            f"Direct VLA batch produced evidence outside the request: {unexpected}", batch
        )
    raise DirectVLABatchError("Direct VLA batch did not finalize every requested episode", batch)
