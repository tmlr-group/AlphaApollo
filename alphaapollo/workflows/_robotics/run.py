# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Workflow composition and persistence adapters for robotics evaluation.

This module reads configuration and prepared data, resolves concrete resources,
and delegates evaluation semantics to :mod:`alphaapollo.reasoning.robotics`.
It owns file-system identity, cache files, and report rendering; it does not
decide how an Episode is executed, retried, validated, or scored.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends import (
    libero,
    liberopro,
    robocasa,
    robomme,
    validate_libero_task,
    validate_robocasa_task,
)
from alphaapollo.reasoning.robotics import (
    EpisodeSpec,
    RoboticsEvaluator,
    RoboticsRunManifest,
)
from alphaapollo.reasoning.robotics.manifests import robot_episode_fingerprint
from alphaapollo.reasoning.robotics.planning import (
    EvaluationCoverage,
    EvaluationPlanRequest,
    PlanConfigurationError,
    PreparedRobotRow,
    PreparedRobotRowError,
    build_episode_plan,
)
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    evaluation_profile_digest,
)
from alphaapollo.workflows.data import (
    InputDataError,
    load_prepared_inputs,
)
from alphaapollo.workflows.data import validate_inputs as _validate_injected_inputs
from alphaapollo.workflows.records import (
    RunRecord,
    WorkflowInput,
    load_run_record,
    write_robot_episode_evidence,
    write_robotics_run_manifest,
    write_run_record,
)
from alphaapollo.workflows.report import build_report, format_report_markdown
from alphaapollo.workflows.resources import (
    compose_robotics_evaluation_resources,
)


def build_robotics_episode_plan(
    config: RunConfig,
    inputs: Sequence[WorkflowInput],
    *,
    driver_identity: str,
    run_manifest_digest: str = "0" * 64,
    formal_execution: bool = False,
) -> tuple[EpisodeSpec, ...]:
    """Adapt Workflow inputs and delegate Episode scheduling to Reasoning."""

    if config.execution.mode != "robotics_evaluation":
        raise ConfigError("robotics Episode planning requires execution.mode=robotics_evaluation")
    profile = config.evaluation_profile
    coverage = config.execution.coverage
    run_id = config.execution.run_id
    requested_scope = config.execution.scope
    assert (
        profile is not None
        and coverage is not None
        and run_id is not None
        and requested_scope is not None
    )
    backend_config = config.environment.options.get("backend")
    task_validator = None
    if isinstance(backend_config, Mapping):
        backend_type = backend_config.get("type")
        options = backend_config.get("options", {})
        uses_harness = backend_type == "harness" or (
            backend_type == "remote"
            and isinstance(options, Mapping)
            and options.get("adapter") == "harness"
        )
        if uses_harness:
            task_validator = {
                "libero": libero.validate,
                "liberopro": liberopro.validate,
                "robomme": robomme.validate,
                "robocasa": robocasa.validate,
            }.get(profile.benchmark)
        else:
            if backend_type == "remote":
                backend_type = profile.benchmark
            task_validator = {
                "libero": validate_libero_task,
                "liberopro": validate_libero_task,
                "robomme": robomme.validate,
                "robocasa": validate_robocasa_task,
            }.get(backend_type)
    try:
        rows = tuple(
            PreparedRobotRow.from_task_payload(
                input_id=item.input_id,
                problem=item.problem,
                task_payload=item.task_payload,
                row_index=row_index,
            )
            for row_index, item in enumerate(_validate_injected_inputs(inputs))
        )
        return build_episode_plan(
            EvaluationPlanRequest(
                run_id=run_id,
                requested_scope=requested_scope,
                profile=profile,
                coverage=EvaluationCoverage(
                    suites=coverage.suites,
                    tasks=coverage.tasks,
                    rollouts=coverage.rollouts,
                ),
                rows=rows,
                driver_identity=driver_identity,
                run_manifest_digest=run_manifest_digest,
                formal_execution=formal_execution,
                task_validator=task_validator,
            )
        )
    except PreparedRobotRowError as exc:
        raise InputDataError(str(exc)) from exc
    except PlanConfigurationError as exc:
        raise ConfigError(str(exc)) from exc


def _robotics_episode_fingerprint(spec: EpisodeSpec) -> str:
    fingerprint = robot_episode_fingerprint(spec.to_dict())
    if fingerprint is None:
        raise RuntimeError("EpisodeSpec did not produce a stable JSON fingerprint")
    return fingerprint


def _robotics_source_digest() -> str | None:
    """Digest the installed AlphaApollo source that can implement evaluation."""

    package_root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    try:
        sources = sorted(
            path
            for path in package_root.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix not in {".pyc", ".pyo"}
        )
        for source in sources:
            relative = source.relative_to(package_root).as_posix().encode("utf-8")
            content = source.read_bytes()
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    except OSError:
        return None
    return digest.hexdigest()


def _robotics_evaluator_identity() -> str:
    """Capture one honest, content-sensitive evaluator identity for resume."""

    source_digest = _robotics_source_digest()
    if source_digest is None:
        return f"unavailable:{uuid.uuid4().hex}"

    repository = Path(__file__).resolve().parents[3]
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            [
                "git",
                "status",
                "--porcelain=v1",
                "--untracked-files=all",
                "--",
                "alphaapollo",
            ],
            cwd=repository,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return f"git:unavailable:source:{source_digest}"
    if not revision:
        return f"git:unavailable:source:{source_digest}"
    state = "dirty" if status else "clean"
    return f"git:{revision}:{state}:source:{source_digest}"


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_json(item) for item in value]
    return value


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        _plain_json(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _materialized_robotics_input_digest(inputs: Sequence[WorkflowInput]) -> str:
    return _canonical_sha256(
        [
            {
                "input_id": item.input_id,
                "problem": item.problem,
                "metadata": item.metadata,
                "task_payload": item.task_payload,
            }
            for item in inputs
        ]
    )


def _prepared_dataset_root(config: RunConfig) -> Path:
    paths = [config.dataset.path.resolve()]
    if config.dataset.task_payload_path is not None:
        paths.append(config.dataset.task_payload_path.resolve())
    try:
        common = Path(os.path.commonpath([str(path) for path in paths]))
    except ValueError as exc:
        raise InputDataError(
            "robotics public and private dataset files must belong to one prepared build"
        ) from exc
    if common.is_file():
        common = common.parent
    for candidate in (common, *common.parents):
        if (candidate / "manifest.json").is_file():
            return candidate
    raise InputDataError(
        "real robotics evaluation requires public/private files from a prepared dataset "
        "directory containing manifest.json"
    )


def _robotics_dataset_identity(
    config: RunConfig,
    inputs: Sequence[WorkflowInput],
    *,
    injected: bool,
) -> dict[str, Any]:
    """Resolve a location-free, integrity-checked identity for scheduled rows."""

    materialized_digest = _materialized_robotics_input_digest(inputs)
    assert config.driver is not None
    if config.driver.type == "fake":
        return {
            "type": "diagnostic_fixture",
            "input_mode": "injected" if injected else "configured",
            "rows": len(inputs),
            "materialized_sha256": materialized_digest,
        }

    if config.dataset.task_payload_path is None:
        raise InputDataError(
            "real robotics evaluation requires dataset.task_payload_path from the same "
            "prepared dataset build"
        )
    from alphaapollo.data_preprocess import open_dataset, read_manifest

    root = _prepared_dataset_root(config)
    try:
        prepared = open_dataset(root)
        manifest = read_manifest(prepared.manifest_path)
    except (OSError, ValueError) as exc:
        raise InputDataError(f"could not verify prepared robotics dataset: {exc}") from exc

    public_path = config.dataset.path.resolve()
    private_path = config.dataset.task_payload_path.resolve()
    matching_splits = [
        name
        for name, candidate in prepared.public_splits.items()
        if candidate.resolve() == public_path
        and prepared.private_splits[name].resolve() == private_path
    ]
    if config.dataset.split is not None:
        matching_splits = [name for name in matching_splits if name == config.dataset.split]
    if len(matching_splits) != 1:
        raise InputDataError(
            "dataset.path and dataset.task_payload_path must name one matching public/private "
            "split declared by the prepared dataset manifest"
        )
    split_name = matching_splits[0]
    split = manifest.splits[split_name]

    if injected:
        configured = load_prepared_inputs(config)
        if _materialized_robotics_input_digest(configured) != materialized_digest:
            raise InputDataError(
                "injected real robotics inputs do not match the integrity-checked configured "
                "prepared dataset split"
            )

    manifest_payload = manifest.model_dump(mode="json")
    output_format = getattr(manifest.output_format, "value", manifest.output_format)
    return {
        "type": "prepared_dataset",
        "manifest_schema_version": manifest.schema_version,
        "row_schema_version": manifest.row_schema_version,
        "dataset_name": manifest.dataset_name,
        "dataset_version": manifest.dataset_version,
        "build_id": manifest.build_id,
        "builder_name": manifest.builder_name,
        "builder_version": manifest.builder_version,
        "source_revision": manifest.source_revision,
        "source_fingerprint": manifest.source_fingerprint,
        "output_format": str(output_format),
        "split": split_name,
        "rows": split.rows,
        "public_sha256": split.public_sha256,
        "private_sha256": split.private_sha256,
        "manifest_sha256": _canonical_sha256(manifest_payload),
        "materialized_sha256": materialized_digest,
    }


def _robotics_schedule(
    episodes: Sequence[EpisodeSpec],
) -> tuple[tuple[str, str, str, int, int, int], ...]:
    return tuple(
        (
            spec.episode_id,
            spec.suite,
            spec.task_uid,
            spec.task_index,
            spec.rollout_index,
            spec.initial_state_index,
        )
        for spec in episodes
    )


def _robotics_schedule_identity(
    config: RunConfig,
    episodes: Sequence[EpisodeSpec],
) -> dict[str, Any]:
    coverage = config.execution.coverage
    assert coverage is not None and config.execution.run_id is not None
    schedule = _robotics_schedule(episodes)
    return {
        "run_id": config.execution.run_id,
        "coverage": {
            "suites": list(coverage.suites),
            "tasks": coverage.tasks,
            "rollouts": coverage.rollouts,
        },
        "tasks": [
            {
                "suite": suite,
                "task_uid": task_uid,
                "task_index": task_index,
            }
            for suite, task_uid, task_index in sorted(
                {(item[1], item[2], item[3]) for item in schedule}
            )
        ],
        "episode_count": len(schedule),
        "schedule_sha256": _canonical_sha256(schedule),
    }


def _reject_existing_real_robotics_artifacts(root: Path, *, report_name: str) -> None:
    candidates = [
        root / "run_manifest.json",
        root / "episodes",
        root / report_name,
        root / "report.md",
        # A journal left by an earlier run is recovered when the new run
        # declares the same run_id, so it is run state like the rest.
        root / "workflow-memory.jsonl",
    ]
    existing = [
        candidate.relative_to(root).as_posix() for candidate in candidates if candidate.exists()
    ]
    if existing:
        raise ConfigError(
            "real robotics evaluation requires a fresh output directory; "
            f"existing run artifacts: {', '.join(existing)}"
        )


def _run_robotics_evaluation_replica(
    normalized: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
    workdir: str | Path | None = None,
    resume: bool | None = None,
    replica_index: int | None = None,
    selection: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run one replica or diagnostic task shard under its complete manifest.

    The public router owns ensemble selection. Parallel workers may select
    complete task groups while retaining parent schedule identities.
    """

    profile = normalized.evaluation_profile
    assert profile is not None and normalized.driver is not None
    root = Path(workdir or normalized.output.directory)
    should_resume = normalized.execution.resume if resume is None else resume
    if normalized.driver.type != "fake":
        if should_resume:
            raise ConfigError("real robotics evaluation does not support resume")
        report_name = normalized.scoring.report_name if normalized.scoring else "report.json"
        _reject_existing_real_robotics_artifacts(root, report_name=report_name)

    injected = inputs is not None
    materialized = (
        load_prepared_inputs(normalized) if inputs is None else _validate_injected_inputs(inputs)
    )
    provisional_episodes = build_robotics_episode_plan(
        normalized,
        materialized,
        driver_identity="pending-run-manifest",
    )
    if selection is not None:
        if normalized.execution.scope != "diagnostic" or should_resume:
            raise ConfigError("episode selection requires diagnostic scope and resume=false")
        if isinstance(selection, (str, bytes)) or not isinstance(selection, Sequence):
            raise ConfigError("episode selection must be a sequence of episode IDs")
        selected = tuple(selection)
        if not selected or any(not isinstance(item, str) for item in selected):
            raise ConfigError("episode selection must contain episode IDs")
        if len(set(selected)) != len(selected):
            raise ConfigError("episode selection contains duplicate IDs")
        unknown = set(selected) - {spec.episode_id for spec in provisional_episodes}
        if unknown:
            raise ConfigError(f"episode selection contains unknown IDs: {sorted(unknown)}")
    if profile.initial_state_selection == "task_stream":
        if should_resume:
            raise ConfigError(
                "RoboCasa task_stream cannot resume without restoring simulator RNG state"
            )
        if selection is not None:
            selected_ids = set(selection)
            selected_tasks = {
                spec.task_uid for spec in provisional_episodes if spec.episode_id in selected_ids
            }
            if any(
                spec.task_uid in selected_tasks and spec.episode_id not in selected_ids
                for spec in provisional_episodes
            ):
                raise ConfigError(
                    "RoboCasa task_stream selection must contain complete task groups"
                )
    dataset_identity = _robotics_dataset_identity(
        normalized,
        materialized,
        injected=injected,
    )
    evaluator_identity = _robotics_evaluator_identity()
    schedule_identity = _robotics_schedule_identity(normalized, provisional_episodes)

    resource_options = {} if replica_index is None else {"workflow_replica_index": replica_index}
    with compose_robotics_evaluation_resources(
        normalized, root=root, **resource_options
    ) as resources:
        manifest = RoboticsRunManifest(
            requested_scope=normalized.execution.scope or "diagnostic",
            profile={
                "profile_id": profile.profile_id,
                "profile_digest": evaluation_profile_digest(profile),
                "resolved": asdict(profile),
            },
            dataset=dataset_identity,
            evaluator={"identity": evaluator_identity},
            schedule=schedule_identity,
            adapter=resources.adapter_identity,
            deployment=resources.deployment_identity,
            backend=resources.backend_identity,
            method=resources.method,
        )
        try:
            run_identity = write_robotics_run_manifest(
                root / "run_manifest.json",
                manifest,
                allow_existing=normalized.driver.type == "fake",
            )
        except ValueError as exc:
            raise ConfigError(f"could not publish robotics RunManifest: {exc}") from exc

        driver_identity = manifest.method_identity
        formal_execution = (
            normalized.execution.scope == "formal" and resources.checkpoint_identity_verified
        )
        episodes = tuple(
            replace(
                spec,
                requested_scope=normalized.execution.scope or "diagnostic",
                formal_scope=formal_execution and profile.suite(spec.suite).formal_score,
                run_manifest_digest=run_identity,
                driver_identity=driver_identity,
            )
            for spec in provisional_episodes
        )
        formal_suites = profile.formal_suite_names if formal_execution else ()

        if episodes:
            from alphaapollo.reasoning.robotics.sharding import EpisodePlan

            plan = EpisodePlan(episodes)
            sidecar = {
                "version": 1,
                "digest": plan.digest,
                "evaluator_identity": evaluator_identity,
                "episodes": [spec.to_dict() for spec in episodes],
            }
            pending = root / "plan.json.tmp"
            pending.write_text(json.dumps(sidecar, indent=2, allow_nan=False), encoding="utf-8")
            pending.replace(root / "plan.json")

        positions = {spec.episode_id: index for index, spec in enumerate(episodes)}

        def episode_cache_context(
            index: int,
            spec: EpisodeSpec,
        ) -> tuple[Any, str, Path, Path]:
            suite = profile.suite(spec.suite)
            fingerprint = _robotics_episode_fingerprint(spec)
            cache_key = _canonical_sha256(
                {
                    "run_manifest_digest": run_identity,
                    "episode_fingerprint": fingerprint,
                }
            )
            episode_root = root / "episodes" / cache_key
            return suite, fingerprint, episode_root / "result.json", episode_root / "episode.json"

        def load_cached(index: int, spec: EpisodeSpec) -> RunRecord | None:
            index = positions[spec.episode_id]
            suite, fingerprint, result_path, evidence_path = episode_cache_context(index, spec)
            if not should_resume:
                return None
            return load_run_record(
                result_path,
                problem_id=spec.episode_id,
                identity_digest=run_identity,
                fingerprint=fingerprint,
                evaluator_identity=evaluator_identity,
                expected_trajectory_location=evidence_path,
                expected_problem_index=index,
                expected_suite_task_count=suite.task_count,
                expected_rollouts_per_task=profile.rollouts_per_task,
                expected_formal_suites=tuple(formal_suites),
            )

        def persist(
            index: int,
            spec: EpisodeSpec,
            result: object,
            elapsed_seconds: Callable[[], float],
        ) -> RunRecord:
            from alphaapollo.workflows.scoring import robotics_episode_to_run_record

            index = positions[spec.episode_id]
            suite, fingerprint, result_path, evidence_path = episode_cache_context(index, spec)
            evidence_digest = write_robot_episode_evidence(
                evidence_path,
                result,
                evaluator_identity=evaluator_identity,
            )
            record = robotics_episode_to_run_record(
                result,
                problem_index=index,
                suite_task_count=suite.task_count,
                rollouts_per_task=profile.rollouts_per_task,
                formal_suites=formal_suites,
                evidence_digest=evidence_digest,
                trajectory_location=evidence_path,
                wall_seconds=elapsed_seconds(),
            )
            write_run_record(
                result_path,
                record,
                identity_digest=run_identity,
                fingerprint=fingerprint,
                evaluator_identity=evaluator_identity,
                error=getattr(result, "error", None),
            )
            return record

        records = RoboticsEvaluator[RunRecord](
            method=resources.evaluation_method,  # type: ignore[arg-type]
            activate_backend=resources.activate_backend,  # type: ignore[arg-type]
            load_cached=load_cached,
            persist=persist,  # type: ignore[arg-type]
            fatal_error=lambda: resources.fatal_error,
            invalid_episode_retries=profile.invalid_episode_retries,
            numpy_seed=profile.numpy_seed,
        ).evaluate(
            episodes
            if selection is None
            else tuple(spec for spec in episodes if spec.episode_id in set(selection))
        )

    schedule = _robotics_schedule(episodes)
    report = build_report(
        records,
        model=driver_identity,
        config_digest=run_identity,
        seed_base=profile.simulator_seed,
        k=profile.rollouts_per_task,
        code_sha=evaluator_identity,
        decoding={
            "prediction_horizon": profile.prediction_horizon,
            "replan_steps": profile.replan_steps,
        },
        robotics_schedule=schedule,
    )
    report_name = normalized.scoring.report_name if normalized.scoring else "report.json"
    (root / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "report.md").write_text(format_report_markdown(report), encoding="utf-8")
    return report
