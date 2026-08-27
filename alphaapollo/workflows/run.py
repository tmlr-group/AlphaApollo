# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Single-run and repeated/resumable orchestration for configured Workflows."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, NoReturn

from alphaapollo.common.execution.robotics import (
    EpisodeResetContext,
    EpisodeSpec,
    EpisodeValidity,
    RobotAction,
    RobotResetResult,
    RobotTask,
    run_robot_episode,
)
from alphaapollo.common.execution.robotics.backends import validate_libero_task
from alphaapollo.workflows.config import (
    ConfigError,
    RunConfig,
    coerce_config,
    compose_config_mapping,
    config_digest,
    evaluation_profile_digest,
    execution_label,
    parse_run_config,
    run_config_for_cell,
)
from alphaapollo.workflows.config import read_config_mapping as read_config_mapping
from alphaapollo.workflows.data import (
    Cell,
    InputDataError,
    align_public_inputs_with_private_gold,
    expand_cells,
    load_prepared_inputs,
    persist_results,
)
from alphaapollo.workflows.data import validate_inputs as _validate_injected_inputs
from alphaapollo.workflows.executor import WorkflowExecutor
from alphaapollo.workflows.records import (
    RoboticsRunManifest,
    RunRecord,
    ScoredTask,
    WorkflowInput,
    WorkflowResult,
    _canonical_robot_episode_fingerprint,
    load_run_record,
    write_robot_episode_evidence,
    write_robotics_run_manifest,
    write_run_record,
)
from alphaapollo.workflows.report import (
    build_report,
    decoding_summary,
    every_run_failed,
    format_report_markdown,
    git_sha,
    model_label,
    resource_summary,
)
from alphaapollo.workflows.resources import (
    PROFILE_OWNED_OPTION_KEYS,
    compose_resources,
    compose_robotics_evaluation_resources,
    validate_composition_config,
)

__all__ = [
    "load_prepared_inputs",
    "main",
    "read_config_mapping",
    "build_robotics_episode_plan",
    "run",
    "run_robotics_evaluation",
    "run_workflow",
]


class _ArgumentExit(Exception):
    def __init__(self, status: int, message: str | None = None) -> None:
        self.status = status
        self.message = message
        super().__init__(message)


class _ReturningArgumentParser(argparse.ArgumentParser):
    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        raise _ArgumentExit(status, message)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one configured Workflow and return a stable process exit code."""

    parser = _argument_parser()
    try:
        namespace = parser.parse_args(argv)
    except _ArgumentExit as exc:
        if exc.message:
            stream = sys.stderr if exc.status else sys.stdout
            print(exc.message, end="", file=stream)
        return exc.status

    source = Path(namespace.config).resolve()
    try:
        raw = compose_config_mapping(source)
        for override in namespace.overrides:
            _apply_override(raw, override)
        config = parse_run_config(raw, base_dir=source.parent)
    except (ConfigError, InputDataError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        if config.execution.mode == "robotics_evaluation":
            if namespace.shard is not None or namespace.reverse:
                raise ConfigError("robotics_evaluation does not support --shard or --reverse")
            report = run_robotics_evaluation(
                config,
                workdir=namespace.workdir,
                resume=config.execution.resume and not namespace.no_resume,
            )
        elif _needs_repeated_run(config):
            shard = _parse_shard(namespace.shard)
            total_inputs = len(load_prepared_inputs(config))
            if config.execution.limit is not None:
                total_inputs = min(config.execution.limit, total_inputs)
            total = total_inputs * config.execution.samples
            completed = 0
            progress_lock = threading.Lock()

            def progress(record: RunRecord) -> None:
                nonlocal completed
                with progress_lock:
                    completed += 1
                    current = completed
                if not namespace.quiet:
                    tag = "resume" if record.resumed else "run"
                    mark = {True: "ok", False: "x", None: "?"}[record.correct]
                    print(
                        f"[{current}/{total}] {tag} {record.problem_id} "
                        f"seed={record.seed} correct={mark}",
                        file=sys.stderr,
                    )

            report = _run_repeated(
                config,
                workdir=namespace.workdir,
                resume=config.execution.resume and not namespace.no_resume,
                progress=progress,
                shard=shard,
                reverse=namespace.reverse,
            )
        else:
            report = None
            run(config)
    except (ConfigError, InputDataError) as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("workflow cancelled", file=sys.stderr)
        return 130
    except BaseException as exc:  # noqa: BLE001 - command boundary reports without traceback
        print(f"workflow failed: {exc}", file=sys.stderr)
        return 1

    # A run in which nothing ran is not a run that scored zero. Every cell ending
    # in a typed error is how an unreachable server or an unserved model name
    # arrives here, and exiting 0 beside a report of 0.000 hands that back as a
    # measurement. The report is still written: it holds the evidence.
    if report is not None and every_run_failed(report):
        if report.get("type") == "robotics_evaluation":
            message = (
                "robotics evaluation failed: every Episode was invalid, so the report "
                "contains no scoreable measurement; see invalid_episodes and the "
                "referenced episode evidence"
            )
        else:
            message = (
                "workflow failed: all runs ended in a typed error and none produced an "
                "answer, so the report's rates measure nothing; see the per-cell "
                "result.json error field"
            )
        print(message, file=sys.stderr)
        return 1
    return 0


def _needs_repeated_run(config: RunConfig) -> bool:
    """Whether this recipe takes the repeated/resumable path or one execution.

    The CLI and the programmatic entry point both have to answer this, and had to
    answer it identically: ``main`` needs it before it can size progress
    reporting, ``run`` needs it to pick the primitive. Written out twice, once as
    its own negation, they agreed only until someone added a fourth condition to
    one of them.
    """

    execution = config.execution
    return config.scoring is not None or execution.samples > 1 or execution.limit is not None


def run(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
) -> object:
    """Run one configured pipeline, including optional scoring and reporting.

    ``run_workflow`` remains the execution primitive used by Learning and other
    programmatic consumers. This application-level function adds repetition,
    resume, optional post-execution scoring, and reporting.
    """

    normalized = coerce_config(config)
    if normalized.execution.mode == "robotics_evaluation":
        return run_robotics_evaluation(normalized, inputs=inputs)
    if not _needs_repeated_run(normalized):
        return run_workflow(normalized, inputs=inputs)
    if inputs is not None:
        raise ConfigError("injected inputs are unsupported for repeated or scored runs")
    return _run_repeated(normalized)


def _run_repeated(
    config: RunConfig,
    *,
    workdir: str | Path | None = None,
    resume: bool | None = None,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> dict[str, Any]:
    """Run repeated Workflow cells and write the aggregate JSON/Markdown report."""

    normalized = coerce_config(config)
    root = Path(workdir or config.output.directory)
    records = run_batch(
        normalized,
        workdir=root,
        resume=config.execution.resume if resume is None else resume,
        progress=progress,
        shard=shard,
        reverse=reverse,
    )
    solver_options, verifier_options, verifier_label = resource_summary(normalized)
    report = build_report(
        records,
        model=model_label(solver_options, verifier_label),
        config_digest=config_digest(normalized),
        seed_base=config.execution.seed,
        k=config.execution.samples,
        code_sha=git_sha(),
        decoding=decoding_summary(normalized, solver_options, verifier_options),
    )
    root.mkdir(parents=True, exist_ok=True)
    report_name = config.scoring.report_name if config.scoring is not None else "report.json"
    (root / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "report.md").write_text(format_report_markdown(report), encoding="utf-8")
    return report


@dataclass(frozen=True, slots=True)
class _PreparedRobotTask:
    suite: str
    task_uid: str
    task_index: int
    task_name: str
    initial_states: tuple[RobotTask, ...]


def build_robotics_episode_plan(
    config: RunConfig,
    inputs: Sequence[WorkflowInput],
    *,
    driver_identity: str,
    run_manifest_digest: str = "0" * 64,
    formal_execution: bool = False,
) -> tuple[EpisodeSpec, ...]:
    """Validate prepared LIBERO rows and schedule deterministic EpisodeSpecs."""

    if config.execution.mode != "robotics_evaluation":
        raise ConfigError("robotics Episode planning requires execution.mode=robotics_evaluation")
    profile = config.evaluation_profile
    coverage = config.execution.coverage
    assert profile is not None and coverage is not None and config.execution.run_id is not None
    requested_suites = set(coverage.suites)
    requested_scope = config.execution.scope
    assert requested_scope is not None
    unknown = sorted(requested_suites - set(profile.suite_names))
    if unknown:
        raise ConfigError(f"coverage selects Suites absent from the Profile: {unknown}")

    groups: dict[tuple[str, int, str], dict[int, RobotTask]] = defaultdict(dict)
    task_signatures: dict[tuple[str, int, str], str] = {}
    task_names_by_index: dict[tuple[str, int], str] = {}
    backend_config = config.environment.options.get("backend")
    validate_libero_rows = (
        isinstance(backend_config, Mapping) and backend_config.get("type") == "libero"
    )
    for row_index, item in enumerate(_validate_injected_inputs(inputs)):
        payload = item.task_payload
        try:
            instruction = payload["instruction"]
            benchmark = payload["benchmark"]
            environment_version = payload["environment_version"]
            metadata = payload["backend_metadata"]
        except KeyError as exc:
            raise InputDataError(
                f"prepared robotics row {row_index} is missing task payload field {exc.args[0]!r}"
            ) from exc
        if instruction != item.problem:
            raise InputDataError(
                f"prepared robotics row {row_index} public problem does not match its "
                "private task instruction"
            )
        if not isinstance(metadata, Mapping):
            raise InputDataError(
                f"prepared robotics row {row_index} backend_metadata must be a mapping"
            )
        if benchmark != profile.benchmark:
            raise InputDataError(
                f"prepared robotics row {row_index} benchmark {benchmark!r} does not match "
                f"Profile benchmark {profile.benchmark!r}"
            )
        source_revision = metadata.get("source_revision")
        if source_revision != profile.benchmark_revision:
            raise InputDataError(
                f"prepared robotics row {row_index} source_revision {source_revision!r} "
                "does not match Profile benchmark_revision "
                f"{profile.benchmark_revision!r}"
            )
        suite = metadata.get("suite")
        task_index = metadata.get("task_index")
        task_name = metadata.get("task_name")
        initial_state_index = metadata.get("initial_state_index")
        if not isinstance(suite, str) or not suite:
            raise InputDataError(f"prepared robotics row {row_index} has invalid suite")
        if isinstance(task_index, bool) or not isinstance(task_index, int) or task_index < 0:
            raise InputDataError(f"prepared robotics row {row_index} has invalid task_index")
        if not isinstance(task_name, str) or not task_name:
            raise InputDataError(f"prepared robotics row {row_index} has invalid task_name")
        if (
            isinstance(initial_state_index, bool)
            or not isinstance(initial_state_index, int)
            or initial_state_index < 0
        ):
            raise InputDataError(
                f"prepared robotics row {row_index} has invalid initial_state_index"
            )
        index_key = (suite, task_index)
        previous_name = task_names_by_index.setdefault(index_key, task_name)
        if previous_name != task_name:
            raise InputDataError(
                f"prepared rows disagree on Task name for {suite}/{task_index}: "
                f"{previous_name!r} vs {task_name!r}"
            )
        key = (suite, task_index, task_name)
        semantic_metadata = dict(metadata)
        semantic_metadata.pop("initial_state_index", None)
        profile_owned = sorted(PROFILE_OWNED_OPTION_KEYS.intersection(semantic_metadata))
        if profile_owned:
            raise InputDataError(
                f"prepared robotics row {row_index} backend_metadata contains "
                f"Profile-owned field(s) {profile_owned}"
            )
        try:
            task = RobotTask(
                task_id=item.input_id,
                benchmark=benchmark,
                instruction=instruction,
                environment_version=environment_version,
                backend_metadata=semantic_metadata,
            )
            if validate_libero_rows:
                validate_libero_task(task)
        except (TypeError, ValueError) as exc:
            raise InputDataError(f"invalid prepared robotics row {row_index}: {exc}") from exc
        signature = json.dumps(
            {
                "instruction": instruction,
                "benchmark": benchmark,
                "environment_version": environment_version,
                "backend_metadata": semantic_metadata,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        previous_signature = task_signatures.setdefault(key, signature)
        if previous_signature != signature:
            raise InputDataError(
                f"prepared Initial States disagree on Task metadata for {suite}/{task_index}"
            )
        if initial_state_index in groups[key]:
            raise InputDataError(
                f"duplicate Initial State {initial_state_index} for {suite}/{task_index}"
            )
        groups[key][initial_state_index] = task

    tasks: list[_PreparedRobotTask] = []
    for (suite, task_index, task_name), states in groups.items():
        indexes = sorted(states)
        if indexes != list(range(len(indexes))):
            raise InputDataError(
                f"Initial State indexes for {suite}/{task_index} must be contiguous from zero"
            )
        tasks.append(
            _PreparedRobotTask(
                suite=suite,
                task_uid=f"{suite}:{task_index}:{task_name}",
                task_index=task_index,
                task_name=task_name,
                initial_states=tuple(states[index] for index in indexes),
            )
        )

    selected_tasks = None if coverage.tasks == "all" else set(coverage.tasks)
    if selected_tasks is not None:
        selectable_task_uids = {task.task_uid for task in tasks if task.suite in requested_suites}
        missing = sorted(selected_tasks - selectable_task_uids)
        if missing:
            raise ConfigError(
                "coverage selects Task UIDs that are unknown or outside the requested Suites: "
                f"{missing}"
            )
    by_suite: dict[str, list[_PreparedRobotTask]] = defaultdict(list)
    for task in tasks:
        if task.suite in requested_suites and (
            selected_tasks is None or task.task_uid in selected_tasks
        ):
            by_suite[task.suite].append(task)
    empty_suites = sorted(suite for suite in requested_suites if not by_suite.get(suite))
    if empty_suites:
        raise ConfigError(
            f"robotics evaluation coverage selects Suites with no prepared Tasks: {empty_suites}"
        )
    if requested_scope == "formal":
        for suite_name in profile.suite_names:
            expected = list(range(profile.suite(suite_name).task_count))
            actual = sorted(task.task_index for task in by_suite.get(suite_name, ()))
            if actual != expected:
                raise ConfigError(
                    f"formal robotics evaluation requires every Profile Task in {suite_name}; "
                    f"expected indexes {expected}, got {actual}"
                )

    selected_rollouts = None if coverage.rollouts == "all" else set(coverage.rollouts)
    if selected_rollouts is not None:
        invalid_rollouts = sorted(
            index for index in selected_rollouts if index >= profile.rollouts_per_task
        )
        if invalid_rollouts:
            raise ConfigError(
                "coverage selects rollout indexes outside the Profile's rollouts_per_task: "
                f"{invalid_rollouts}"
            )

    digest = evaluation_profile_digest(profile)
    settling_action = RobotAction(
        kind="continuous",
        arguments={"values": list(profile.settling_action)},
        provenance={"evaluation_profile_id": profile.profile_id},
    )
    episodes: list[EpisodeSpec] = []
    for suite_name in profile.suite_names:
        if suite_name not in requested_suites:
            continue
        suite_profile = profile.suite(suite_name)
        for task in sorted(by_suite.get(suite_name, ()), key=lambda value: value.task_index):
            if task.task_index >= suite_profile.task_count:
                raise InputDataError(
                    f"Task index {task.task_index} exceeds Profile task_count for {suite_name}"
                )
            if (
                profile.initial_state_selection == "rollout_index"
                and len(task.initial_states) < profile.rollouts_per_task
            ):
                raise InputDataError(
                    f"{task.task_uid} has {len(task.initial_states)} Initial States; "
                    f"Profile requires {profile.rollouts_per_task}"
                )
            for rollout_index in range(profile.rollouts_per_task):
                if selected_rollouts is not None and rollout_index not in selected_rollouts:
                    continue
                state_index = (
                    rollout_index
                    if profile.initial_state_selection == "rollout_index"
                    else rollout_index % len(task.initial_states)
                )
                episodes.append(
                    EpisodeSpec(
                        episode_id=(
                            f"{config.execution.run_id}:{suite_name}:{task.task_index:03d}:"
                            f"{rollout_index:03d}"
                        ),
                        profile_id=profile.profile_id,
                        profile_digest=digest,
                        suite=suite_name,
                        task_uid=task.task_uid,
                        task_index=task.task_index,
                        rollout_index=rollout_index,
                        initial_state_index=state_index,
                        reset_seed=profile.simulator_seed,
                        simulator_seed_scope=profile.simulator_seed_scope,
                        settling_action=settling_action,
                        settling_steps=profile.settling_steps,
                        prediction_horizon=profile.prediction_horizon,
                        replan_steps=profile.replan_steps,
                        policy_horizon=suite_profile.policy_horizon,
                        requested_scope=requested_scope,
                        formal_scope=(
                            suite_profile.formal_score
                            and formal_execution
                            and requested_scope == "formal"
                        ),
                        run_manifest_digest=run_manifest_digest,
                        driver_identity=driver_identity,
                        task=task.initial_states[state_index],
                    )
                )
    if not episodes:
        raise ConfigError("robotics evaluation coverage schedules no Episodes")
    return tuple(episodes)


def _robotics_episode_fingerprint(spec: EpisodeSpec) -> str:
    """Hash every prepared task and Profile value that can affect an Episode."""

    fingerprint = _canonical_robot_episode_fingerprint(spec.to_dict())
    assert fingerprint is not None
    return fingerprint


def _robotics_source_digest() -> str | None:
    """Digest the installed AlphaApollo source that can implement evaluation."""

    package_root = Path(__file__).resolve().parents[1]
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
        # Unknown code must never reuse evidence from another invocation.
        return f"unavailable:{uuid.uuid4().hex}"

    repository = Path(__file__).resolve().parents[2]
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
    """Materialize immutable JSON containers for canonical hashing."""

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
    """Locate the one prepared build that owns both configured split files."""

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
    """Resolve a location-free, integrity-checked identity for the scheduled rows."""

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
    """Keep a non-resumable real run from replacing or mixing prior evidence."""
    candidates = [
        root / "run_manifest.json",
        root / "episodes",
        root / report_name,
        root / "report.md",
    ]
    existing: list[str] = []
    for candidate in candidates:
        relative = candidate.relative_to(root).as_posix()
        if candidate.exists() and relative not in existing:
            existing.append(relative)
    if existing:
        raise ConfigError(
            "real robotics evaluation requires a fresh output directory; "
            f"existing run artifacts: {', '.join(existing)}"
        )


def run_robotics_evaluation(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
    workdir: str | Path | None = None,
    resume: bool | None = None,
) -> dict[str, Any]:
    """Run one manifest-bound, run-scoped robotics evaluation."""

    normalized = coerce_config(config)
    if normalized.execution.mode != "robotics_evaluation":
        raise ConfigError("run_robotics_evaluation requires robotics_evaluation mode")

    # Everything through Episode planning is a side-effect-free preflight.  In
    # particular, an invalid coverage or dataset must fail before a managed
    # OpenPI process is spawned and before a simulator Backend can be created.
    validate_composition_config(normalized)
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
    dataset_identity = _robotics_dataset_identity(
        normalized,
        materialized,
        injected=injected,
    )
    evaluator_identity = _robotics_evaluator_identity()
    schedule_identity = _robotics_schedule_identity(normalized, provisional_episodes)

    records: list[RunRecord] = []
    with compose_robotics_evaluation_resources(normalized) as resources:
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

        try:
            import numpy as np

            np.random.seed(profile.numpy_seed)
        except ImportError:  # pragma: no cover
            pass

        def episode_cache_context(
            indexed: tuple[int, EpisodeSpec],
        ) -> tuple[int, EpisodeSpec, Any, str, Path, Path]:
            index, spec = indexed
            suite = profile.suite(spec.suite)
            fingerprint = _robotics_episode_fingerprint(spec)
            cache_key = _canonical_sha256(
                {
                    "run_manifest_digest": run_identity,
                    "episode_fingerprint": fingerprint,
                }
            )
            episode_root = root / "episodes" / cache_key
            return (
                index,
                spec,
                suite,
                fingerprint,
                episode_root / "result.json",
                episode_root / "episode.json",
            )

        def load_cached_episode(indexed: tuple[int, EpisodeSpec]) -> RunRecord | None:
            (
                index,
                spec,
                suite,
                fingerprint,
                result_path,
                _evidence_path,
            ) = episode_cache_context(indexed)
            if not should_resume:
                return None
            return load_run_record(
                result_path,
                problem_id=spec.episode_id,
                identity_digest=run_identity,
                fingerprint=fingerprint,
                evaluator_identity=evaluator_identity,
                expected_problem_index=index,
                expected_suite_task_count=suite.task_count,
                expected_rollouts_per_task=profile.rollouts_per_task,
                expected_formal_suites=tuple(formal_suites),
            )

        def persist_fresh_episode(
            indexed: tuple[int, EpisodeSpec],
            backend: object,
        ) -> RunRecord:
            (
                index,
                spec,
                suite,
                fingerprint,
                result_path,
                evidence_path,
            ) = episode_cache_context(indexed)
            started = time.monotonic()
            result = None
            for _attempt in range(profile.invalid_episode_retries + 1):
                result = run_robot_episode(
                    spec,
                    resources.driver,
                    backend,  # type: ignore[arg-type]
                )
                if result.validity is EpisodeValidity.VALID or resources.fatal_error is not None:
                    break
            assert result is not None

            from alphaapollo.workflows.scoring import robotics_episode_to_run_record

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
                wall_seconds=time.monotonic() - started,
            )
            write_run_record(
                result_path,
                record,
                identity_digest=run_identity,
                fingerprint=fingerprint,
                evaluator_identity=evaluator_identity,
                error=result.error,
            )
            if resources.fatal_error is not None:
                raise RuntimeError(
                    "OpenPI inference failed; the run-scoped policy was quarantined and "
                    "no Episode retry or later reset was attempted"
                ) from resources.fatal_error
            return record

        def prime_cached_task_environment(backend: object, spec: EpisodeSpec) -> None:
            reset = backend.reset(  # type: ignore[attr-defined]
                spec.task,
                EpisodeResetContext(
                    episode_id=spec.episode_id,
                    initial_state_index=spec.initial_state_index,
                    simulator_seed=spec.reset_seed,
                ),
            )
            if not isinstance(reset, RobotResetResult):
                raise RuntimeError(
                    "Backend reset while priming a cached Episode returned invalid evidence"
                )

        indexed = list(enumerate(episodes))
        cached = {index: load_cached_episode(item) for index, item in enumerate(indexed)}
        if all(record is not None for record in cached.values()):
            records = [cached[index] for index in range(len(indexed)) if cached[index] is not None]
        else:
            # Real runs are validated to concurrency=1/resume=false.  Keeping the
            # diagnostic fixture on the same ordered path makes the resource and
            # simulator lifetime contract identical in tests and production.
            backend = resources.activate_backend()
            for index, item in enumerate(indexed):
                cached_record = cached[index]
                if cached_record is not None:
                    if item[1].simulator_seed_scope == "task_environment":
                        prime_cached_task_environment(backend, item[1])
                    records.append(cached_record)
                else:
                    records.append(persist_fresh_episode(item, backend))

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


def run_workflow(
    config: RunConfig,
    *,
    inputs: Sequence[WorkflowInput] | None = None,
) -> list[WorkflowResult]:
    """Compose, execute, persist, and clean up one validated Workflow run."""

    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")
    materialized_inputs = (
        load_prepared_inputs(config) if inputs is None else _validate_injected_inputs(inputs)
    )
    with compose_resources(config) as resources:
        executor = WorkflowExecutor(  # type: ignore[arg-type]
            resources.workflow,
            resources.runtimes,
            resources.verifiers,
        )
        results = executor.run_batch(materialized_inputs)
        persist_results(config, results)
        return results


def _argument_parser() -> _ReturningArgumentParser:
    parser = _ReturningArgumentParser(
        prog="python -m alphaapollo.workflows.main",
        description="Run a validated AlphaApollo Reasoning Workflow.",
        allow_abbrev=False,
    )
    parser.add_argument("--config", required=True, help="JSON or YAML RunConfig path")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="A.B=VALUE",
        help="override one mapping value; may be repeated",
    )
    parser.add_argument("--workdir", default=None, help="override output directory for this run")
    parser.add_argument("--no-resume", action="store_true", help="ignore cached scored cells")
    parser.add_argument("--quiet", action="store_true", help="suppress per-cell progress")
    parser.add_argument("--shard", default=None, metavar="I/N", help="run cell shard I of N")
    parser.add_argument("--reverse", action="store_true", help="process cells tail-first")
    return parser


def _parse_shard(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    try:
        index_text, count_text = value.split("/", 1)
        shard = (int(index_text), int(count_text))
    except ValueError as exc:
        raise ConfigError(f"--shard expects I/N, got {value!r}") from exc
    index, count = shard
    if count < 1 or not 0 <= index < count:
        raise ConfigError(f"invalid shard {value!r}: need 0 <= I < N")
    return shard


def _apply_override(raw: dict[str, Any], expression: str) -> None:
    if "=" not in expression:
        raise ConfigError(f"override {expression!r} must use a.b=value syntax")
    dotted, encoded = expression.split("=", 1)
    parts = dotted.split(".")
    if any(not part or not part.isidentifier() for part in parts):
        raise ConfigError(f"override path {dotted!r} must contain dotted identifiers")
    value = _parse_override_value(encoded)
    cursor: dict[str, Any] = raw
    for part in parts[:-1]:
        child = cursor.get(part)
        if not isinstance(child, dict):
            raise ConfigError(f"override path {dotted!r} crosses non-mapping key {part!r}")
        cursor = child
    cursor[parts[-1]] = value


def _parse_override_value(encoded: str) -> Any:
    try:
        import yaml
    except ImportError:
        try:
            return json.loads(encoded)
        except json.JSONDecodeError:
            return encoded
    try:
        return yaml.safe_load(encoded)
    except Exception as exc:
        raise ConfigError(f"could not parse override value {encoded!r}: {exc}") from exc


ProgressFn = Callable[["RunRecord"], None]


def supported_plan_modes() -> frozenset[str]:
    """Return plan labels representable by the canonical Workflow DSL."""

    from alphaapollo.workflows.scoring import supported_plan_modes as implementation

    return implementation()


def run_batch(
    config: object,
    *,
    workdir: str | Path,
    problems: list[ScoredTask] | None = None,
    tool_executor_factory: object | None = None,
    resume: bool = True,
    progress: ProgressFn | None = None,
    shard: tuple[int, int] | None = None,
    reverse: bool = False,
) -> list[RunRecord]:
    """Run ``inputs x samples`` through canonical Workflows, resumably."""

    from alphaapollo.workflows.scoring import run_cell

    normalized = coerce_config(config)
    validate_composition_config(normalized)
    execution = normalized.execution
    condition = execution_label(normalized)
    if tool_executor_factory is not None:
        raise ConfigError(
            "tool_executor_factory is a legacy execution injection; canonical tool "
            "composition is owned by #186"
        )
    run_config_for_cell(
        normalized,
        run_dir=Path(workdir) / ".preflight",
        condition=condition,
        seed=execution.seed,
    )

    task_rows: list[tuple[ScoredTask, WorkflowInput | None]]
    if problems is not None:
        task_rows = [(problem, None) for problem in problems]
    elif normalized.scoring is None:
        task_rows = [
            (
                ScoredTask(
                    id=item.input_id,
                    problem=item.problem,
                    gold_answer="",
                ),
                item,
            )
            for item in load_prepared_inputs(normalized)
        ]
    else:
        task_rows = align_public_inputs_with_private_gold(
            normalized,
            load_prepared_inputs(normalized),
        )
    if execution.limit is not None:
        task_rows = task_rows[: execution.limit]

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    cells = expand_cells(
        task_rows,
        conditions=(condition,),
        k=execution.samples,
        seed_base=execution.seed,
        shard=shard,
        reverse=reverse,
    )

    expected_digest = config_digest(normalized)

    def execute(cell: Cell) -> RunRecord:
        record = run_cell(
            normalized,
            cell,
            root=root,
            tool_executor_factory=None,
            resume=resume,
            expected_digest=expected_digest,
        )
        if progress is not None:
            progress(record)
        return record

    workers = min(execution.concurrency, len(cells)) or 1
    if workers == 1:
        return [execute(cell) for cell in cells]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(execute, cells))
