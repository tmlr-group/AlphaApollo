"""Versioned Direct VLA batch execution for external evaluation consumers."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from alphacore.execution import owned_process

DIRECT_VLA_API_VERSION = 1


class DirectVLABatchError(RuntimeError):
    """The batch raised; finalized per-episode outcomes stay readable.

    ``batch`` carries the same projection as a successful result, with the
    batch and every episode that did not finalize explicitly marked
    ``completed: false``, so consumers can keep verified completed outcomes
    even when the batch itself fails.
    """

    def __init__(self, message: str, batch: dict) -> None:
        super().__init__(message)
        self.batch = batch


def _read_partial_batch(destination: Path) -> dict:
    """Read the partial outcomes a failed batch process durably wrote."""

    path = destination / "batch.json"
    try:
        partial = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        partial = None
    if isinstance(partial, dict) and isinstance(partial.get("episodes"), dict):
        return partial
    return {"api_version": DIRECT_VLA_API_VERSION, "completed": False, "episodes": {}}


def execute_batch(
    config_path: str | Path,
    *,
    episodes: Sequence[dict],
    output_dir: Path,
    concurrency: int = 1,
    timeout_s: float = 3600,
    python_executable: str = sys.executable,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Execute one immutable batch in an owned process and retain all evidence.

    The caller owns benchmark selection and scoring. The recipe binds the
    simulator, protocol and model. Its schedule must match the requested batch.
    Cancellation and timeouts settle the owned worker before returning.
    """
    if getattr(owned_process, "PROCESS_GROUP_API_VERSION", 1) < 2:
        raise RuntimeError("Direct VLA requires Core process-group API version 2")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if not episodes:
        raise ValueError("episodes must be nonempty")
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    request = destination / "request.json"
    request.write_text(
        json.dumps(
            {
                "config_path": str(Path(config_path).resolve()),
                "episodes": list(episodes),
                "concurrency": concurrency,
            },
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    started = time.monotonic()
    with (destination / "worker.log").open("wb") as log:
        try:
            completed = owned_process.run_process_group(
                [python_executable, "-m", __name__, str(request)],
                cwd=destination,
                env=dict(os.environ),
                timeout=timeout_s,
                terminate_grace=10,
                cleanup_timeout=10,
                cancelled=cancelled,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        except Exception as error:
            raise DirectVLABatchError(
                f"Direct VLA batch failed: {type(error).__name__}: {error}",
                _read_partial_batch(destination),
            ) from error
    if completed.returncode != 0:
        raise DirectVLABatchError(
            f"Direct VLA batch worker exited with {completed.returncode}",
            _read_partial_batch(destination),
        )
    result = json.loads((destination / "batch.json").read_text(encoding="utf-8"))
    result["end_to_end_seconds"] = time.monotonic() - started
    if result.get("completed") is not True:
        raise DirectVLABatchError("Direct VLA batch reported incomplete episodes", result)
    (destination / "batch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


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


def _execute(request: dict, directory: Path) -> dict:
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
        if (
            spec.reset_seed != episode.get("seed")
            or spec.policy_horizon != episode.get("horizon")
            or config.evaluation_profile.benchmark != episode.get("benchmark")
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
                or not {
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
                }.issubset(expected_case)
                or any(
                    type(metadata.get("case", {}).get(key)) is not type(value)
                    or metadata["case"][key] != value
                    for key, value in expected_case.items()
                )
            ):
                raise ValueError("Diana and Apollo RoboDojo cases disagree")
        verified = _verified_protocol_fields(episode, metadata)
        matched[spec.episode_id] = (task_id, episode, verified)
    if actual:
        raise ValueError("Apollo schedule contains episodes outside Diana's requested batch")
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
    results = {}
    unexpected = []
    for path in (directory / "run/episodes").glob("*/episode.json"):
        try:
            evidence = json.loads(path.read_text(encoding="utf-8"))
            episode_id = evidence["episode"]["episode_id"]
            native = evidence["result"]
            record = json.loads(path.with_name("result.json").read_text(encoding="utf-8"))
            if episode_id not in matched:
                unexpected.append(episode_id)
                continue
            task_id, episode, verified = matched.pop(episode_id)
            valid = native["validity"] == "VALID" and type(native["correct"]) is bool
            entry = {
                "schema_version": 2,
                **{
                    key: episode.get(key)
                    for key in ("benchmark", "suite", "task_name", "seed", "episode_index")
                },
                **verified,
                "completed": valid,
                "success": native["correct"] if valid else None,
                "stop_reason": ("native_success" if native["correct"] else "horizon")
                if valid
                else "error",
                "action_count": native["policy_steps"],
                "native_terminal_reason": native["terminal_reason"],
                "wall_seconds": record["wall_seconds"],
                "inference_count": len(evidence["driver_attempts"]),
                "error": native.get("error"),
                "evidence_path": str(path.relative_to(directory)),
                "profile_id": config.evaluation_profile.profile_id,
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
            results[task_id] = entry
        except (OSError, ValueError, KeyError, TypeError):
            # An interrupted episode has no finalized evidence to project; it
            # keeps its explicit incomplete entry below.
            continue
    for task_id, episode, verified in matched.values():
        results[task_id] = {
            "schema_version": 2,
            **{
                key: episode.get(key)
                for key in ("benchmark", "suite", "task_name", "seed", "episode_index")
            },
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
            "profile_id": config.evaluation_profile.profile_id,
        }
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


def run_batch_process(request_path: Path) -> None:
    """Run one owned Direct VLA batch process from its request file.

    Core cancels or times out the batch by signalling this leader process. The
    default SIGTERM disposition would skip Python cleanup and orphan the managed
    model, which lives in its own session. Convert termination signals into an
    exception so the owned policy service and its workers settle before exit.
    """

    received: list[int] = []

    def interrupted(signum, _frame):
        received.append(signum)
        raise KeyboardInterrupt(f"Direct VLA batch received {signal.Signals(signum).name}")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        result = _execute(json.loads(request_path.read_text(encoding="utf-8")), request_path.parent)
    except KeyboardInterrupt:
        # Cancellation stops the batch without finalizing further evidence; the
        # already finalized episode evidence stays readable on disk for resume.
        raise SystemExit(128 + (received[0] if received else signal.SIGINT)) from None
    except DirectVLABatchError as error:
        # Keep the finalized partial outcomes durable for the owning caller.
        (request_path.parent / "batch.json").write_text(
            json.dumps(error.batch, indent=2), encoding="utf-8"
        )
        raise SystemExit(1) from error
    (request_path.parent / "batch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_batch_process(Path(sys.argv[1]).resolve())
