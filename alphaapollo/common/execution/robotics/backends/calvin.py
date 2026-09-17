# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.
"""CALVIN's five-subtask chain through the pinned upstream benchmark.

The upstream adapter owns action conversion, the task oracle, subtask deadlines,
and current-instruction changes. This is a diagnostic RobotBackend, not a CALVIN
model adapter: callers must consume instruction/episode_restart at each boundary.
A chain succeeds only after all five subtasks; partial completion is reported
separately and is never coerced into boolean success.
"""

from __future__ import annotations

import asyncio
import importlib.util
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alphaapollo.common.execution.robotics.backends.harness import REVISION, Session
from alphaapollo.common.execution.robotics.backends.harness import create as _load
from alphaapollo.common.execution.robotics.backends.libero import _encode_png, _to_json
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.robotics.sources import source as _source
from alphaapollo.common.execution.workspace import ArtifactStore


def load(**options: Any) -> Any:
    return _load("vla_eval.benchmarks.calvin.benchmark", "CALVINBenchmark", **options)


def validate(task: RobotTask) -> None:
    """Require the prepared LH-MTLC chain contract before acquiring a simulator."""
    metadata = task.backend_metadata
    index = metadata.get("chain_index")
    if task.benchmark != "calvin" or type(index) is not int or not 0 <= index < 1000:
        raise RobotProtocolError("CALVIN requires an official chain_index in [0, 1000)")
    expected = {
        "suite": "calvin_lh_mtlc",
        "task_index": index,
        "task_name": f"chain_{index:04d}",
        "eval_scene": "D",
        "ep_len": 360,
        "instruction_source": "new_playtable_validation",
    }
    for key, value in expected.items():
        if type(metadata.get(key)) is not type(value) or metadata[key] != value:
            raise RobotProtocolError(f"CALVIN prepared {key} must equal {value!r}")
    if "initial_state_index" in metadata and (
        type(metadata["initial_state_index"]) is not int or metadata["initial_state_index"] != 0
    ):
        raise RobotProtocolError("CALVIN initial_state_index must equal 0")
    for key in ("source_revision", "calvin_env_revision"):
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise RobotProtocolError(f"CALVIN prepared {key} is required")
    for key in ("subtasks", "instructions"):
        values = metadata.get(key)
        if (
            not isinstance(values, Sequence)
            or isinstance(values, str)
            or len(values) != 5
            or any(not isinstance(value, str) or not value.strip() for value in values)
        ):
            raise RobotProtocolError(f"CALVIN {key} must contain five nonempty strings")
    if len(set(metadata["subtasks"])) != 5:
        raise RobotProtocolError("CALVIN subtasks must be distinct")
    if not isinstance(metadata.get("initial_condition"), Mapping):
        raise RobotProtocolError("CALVIN initial_condition must be a mapping")
    if task.instruction != metadata["instructions"][0]:
        raise RobotProtocolError("CALVIN task instruction must be the first subtask only")


def _attest(metadata: Mapping[str, Any]) -> None:
    # The prepared identity names two independent repositories. Refuse the
    # stale vendored calvin_env or another installed package on sys.path.
    for name, package, relative, key in (
        ("calvin", "calvin_agent", "calvin_models/calvin_agent", "source_revision"),
        ("calvin_env", "calvin_env", "calvin_env", "calvin_env_revision"),
    ):
        root = _source(name)
        spec = importlib.util.find_spec(package)
        if (
            spec is None
            or spec.origin is None
            or (Path(spec.origin).resolve() != root / relative / "__init__.py")
        ):
            raise RobotEvidenceError(f"CALVIN {package} must load from the selected source")
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                text=True,
            ).strip()
            dirty = subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
                text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RobotEvidenceError(f"cannot verify CALVIN source {name}") from exc
        if revision != metadata[key] or dirty:
            raise RobotEvidenceError(f"CALVIN {name} differs from the prepared source revision")


class CalvinBackend(Session):
    """One complete chain per reset, with the upstream lifecycle on one thread."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        dataset_path: str = "/data/calvin/dataset/validation",
        factory: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(dataset_path, str) or not dataset_path.strip():
            raise ValueError("CALVIN dataset_path must be nonempty")
        super().__init__(artifact_store=artifact_store, factory=factory or load)
        self._verified = factory is None
        self._dataset = dataset_path
        self._selected: dict[str, Any] = {}
        self._instructions: tuple[str, ...] = ()
        self._completed = 0

    def _reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        self._observation = None
        self._unknown = True
        self._dispose()
        try:
            validate(task)
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            if context.initial_state_index != 0:
                raise RobotProtocolError("CALVIN chains have only initial_state_index=0")
            metadata = task.backend_metadata
            if self._verified:
                _attest(metadata)
            self._benchmark = self._factory(
                dataset_path=self._dataset,
                num_sequences=1000,
                seed=context.simulator_seed,
                ep_len=360,
                absolute_action=False,
                send_wrist_image=True,
                send_state=True,
            )
            benchmark = self._benchmark
            matches = [
                entry
                for entry in benchmark.get_tasks()
                if entry["seq_idx"] == metadata["chain_index"]
            ]
            if len(matches) != 1:
                raise RobotProtocolError("CALVIN chain index is missing or ambiguous")
            selected = matches[0]
            if selected["initial_condition"] != metadata["initial_condition"] or tuple(
                selected["eval_sequence"]
            ) != tuple(metadata["subtasks"]):
                raise RobotProtocolError("CALVIN official chain disagrees with prepared task")
            # Prepared JSON sorts keys. Upstream hashes values in insertion order;
            # use its original condition object instead of rebuilding from metadata.
            self._selected = selected
            self._instructions = tuple(metadata["instructions"])
            annotations = tuple(
                benchmark._val_annotations[name][0] for name in metadata["subtasks"]
            )
            if annotations != self._instructions:
                raise RobotProtocolError(
                    "CALVIN validation instructions disagree with prepared task"
                )
            asyncio.run(benchmark.start_episode(selected))
            self._completed = 0
            self._environment = {
                "backend": "harness",
                "benchmark": "calvin",
                "task_id": task.task_id,
                "environment_version": task.environment_version,
                "backend_metadata": task.to_dict()["backend_metadata"],
                "reset_context": context.to_dict(),
                "harness_revision": REVISION if self._verified else None,
                "diagnostic_only": True,
                "simulator_verified": False,
                "assets_verified": False,
                "geometry": False,
                "seed_scope": "episode",
                "action_mode": "upstream_accumulated_delta",
                "chain_length": 5,
                "subtask_step_limit": 360,
            }
            self._state = RobotEpisodeStatus(False, False, None, None, 0)
            self._observation = self._convert(benchmark._last_result.obs, 0)
            self._unknown = False
            return RobotResetResult(
                self._observation,
                {"environment": self._environment, "reset_context": context.to_dict()},
            )
        except BaseException:
            self._abort()
            raise

    def execute(self, action: RobotAction) -> RobotTransition:
        with self._lock:
            self._active()
            if self._state.done:
                raise RobotProtocolError("cannot execute after the CALVIN chain is terminal")
            if not isinstance(action, RobotAction):
                raise TypeError("action must be a RobotAction")
            values = action.arguments.get("values")
            if (
                action.kind != "continuous"
                or not isinstance(values, Sequence)
                or isinstance(values, (str, bytes))
                or len(values) != 7
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in values
                )
            ):
                raise RobotProtocolError("CALVIN requires one finite continuous 7-D action")
            return self._executor.submit(self._step, tuple(float(v) for v in values)).result()

    def _step(self, values: tuple[float, ...]) -> RobotTransition:
        try:
            benchmark = self._benchmark
            asyncio.run(benchmark.apply_action({"actions": list(values)}))
            result = benchmark._last_result
            metrics = benchmark.get_step_result(result)
            completed = metrics["completed_subtasks"]
            succeeded = metrics["success"]
            if (
                type(completed) is not int
                or not self._completed <= completed <= min(self._completed + 1, 5)
                or type(succeeded) is not bool
                or succeeded != (completed == 5)
                or (succeeded and not result.done)
            ):
                raise RobotEvidenceError("CALVIN returned inconsistent chain completion")
            self._completed = completed
            steps = self._state.episode_steps_used + 1
            truncated = bool(result.done) and not succeeded
            success = succeeded if result.done else None
            reason = "task_success" if succeeded else "subtask_timeout" if truncated else None
            observation = self._convert(result.obs, steps)
            transition = RobotTransition(
                observation,
                steps,
                succeeded,
                truncated,
                success,
                reason,
                info={
                    "reward": _to_json(result.reward, path="$.reward"),
                    "requested_action": list(values),
                    "completed_subtasks": completed,
                    "subtask_index": min(completed, 4),
                    "episode_restart": observation.state["episode_restart"],
                },
            )
            self._state = RobotEpisodeStatus(succeeded, truncated, success, reason, steps)
            self._observation = observation
            return transition
        except BaseException:
            self._unknown = True
            self._observation = None
            self._abort()
            raise

    def _convert(self, raw: Any, steps: int) -> RobotObservation:
        current = self._benchmark.make_obs(raw, self._selected)
        if current["task_description"] != self._instructions[min(self._completed, 4)]:
            raise RobotEvidenceError("CALVIN current instruction disagrees with prepared task")
        refs = []
        roles = {}
        for name, role in (("rgb_static", "fixed_camera"), ("rgb_gripper", "wrist_camera")):
            image = current["images"].get(name)
            if image is None:
                raise RobotEvidenceError(f"CALVIN observation is missing {name}")
            ref = self._store.ref(
                self._store.put(
                    _encode_png(image),
                    type_="image/png",
                    created_by="calvin-harness-backend",
                )
            )
            refs.append(ref)
            roles[role] = ref.id
        return RobotObservation(
            state={
                "proprio": {"calvin_state": _to_json(current["states"], path="$.states")},
                "instruction": current["task_description"],
                "episode_restart": bool(current.get("episode_restart", False)),
            },
            artifact_refs=tuple(refs),
            timestamp=datetime.now(timezone.utc).isoformat(),
            backend_metadata={
                "backend": "harness",
                "task_id": self._environment["task_id"],
                "environment": self._environment,
                "artifact_roles": roles,
                "steps_used": steps,
            },
        )
