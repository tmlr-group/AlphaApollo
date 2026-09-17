# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Lossless RoboMME protocol adapter over the pinned RoboMMEBenchmark.

Upstream owns simulator construction, reset, action execution and cleanup.
This module validates official task identity and maps raw observations to the
AlphaApollo history/evidence contract. It exposes no native simulator runtime.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.backends.libero import _encode_png
from alphaapollo.common.execution.robotics.history import History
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

REVISION = "856bc3a189d4172f3f47dbee4424d585f8d78db3"
SUITES = {
    "counting": ("PickXtimes", "StopCube", "SwingXtimes", "BinFill"),
    "permanence": ("VideoUnmaskSwap", "VideoUnmask", "ButtonUnmaskSwap", "ButtonUnmask"),
    "reference": ("VideoRepick", "VideoPlaceButton", "VideoPlaceOrder", "PickHighlight"),
    "imitation": ("InsertPeg", "MoveCube", "PatternLock", "RouteStick"),
}


class _ValidationError(RobotProtocolError, ValueError):
    """A prepared-row failure recognized by planning and backend reset."""


def validate(task: RobotTask) -> None:
    """Validate the fixed public-test task and episode identity without a simulator."""
    if not isinstance(task, RobotTask):
        raise TypeError("task must be a RobotTask")
    metadata = task.backend_metadata
    required = {
        "task_name",
        "split",
        "episode_idx",
        "episode_seed",
        "difficulty",
        "source_revision",
        "suite",
        "task_index",
        "task_order_index",
    }
    if not required <= set(metadata):
        raise _ValidationError(
            f"RoboMME task is missing metadata: {sorted(required - set(metadata))}"
        )
    if task.benchmark != "robomme" or task.environment_version != f"robomme-{REVISION}":
        raise _ValidationError(
            "RoboMME benchmark or environment_version differs from the pinned recipe"
        )
    if metadata["source_revision"] != REVISION or metadata["split"] != "test":
        raise _ValidationError("RoboMME requires the pinned official test split")
    for field in ("episode_idx", "episode_seed", "task_index", "task_order_index"):
        if type(metadata[field]) is not int or metadata[field] < 0:
            raise _ValidationError(f"RoboMME {field} must be a nonnegative integer")
    if metadata["task_order_index"] != 0 or metadata["episode_idx"] >= 50:
        raise _ValidationError("RoboMME requires task_order_index=0 and episode_idx in [0,50)")
    suite = SUITES.get(metadata["suite"])
    if suite is None or metadata["task_index"] >= len(suite):
        raise _ValidationError("RoboMME suite or task_index is not in the official task list")
    if suite[metadata["task_index"]] != metadata["task_name"]:
        raise _ValidationError("RoboMME task_name does not match its suite and task_index")
    if not isinstance(metadata["difficulty"], str) or not metadata["difficulty"]:
        raise _ValidationError("RoboMME difficulty must be explicit")


def _builder(**options: Any) -> Any:
    """Verify official source for seed/difficulty metadata lookup; allocate no simulator."""
    spec = importlib.util.find_spec("robomme")
    if spec is None or spec.origin is None:
        raise RuntimeError("use containers run to load the pinned RoboMME container")
    package = Path(spec.origin).resolve().parent
    try:
        root = Path(
            subprocess.check_output(
                ["git", "-C", str(package), "rev-parse", "--show-toplevel"],
                text=True,
            ).strip()
        )
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=normal"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RobotEvidenceError("cannot verify the official RoboMME source checkout") from exc
    if (
        root.resolve() != _source("robomme_benchmark")
        or package != root / "src" / "robomme"
        or revision != REVISION
        or dirty
    ):
        raise RobotEvidenceError(f"RoboMME requires a clean official checkout at {REVISION}")
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    return BenchmarkEnvBuilder(**options)


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _flag(value: Any) -> bool:
    array = _array(value)
    if array.size != 1 or array.dtype.kind != "b":
        raise RobotProtocolError("RoboMME terminal flags must be scalar booleans")
    return bool(array.item())


def instruction(info: Any) -> str:
    """Validate public reset status and goal before upstream consumes either."""
    if not isinstance(info, Mapping):
        raise RobotProtocolError("RoboMME reset info must be a mapping")
    if info.get("status") == "error":
        raise RuntimeError(f"RoboMME reset failed: {info.get('error_message', 'unknown error')}")
    if info.get("status") in {"success", "fail", "timeout"}:
        raise RobotProtocolError("RoboMME reset returned a terminal episode")
    goals = info.get("task_goal")
    if (
        isinstance(goals, (str, bytes))
        or not isinstance(goals, Sequence)
        or not goals
        or not isinstance(goals[0], str)
        or not goals[0].strip()
    ):
        raise RobotEvidenceError("RoboMME reset must publish task_goal[0]")
    return goals[0]


class _Observed:
    """Retain information discarded by the pinned upstream return contract.

    Upstream reset omits info, and StepResult merges terminated/truncated into
    done. This instance-local observer captures those values without replacing
    any benchmark method or modifying process-global simulator imports.
    """

    def __init__(self, env: Any):
        self.env = env
        self.initial: Any = None
        self.latest: Any = None
        self.failure: BaseException | None = None

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self.initial = None
        self.initial = self.env.reset(*args, **kwargs)
        instruction(self.initial[1])
        return self.initial

    def step(self, *args: Any, **kwargs: Any) -> Any:
        self.latest = None
        result = self.env.step(*args, **kwargs)
        # Validate before upstream bool() erases malformed scalar types.
        _flag(result[2])
        _flag(result[3])
        self.latest = result
        return result

    def close(self) -> None:
        try:
            self.env.close()
        except BaseException as exc:
            self.failure = exc
            raise


class _Capture:
    """Pin-bound RoboMMEBenchmark mixin; upstream assigns _env on every reset."""

    def __init__(self, *, resolver: Callable[[int], tuple[int, str]], **options: Any):
        super().__init__(**options)
        from vla_eval.recording import NullEpisodeRecorder

        self._recorder = NullEpisodeRecorder()
        self._resolver = resolver

    @property
    def _env(self) -> _Observed | None:
        return self._observed

    @_env.setter
    def _env(self, value: Any) -> None:
        self._observed = None if value is None else _Observed(value)

    def resolve(self, index: int) -> tuple[int, str]:
        return self._resolver(index)


def load(**options: Any) -> Any:
    """Resolve both real pinned checkouts before allocating a simulator."""
    kind = harness.resolve("vla_eval.benchmarks.robomme.benchmark", "RoboMMEBenchmark")
    builder = _builder(**options)

    class Observed(_Capture, kind):
        pass

    return Observed(
        resolver=builder.resolve_episode,
        tasks=[options["env_id"]],
        dataset=options["dataset"],
        action_space=options["action_space"],
        max_steps=options["max_steps"],
        send_wrist_image=True,
        send_state=True,
        send_video_history=True,
        send_subgoal=False,
    )


class RoboMMEBackend(harness.Session):
    """Own one upstream episode and preserve every aligned history frame.

    ``factory`` injects a captured benchmark, never a simulator or builder.
    Injected factories do not claim verified source identity.
    """

    def __init__(self, *, artifact_store: ArtifactStore, factory: Callable[..., Any] | None = None):
        super().__init__(artifact_store=artifact_store, factory=factory or load)
        self._verified = factory is None
        self._history: History | None = None
        self._instruction = ""

    def _reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        self._unknown = False
        self._state = None
        self._observation = None
        self._dispose()
        self._history = None
        try:
            validate(task)
            if not isinstance(context, EpisodeResetContext):
                raise TypeError("context must be an EpisodeResetContext")
            metadata = task.backend_metadata
            if (
                context.initial_state_index != metadata["episode_idx"]
                or context.simulator_seed != metadata["episode_seed"]
            ):
                raise RobotProtocolError(
                    "RoboMME context differs from the prepared episode identity"
                )
            benchmark = self._factory(
                env_id=metadata["task_name"],
                dataset="test",
                action_space="joint_angle",
                max_steps=1300,
            )
            if not isinstance(benchmark, _Capture):
                raise TypeError("RoboMME factory must return a captured upstream benchmark")
            self._benchmark = benchmark
            seed, difficulty = benchmark.resolve(context.initial_state_index)
            if seed != metadata["episode_seed"] or difficulty != metadata["difficulty"]:
                raise RobotProtocolError(
                    "official RoboMME episode metadata differs from the prepared row"
                )
            raw = benchmark.reset(
                {
                    "name": metadata["task_name"],
                    "env_id": metadata["task_name"],
                    "episode_idx": context.initial_state_index,
                }
            )
            observed = benchmark._env
            if not isinstance(observed, _Observed) or observed.initial is None:
                raise RobotEvidenceError(
                    "upstream RoboMME reset did not expose captured reset info"
                )
            info = observed.initial[1]
            self._instruction = instruction(info)
            self._environment = {
                "backend": "harness",
                "adapter": "harness",
                "upstream_benchmark": "RoboMMEBenchmark",
                "harness_revision": harness.REVISION if self._verified else None,
                "benchmark": "robomme",
                "task_id": task.task_id,
                "environment_version": task.environment_version,
                "backend_metadata": task.to_dict()["backend_metadata"],
                "reset_context": context.to_dict(),
                "image_orientation": "raw",
                "step_unit": "external_action",
                "assets_verified": False,
                "source_revision": REVISION if self._verified else None,
                "seed_lifecycle": {
                    "seed_scope": "episode",
                    "simulator_seed_applied": True,
                    "environment_reused": False,
                },
                "initialization": self._audit(),
            }
            self._record(raw, initial=True)
            self._state = RobotEpisodeStatus(False, False, None, None, 0)
            self._observation = self._observe()
            return RobotResetResult(
                self._observation,
                {
                    "environment": self._environment,
                    "reset_context": context.to_dict(),
                    "seed_lifecycle": self._environment["seed_lifecycle"],
                    "initialization": self._environment["initialization"],
                    "runtime_provenance": {
                        "benchmark": "robomme",
                        "revision": REVISION if self._verified else None,
                        "assets_verified": False,
                    },
                },
            )
        except BaseException:
            self._fail()
            raise

    def execute(self, action: RobotAction) -> RobotTransition:
        with self._lock:
            self._active()
            if self._state.done:
                raise RobotProtocolError("cannot execute after RoboMME termination")
            if not isinstance(action, RobotAction) or action.kind != "continuous":
                raise RobotProtocolError("RoboMME requires a continuous absolute joint action")
            values = action.arguments.get("values")
            if (
                not isinstance(values, Sequence)
                or isinstance(values, (str, bytes))
                or len(values) != 8
                or any(type(item) not in (int, float) or not math.isfinite(item) for item in values)
            ):
                raise RobotProtocolError("RoboMME requires exactly eight finite action values")
            return self._executor.submit(self._step, tuple(values)).result()

    def _step(self, values: tuple[float, ...]) -> RobotTransition:
        assert self._state is not None
        steps = self._state.episode_steps_used + 1
        before = self._audit()
        try:
            result = self._benchmark.step({"actions": np.asarray(values, dtype=np.float64)})
            observed = self._benchmark._env
            if not isinstance(observed, _Observed) or observed.latest is None:
                raise RobotEvidenceError("upstream RoboMME step did not expose terminal flags")
            raw, info = result.obs, result.info
            terminated, truncated = observed.latest[2:4]
            if not isinstance(info, Mapping):
                raise RobotProtocolError("RoboMME step info must be a mapping")
            status = info.get("status")
            if status == "error":
                raise RuntimeError(
                    f"RoboMME step failed: {info.get('error_message', 'unknown error')}"
                )
            ended, exhausted = _flag(terminated), _flag(truncated)
            if type(result.done) is not bool or result.done != (ended or exhausted):
                raise RobotProtocolError(
                    "upstream RoboMME done disagrees with captured terminal flags"
                )
            if status not in {"ongoing", "success", "fail", "timeout"}:
                raise RobotProtocolError(f"unsupported RoboMME status {status!r}")
            if (
                (status == "ongoing" and (ended or exhausted))
                or (status == "fail" and not ended)
                or (status == "timeout" and not exhausted)
            ):
                raise RobotProtocolError("RoboMME status and terminal flags disagree")
            # Official evaluation waits for terminal flags, even if success
            # appears in the wrapper's intermediate status.
            # Official MME-VLA loop checks step > 1300 before accepting success.
            timeout = steps > 1300
            success = False if timeout else status == "success" if ended or exhausted else None
            terminal = ended and not timeout
            truncated = timeout or exhausted
            reason = "external_horizon" if timeout else status if terminal or truncated else None
            self._record(raw, initial=False)
            self._state = RobotEpisodeStatus(terminal, truncated, success, reason, steps)
            self._observation = self._observe()
            after = self._audit()
            previous, current = before["native_control_steps"], after["native_control_steps"]
            delta = current - previous if previous is not None and current is not None else None
            return RobotTransition(
                self._observation,
                steps,
                terminal,
                truncated,
                success,
                reason,
                info={
                    "step_unit": "external_action",
                    "requested_action": list(values),
                    "native_before": before,
                    "native_after": after,
                    "native_control_delta": delta,
                    "official_status": status,
                },
            )
        except BaseException:
            self._fail()
            raise

    def _record(self, raw: Any, *, initial: bool) -> None:
        if not isinstance(raw, Mapping):
            raise RobotProtocolError("RoboMME observations must contain aligned frame lists")
        columns = [
            raw.get(key)
            for key in (
                "front_rgb_list",
                "wrist_rgb_list",
                "joint_state_list",
                "gripper_state_list",
            )
        ]
        if any(value is None for value in columns):
            raise RobotEvidenceError("RoboMME observation is missing a history column")
        lengths = [len(value) for value in columns]
        if not lengths[0] or len(set(lengths)) != 1 or (not initial and lengths[0] != 1):
            raise RobotProtocolError("RoboMME frame lists must align; step returns one frame")
        batch, refs = [], {}
        for front, wrist, joints, gripper in zip(*columns, strict=True):
            state = _array(joints).reshape(-1)
            grip = _array(gripper).reshape(-1)
            if len(state) != 7 or len(grip) < 1:
                raise RobotProtocolError(
                    "RoboMME frame needs seven joints and at least one gripper value"
                )
            values = [float(item) for item in state] + [float(grip[0])]
            if not all(math.isfinite(item) for item in values):
                raise RobotProtocolError("RoboMME history contains nonfinite robot state")
            frame = {"state": values}
            for name, image in (("front", front), ("wrist", wrist)):
                image = _array(image)
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                    raise RobotProtocolError("RoboMME camera frames must be uint8 HxWx3 RGB")
                ref = self._store.ref(
                    self._store.put(
                        _encode_png(image), type_="image/png", created_by="robomme-backend"
                    )
                )
                refs[ref.id] = ref
                frame[name] = ref.id
            batch.append(frame)
        if self._history is None:
            self._history = History(
                self._environment["reset_context"]["episode_id"],
                len(batch) - 1,
                batch,
                tuple(refs.values()),
            )
        else:
            self._history = self._history.append(batch, tuple(refs.values()))

    def _observe(self) -> RobotObservation:
        assert self._history is not None
        frame = self._history.frames[-1]
        return RobotObservation(
            state={
                "proprio": {
                    "joint_pos": list(frame["state"][:7]),
                    "gripper_qpos": list(frame["state"][7:]),
                },
                "instruction": self._instruction,
                "public_history": self._history,
            },
            artifact_refs=tuple(self._history.ref(frame[key]) for key in ("front", "wrist")),
            timestamp=datetime.now(timezone.utc).isoformat(),
            backend_metadata={
                "backend": self._environment["backend"],
                "environment": self._environment,
                "artifact_roles": {"fixed_camera": frame["front"], "wrist_camera": frame["wrist"]},
                "step_unit": "external_action",
            },
        )

    def _audit(self) -> dict[str, int | None]:
        result = {"native_control_steps": None, "non_demo_steps": None}
        current, seen = self._benchmark._env if self._benchmark is not None else None, set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            for name, field in (
                ("_elapsed_steps", "native_control_steps"),
                ("steps_without_demonstration", "non_demo_steps"),
            ):
                value = vars(current).get(name)
                if value is not None:
                    array = _array(value)
                    if array.size == 1 and array.dtype.kind in "iu" and int(array.item()) >= 0:
                        result[field] = int(array.item())
            current = vars(current).get("env")
        return result

    def _active(self) -> None:
        self._open()
        if self._state is None or self._observation is None:
            raise RobotEvidenceError("RoboMME episode state is unknown; reset is required")

    def _dispose(self) -> None:
        benchmark, self._benchmark = self._benchmark, None
        if benchmark is not None:
            observed = benchmark._env
            benchmark.cleanup()
            if observed is not None and observed.failure is not None:
                raise observed.failure

    def _fail(self) -> None:
        self._state, self._observation = None, None
        self._unknown = True
        self._abort()
