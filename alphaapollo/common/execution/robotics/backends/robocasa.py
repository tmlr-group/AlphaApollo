# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""RoboCasa365 adapter for the backend-neutral robot execution contract.

Scenes are pinned per prepared row: the row carries one
``(task_name, layout_id, style_id, obj_instance_split)`` scenario of the
official RoboCasa365 v1.0.1 registry. The pinned build deliberately passes
``split=None`` with an explicit ``layout_and_style_ids`` pair — the upstream
``create_env`` split branches overwrite pinned pairs — while
``obj_instance_split`` keeps the leaderboard-matched object pool
(``"pretrain"`` scenes and objects; ``"target"`` for the disjoint diagnostic
split). The simulator seed is not scene metadata on the merged contract: it
arrives per episode through ``EpisodeResetContext.simulator_seed``.

Upstream constructs every environment with ``ignore_done=True``, so the
simulator's ``done`` never ends an episode. The consuming RobotEnvironment or
episode controller enforces the prepared policy budget. The native
``_check_success`` oracle alone decides success.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import logging
import math
import re
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import Any, Protocol

from alphaapollo.common.artifacts.schemas import ArtifactRef, require_json_value
from alphaapollo.common.execution.robotics.geometry import ground_metric_depth
from alphaapollo.common.execution.robotics.protocol import (
    RobotEvidenceError,
    RobotProtocolError,
)
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    RobotAction,
    RobotEpisodeStatus,
    RobotGroundedPoint,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)
from alphaapollo.common.execution.workspace import ArtifactStore

logger = logging.getLogger(__name__)


class _RoboCasaProtocolValueError(RobotProtocolError, ValueError):
    """Protocol error that preserves direct-backend ``ValueError`` catches."""


class _RoboCasaEvidenceValueError(RobotEvidenceError, ValueError):
    """Evidence error that preserves direct-backend ``ValueError`` catches."""


class _RoboCasaProtocolTypeError(RobotProtocolError, TypeError):
    """Protocol error that preserves direct-backend ``TypeError`` catches."""


ImageEncoder = Callable[[Any], bytes]
DepthConverter = Callable[[Any, Any], Any]
Clock = Callable[[], str]
EnvironmentFactory = Callable[[RobotTask, int], "RoboCasaEnvironment"]

_SCENE_FIELDS = ("task_name", "layout_id", "style_id", "obj_instance_split")
_OBJECT_INSTANCE_SPLITS = frozenset({"pretrain", "target"})
# The pinned robosuite stores OpenGL buffers unflipped (IMAGE_CONVENTION
# "opengl"), so RoboCasa frames arrive bottom-up exactly like LIBERO's; the
# declaration travels with every observation so the public projection flips
# at the boundary instead of each consumer guessing (#388's lesson).
_ROBOCASA_IMAGE_ORIENTATION = "raw"


class RoboCasaEnvironment(Protocol):
    """The small upstream surface used by :class:`RoboCasaBackend`."""

    layout_id: int
    style_id: int
    action_dim: int

    def reset(self) -> Mapping[str, Any]: ...

    def step(self, action: Sequence[float]) -> tuple[Any, Any, Any, Any]: ...

    def get_ep_meta(self) -> Mapping[str, Any]: ...

    def _check_success(self) -> Any: ...

    def close(self) -> None: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _camera_metadata(environment: Any, raw: Any) -> dict[str, Any]:
    """Best-effort intrinsics/extrinsics per observed camera for geometric tools.

    Camera names and render sizes are derived from the observation's image
    keys, so this tracks whatever camera set the RoboCasa scene exposes.
    Absent metadata is not an error: inspection tools report it as unavailable.
    """

    try:
        from robosuite.utils import camera_utils
    except ImportError:
        return {}
    sim = getattr(environment, "sim", None)
    if sim is None or not isinstance(raw, Mapping):
        return {}
    cameras: dict[str, Any] = {}
    for key, value in raw.items():
        name = str(key)
        if not (name.endswith("_image") or name.endswith("_rgb")):
            continue
        shape = getattr(value, "shape", None)
        if not shape or len(shape) < 2:
            continue
        camera_name = name.rsplit("_", 1)[0]
        height, width = int(shape[0]), int(shape[1])
        try:
            intrinsics = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, height, width)
            extrinsics = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        except Exception:  # noqa: BLE001 - a missing camera only skips its metadata
            continue
        cameras[name] = {
            "name": camera_name,
            "height": height,
            "width": width,
            "intrinsics": [[float(v) for v in row] for row in intrinsics],
            "extrinsics": [[float(v) for v in row] for row in extrinsics],
        }
    return cameras


def _action_array(values: Sequence[float]) -> Any:
    """Hand robosuite a mutable array; composite controllers slice and copy it.

    A tuple breaks robosuite's mobile-base controllers, which call
    ``action.copy()`` on their slice of the action vector.
    """

    import numpy as np

    return np.asarray(values, dtype=np.float64)


def _encode_png(image: Any) -> bytes:
    """Encode an RGB observation without importing robotics extras at module load."""

    try:
        import imageio.v3 as iio
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "RoboCasa image encoding requires the optional robotics dependencies"
        ) from exc
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"RoboCasa RGB image must have HxWx3 shape, got {array.shape}")
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    return iio.imwrite("<bytes>", array, extension=".png")


def _json_value(value: Any, *, path: str) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    elif hasattr(value, "item") and callable(value.item):
        value = value.item()
    if isinstance(value, Mapping):
        value = {str(key): _json_value(item, path=f"{path}.{key}") for key, item in value.items()}
    elif isinstance(value, tuple):
        value = [_json_value(item, path=f"{path}[]") for item in value]
    elif isinstance(value, list):
        value = [_json_value(item, path=f"{path}[]") for item in value]
    require_json_value(value, path=path)
    return value


def _scalar_bool(value: Any, *, name: str) -> bool:
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except ValueError as exc:
            raise ValueError(f"{name} must be scalar") from exc
    if not isinstance(value, (bool, int)):
        raise TypeError(f"{name} must be bool-like")
    return bool(value)


def _resolve_action_dim(environment: Any) -> int:
    """Resolve the native controller width and fail closed when unavailable."""

    raw = getattr(environment, "action_dim", None)
    if raw is not None:
        if isinstance(raw, bool) or not isinstance(raw, Integral) or raw < 1:
            raise ValueError("RoboCasa environment action_dim must be a positive integer")
        return int(raw)

    action_spec = getattr(environment, "action_spec", None)
    shape = getattr(action_spec, "shape", None)
    if (
        shape is not None
        and not isinstance(shape, (str, bytes))
        and isinstance(shape, Sequence)
        and len(shape) == 1
        and isinstance(shape[0], Integral)
        and not isinstance(shape[0], bool)
        and shape[0] >= 1
    ):
        return int(shape[0])
    raise RuntimeError(
        "RoboCasa environment exposes no usable action_dim or one-dimensional action_spec; "
        "refusing to send an unchecked action vector"
    )


def _scene_metadata(task: RobotTask) -> dict[str, Any]:
    if task.benchmark.lower() != "robocasa":
        raise _RoboCasaProtocolValueError(
            f"RoboCasaBackend cannot reset benchmark {task.benchmark!r}; expected 'robocasa'"
        )
    metadata = dict(task.backend_metadata)
    missing = [field for field in _SCENE_FIELDS if field not in metadata]
    if missing:
        raise _RoboCasaEvidenceValueError(f"RoboCasa task metadata is missing {missing}")
    task_name = metadata["task_name"]
    if not isinstance(task_name, str) or not task_name.strip():
        raise _RoboCasaProtocolValueError("RoboCasa task_name must be a non-empty string")
    obj_instance_split = metadata["obj_instance_split"]
    if obj_instance_split not in _OBJECT_INSTANCE_SPLITS:
        raise _RoboCasaProtocolValueError(
            "RoboCasa obj_instance_split must be 'pretrain' or 'target', got "
            f"{obj_instance_split!r}"
        )
    scene = {
        "task_name": task_name.strip(),
        "obj_instance_split": str(obj_instance_split),
    }
    for field in ("layout_id", "style_id"):
        value = metadata[field]
        if isinstance(value, bool) or not isinstance(value, int):
            raise _RoboCasaProtocolTypeError(f"RoboCasa {field} must be an integer")
        if value < 1:
            raise _RoboCasaProtocolValueError(f"RoboCasa {field} must be a positive integer")
        scene[field] = value
    return scene


def validate_robocasa_task(task: RobotTask) -> None:
    """Validate a prepared RoboCasa task without acquiring simulator resources.

    Episode planners use this boundary before constructing a Backend;
    ``_scene_metadata`` remains the single scenario authority reused by
    :meth:`RoboCasaBackend.reset`.
    """

    if not isinstance(task, RobotTask):
        raise TypeError("task must be a RobotTask")
    _scene_metadata(task)


def _runtime_provenance(task: RobotTask) -> dict[str, Any] | None:
    """Measure source checkouts; archive installs remain diagnostic-only.

    Missing Git evidence is absence, never a copy of the prepared declaration.
    The formal controller rejects that absence; diagnostic consumers can run.
    """

    expected = re.fullmatch(
        r"robocasa-([0-9a-f]{40})\+robosuite-([0-9a-f]{40})", task.environment_version
    )
    if expected is None:
        return None
    revisions: dict[str, str] = {}
    for name, revision in zip(("robocasa", "robosuite"), expected.groups(), strict=True):
        module = importlib.import_module(name)
        source = getattr(module, "__file__", None)
        if not isinstance(source, str):
            raise _RoboCasaEvidenceValueError(f"cannot locate imported {name} source")
        root = Path(source).resolve().parent
        try:
            # Git discovery can escape an ignored .venv into its enclosing
            # project. Its HEAD is evidence only if it tracks this package.
            subprocess.run(
                ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", Path(source).name],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            measured = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            dirty = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        if measured != revision or dirty:
            raise _RoboCasaProtocolValueError(
                f"{name} runtime must be the clean prepared checkout {revision}; got {measured}"
            )
        revisions[name] = measured
    if revisions["robocasa"] != task.backend_metadata.get("source_revision"):
        raise _RoboCasaProtocolValueError(
            "RoboCasa runtime disagrees with prepared source_revision"
        )
    return {
        "benchmark": "robocasa",
        "revision": revisions["robocasa"],
        "robosuite_revision": revisions["robosuite"],
    }


def create_robocasa_environment(
    task: RobotTask,
    simulator_seed: int,
    *,
    camera_height: int | None = None,
    camera_width: int | None = None,
    enable_depth: bool = False,
) -> RoboCasaEnvironment:
    """Create the exact scenario emitted by ``prepare_robocasa``.

    Imports stay inside the factory so base AlphaApollo does not require the
    RoboCasa runtime, MuJoCo, or NumPy merely to import execution contracts.
    ``camera_height``/``camera_width`` default to the raw ``create_env``
    resolution (128) when not provided; the canonical profile pins the
    official eval resolution 256 instead (see UPSTREAM.md).
    """

    if isinstance(simulator_seed, bool) or not isinstance(simulator_seed, int):
        raise _RoboCasaProtocolTypeError("RoboCasa simulator_seed must be an integer")
    if simulator_seed < 0:
        raise _RoboCasaProtocolValueError("RoboCasa simulator_seed must be non-negative")
    if simulator_seed >= 2**32:
        # numpy's global seed range; rejecting here keeps the failure in
        # this module's error contract instead of a bare ValueError from
        # np.random.seed deep inside a reset.
        raise _RoboCasaProtocolValueError("RoboCasa simulator_seed must be below 2**32")
    scene = _scene_metadata(task)
    try:
        from robocasa.utils.env_utils import create_env
    except ImportError as exc:
        raise RuntimeError(
            "creating a RoboCasa backend requires the optional 'robocasa' dependencies"
        ) from exc
    options = {
        "env_name": scene["task_name"],
        # split is deliberately None: the upstream split branches discard a
        # pinned pair (they randomize it from the split pool), so the object
        # pool is pinned through obj_instance_split instead.
        "split": None,
        "layout_and_style_ids": [(scene["layout_id"], scene["style_id"])],
        "obj_instance_split": scene["obj_instance_split"],
        "seed": int(simulator_seed),
        "render_onscreen": False,
    }
    if camera_height is not None and camera_width is not None:
        options["camera_heights"] = int(camera_height)
        options["camera_widths"] = int(camera_width)
    if enable_depth:
        options["camera_depths"] = True
    # Some fixture geometry draws read the *global* numpy stream (e.g.
    # counter collision-block rgba), which shifts placement retries and with
    # them the seeded env rng's consumption sequence — so the same pinned
    # scene could rebuild with different objects and a different
    # instruction. Pinning the global stream to the scenario seed removes
    # that coupling; note upstream construction is not fully deterministic
    # beyond it (full re-derivation is the authoritative gate — see
    # data_preprocess/robotics/UPSTREAM.md).
    import numpy as np

    np.random.seed(int(simulator_seed))
    return create_env(**options)


def _default_depth_converter(environment: Any, depth: Any) -> Any:
    try:
        from robosuite.utils import camera_utils
    except ImportError as exc:
        raise RuntimeError(
            "RoboCasa depth conversion requires the optional robosuite dependency"
        ) from exc
    sim = getattr(environment, "sim", None)
    if sim is None:
        raise RuntimeError("RoboCasa environment exposes no simulator for depth conversion")
    return camera_utils.get_real_depth_map(sim, depth)


class RoboCasaBackend:
    """Execute one prepared RoboCasa scene through its native success oracle."""

    def __init__(
        self,
        *,
        environment_factory: EnvironmentFactory = create_robocasa_environment,
        artifact_store: ArtifactStore | None = None,
        environment_version: str | None = None,
        camera_height: int | None = None,
        camera_width: int | None = None,
        enable_depth: bool = False,
        image_encoder: ImageEncoder = _encode_png,
        depth_converter: DepthConverter = _default_depth_converter,
        clock: Clock = _utc_now,
    ) -> None:
        if not callable(environment_factory):
            raise TypeError("environment_factory must be callable")
        if artifact_store is not None and not isinstance(artifact_store, ArtifactStore):
            raise TypeError("artifact_store must be an ArtifactStore")
        if not isinstance(enable_depth, bool):
            raise TypeError("enable_depth must be a bool")
        if environment_version is not None:
            if not isinstance(environment_version, str) or not environment_version.strip():
                raise ValueError(
                    "RoboCasa environment_version must be a non-empty string when provided"
                )
            environment_version = environment_version.strip()
        for name, value in (("camera_height", camera_height), ("camera_width", camera_width)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"RoboCasa {name} must be a positive integer when provided")
        if (camera_height is None) != (camera_width is None):
            raise ValueError("RoboCasa camera_height and camera_width must be provided together")
        if not callable(image_encoder):
            raise TypeError("image_encoder must be callable")
        if not callable(depth_converter):
            raise TypeError("depth_converter must be callable")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._environment_factory = (
            (
                lambda task, simulator_seed: create_robocasa_environment(
                    task,
                    simulator_seed,
                    camera_height=camera_height,
                    camera_width=camera_width,
                    enable_depth=enable_depth,
                )
            )
            if environment_factory is create_robocasa_environment
            else environment_factory
        )
        self._uses_native_factory = environment_factory is create_robocasa_environment
        self._artifact_store = artifact_store
        self._environment_version = environment_version
        self._enable_depth = enable_depth
        self._image_encoder = image_encoder
        self._depth_converter = depth_converter
        self._clock = clock
        self._environment: RoboCasaEnvironment | None = None
        self._task: RobotTask | None = None
        self._environment_metadata: dict[str, Any] | None = None
        self._observation: RobotObservation | None = None
        self._cameras: dict[str, Any] = {}
        self._depth_maps: dict[str, Any] = {}
        self._terminated = False
        self._truncated = False
        self._success: bool | None = None
        self._termination_reason: str | None = None
        self._steps_used = 0
        self._action_dim: int | None = None
        self._closed = False
        # The native environment owns an offscreen GL context, and MuJoCo
        # binds that context to the thread it was created on: rendering from
        # any other thread returns a partially written buffer instead of
        # raising. One episode is driven from more than one thread (the
        # evaluation controller resets and settles it, the Agent runtime
        # steps it from a slot worker), so the affinity lives with the
        # resource; every context-touching call is marshalled onto this
        # single worker, matching the LIBERO backend.
        self._gl_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._gl_thread: threading.Thread | None = None
        self._gl_lock = threading.Lock()

    def _on_gl_thread(self, operation: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        """Run one context-touching operation on this Backend's own thread."""

        # Re-entrant calls already hold the thread; submitting again would
        # deadlock against the single worker that is running them.
        if self._gl_thread is not None and threading.current_thread() is self._gl_thread:
            return operation(*args, **kwargs)
        with self._gl_lock:
            if self._gl_executor is None:
                self._gl_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="robocasa-gl",
                )
                self._gl_thread = self._gl_executor.submit(threading.current_thread).result()
            executor = self._gl_executor
        return executor.submit(operation, *args, **kwargs).result()

    def _shutdown_gl_executor(self) -> None:
        """Release the worker that owns the native GL context, if present."""

        with self._gl_lock:
            executor, self._gl_executor = self._gl_executor, None
            worker, self._gl_thread = self._gl_thread, None
        if executor is not None and threading.current_thread() is not worker:
            executor.shutdown(wait=True)

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def truncated(self) -> bool:
        return self._truncated

    @property
    def success(self) -> bool | None:
        return self._success

    @property
    def termination_reason(self) -> str | None:
        return self._termination_reason

    @property
    def steps_used(self) -> int:
        return self._steps_used

    def status(self) -> RobotEpisodeStatus:
        """Return one atomic public snapshot of the episode lifecycle."""

        self._require_open()
        return RobotEpisodeStatus(
            terminated=self._terminated,
            truncated=self._truncated,
            success=self._success,
            termination_reason=self._termination_reason,
            episode_steps_used=self._steps_used,
        )

    def reset(
        self,
        task: RobotTask,
        context: EpisodeResetContext,
    ) -> RobotResetResult:
        self._require_open()
        # Invalidate before scene/version validation: a failed re-reset must
        # leave no stale environment or task available to observe/execute.
        self._invalidate_episode()
        if not isinstance(task, RobotTask):
            raise TypeError("task must be a RobotTask")
        if not isinstance(context, EpisodeResetContext):
            raise TypeError("context must be an EpisodeResetContext")
        scene = _scene_metadata(task)
        if context.initial_state_index != 0:
            raise _RoboCasaProtocolValueError(
                "RoboCasa supports only initial_state_index=0; the prepared row "
                "is itself the scenario (task, layout, style, object pool)"
            )
        # context.simulator_seed is validated by EpisodeResetContext itself;
        # the backend consumes it as the scenario seed for the pinned build.
        if (
            self._environment_version is not None
            and task.environment_version.strip() != self._environment_version
        ):
            # The sampled instructions depend on the robocasa/robosuite
            # checkout; running a task prepared on another one fails closed
            # here just like the LIBERO backend.
            raise _RoboCasaProtocolValueError(
                "RoboCasa environment_version mismatch: the prepared task requires "
                f"{task.environment_version!r}, this backend serves "
                f"{self._environment_version!r}"
            )
        provenance = (
            _runtime_provenance(task)
            if self._uses_native_factory and "source_revision" in task.backend_metadata
            else None
        )
        try:
            environment = self._on_gl_thread(
                self._environment_factory,
                task,
                context.simulator_seed,
            )
        except BaseException:
            # The factory itself runs on the GL worker, so an exception here
            # happens before the reset cleanup below has an environment to
            # close.  Tear down the worker as well, otherwise a failed reset
            # leaves a live native-context thread behind.
            self._shutdown_gl_executor()
            raise
        # Published on every observation of the episode: the public
        # projection reads image_orientation from here (#388 lesson: an
        # undeclared orientation is what corrupted planner frames).
        seed_lifecycle = {
            "simulator_seed_applied": True,
            "environment_reused": False,
            "seed_scope": "episode",
        }
        environment_metadata = {
            "backend": "robocasa",
            "benchmark": task.benchmark,
            "task_id": task.task_id,
            "environment_version": task.environment_version,
            "backend_metadata": dict(task.backend_metadata),
            "image_orientation": _ROBOCASA_IMAGE_ORIENTATION,
            "reset_context": context.to_dict(),
            "seed_lifecycle": seed_lifecycle,
            **scene,
        }
        try:
            raw_observation = self._on_gl_thread(environment.reset)
            action_dim = _resolve_action_dim(environment)
            cameras = self._on_gl_thread(_camera_metadata, environment, raw_observation)
            self._validate_reset(environment, task, scene)
            # The oracle decides the episode, so a scene already satisfying it
            # would score a success no policy earned.  LIBERO refuses the same
            # initial state; a mis-prepared scene is a preparation bug.
            if _scalar_bool(self._on_gl_thread(environment._check_success), name="_check_success"):
                # Protocol, matching the LIBERO classification of an initial
                # state that already satisfies the oracle.
                raise _RoboCasaProtocolValueError(
                    "RoboCasa scene is already successful at reset; refusing to score a "
                    "task the policy did not solve"
                )
            observation = self._convert_observation(
                raw_observation,
                task=task,
                cameras=cameras,
                environment=environment,
                environment_metadata=environment_metadata,
            )
        except BaseException:
            self._depth_maps = {}
            self._quiet_close(environment)
            raise

        self._environment = environment
        self._task = task
        self._observation = observation
        self._cameras = cameras
        self._environment_metadata = environment_metadata
        self._terminated = False
        self._truncated = False
        self._success = None
        self._termination_reason = None
        self._steps_used = 0
        self._action_dim = action_dim
        return RobotResetResult(
            observation=observation,
            info={
                "reset_context": context.to_dict(),
                "scene": scene,
                "action_dim": action_dim,
                "environment": dict(environment_metadata),
                "initial_success": False,
                "initial_states_available": 1,
                "seed_lifecycle": seed_lifecycle,
                **({"runtime_provenance": provenance} if provenance is not None else {}),
            },
        )

    def observe(self) -> RobotObservation:
        self._require_active("observe")
        observation = self._observation
        if observation is None:
            raise RuntimeError("reset must be called before observe")
        return observation

    def back_project(self, *, camera: str, pixel_x: int, pixel_y: int) -> RobotGroundedPoint:
        """Ground one raw camera pixel against the current metric depth."""
        self._require_active("back_project")
        if not self._enable_depth:
            raise RuntimeError("RoboCasa metric depth is disabled; set enable_depth=true")
        depth = self._depth_maps.get(camera)
        if depth is None:
            raise RuntimeError(f"current RoboCasa observation has no depth for camera {camera!r}")
        camera_meta = self._cameras.get(camera)
        if not isinstance(camera_meta, Mapping):
            raise ValueError(f"unknown camera {camera!r}; available: {sorted(self._depth_maps)}")
        width = int(camera_meta["width"])
        height = int(camera_meta["height"])
        if not 0 <= pixel_x < width or not 0 <= pixel_y < height:
            raise ValueError(
                f"pixel ({pixel_x}, {pixel_y}) is outside camera {camera!r} image {width}x{height}"
            )
        depth_m = self._depth_value(depth, pixel_x=pixel_x, pixel_y=pixel_y)
        observation = self.observe()
        return ground_metric_depth(
            camera=camera,
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            # The pinned robosuite stores the depth buffer bottom-up, while its
            # intrinsics pair with an extrinsic whose y axis counts upright
            # image rows: the two rows are mirror images, and using one for
            # both mirrors the grounded point about the optical axis (the
            # defect a2472cd2 fixed for LIBERO).
            calibration_pixel_x=pixel_x,
            calibration_pixel_y=height - 1 - pixel_y,
            image_width=width,
            image_height=height,
            depth_m=depth_m,
            intrinsics=camera_meta["intrinsics"],
            camera_to_world=camera_meta["extrinsics"],
            steps_used=self._steps_used,
            observation_timestamp=observation.timestamp,
        )

    def preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        """Read arm-only nominal targets without stepping or updating the composite controller."""
        return self._on_gl_thread(self._preview_actions_bound, actions)

    def _preview_actions_bound(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        from alphaapollo.common.execution.robotics.pose import osc_target_preview
        from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

        self._require_active("preview_actions")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot preview actions after the RoboCasa episode is terminal")
        if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
            raise ValueError("preview_actions requires 1..50 RobotAction values")
        if not 1 <= len(actions) <= 50 or any(not isinstance(a, RobotAction) for a in actions):
            raise ValueError("preview_actions requires 1..50 RobotAction values")
        _, _, arm, gripper, parts, splits, hybrid = self._arm_control_layout()
        arm_start, arm_end = splits[arm]
        grip_start, _ = splits[gripper]
        arm_actions = []
        for action in actions:
            values = self._action_values(action)
            for part in set(parts) - {arm, gripper}:
                start, end = splits[part]
                if any(value != 0 for value in values[start:end]):
                    raise ValueError("RoboCasa preview requires neutral base and torso commands")
            if hybrid and values[-1] != -1:
                raise ValueError("RoboCasa preview requires achieved-pose arm mode (-1)")
            arm_actions.append([*values[arm_start:arm_end], values[grip_start]])
        proprio = to_public_robot_observation(self._observation).proprioception
        if proprio is None or proprio.end_effector_frame != "world":
            raise ValueError("RoboCasa preview requires measured world-frame EEF pose")
        if (
            getattr(parts[arm], "input_ref_frame", "world") == "base"
            and proprio.base_quaternion_xyzw is None
        ):
            raise ValueError(
                "RoboCasa preview requires the current measured robot-base orientation"
            )
        result = osc_target_preview(
            parts[arm],
            arm_actions,
            current_position=proprio.end_effector_position_m,
            current_quaternion=proprio.end_effector_quaternion_xyzw,
            current_base_quaternion=proprio.base_quaternion_xyzw,
            goal_update_mode="achieved" if hybrid else None,
        )
        result["limitations"] += " RoboCasa preview supports neutral base/torso, arm mode only."
        return result

    def execute(self, action: RobotAction) -> RobotTransition:
        self._require_active("execute")
        if not isinstance(action, RobotAction):
            raise TypeError("action must be a RobotAction")
        if self._terminated or self._truncated:
            raise RuntimeError("cannot execute an action after the RoboCasa episode is terminal")
        if action.kind == "eef_pose":
            try:
                values = self._on_gl_thread(self._pose_action_values, action)
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise _RoboCasaProtocolValueError(str(exc)) from exc
        else:
            values = self._action_values(action)
        previous_steps = self._steps_used
        native_step_completed = False
        try:
            result = self._on_gl_thread(self._environment.step, _action_array(values))
            native_step_completed = True
            if (
                not isinstance(result, Sequence)
                or isinstance(result, (str, bytes))
                or len(result) != 4
            ):
                raise ValueError("RoboCasa env.step must return (observation, reward, done, info)")
            raw_observation, reward, done, raw_info = result
            if not isinstance(raw_info, Mapping):
                raise TypeError("RoboCasa env.step info must be a mapping")
            steps_used = self._steps_used + 1
            succeeded = _scalar_bool(
                self._on_gl_thread(self._environment._check_success), name="_check_success"
            )
            ended = _scalar_bool(done, name="done")
            terminated = succeeded
            truncated = not succeeded and ended
            success = succeeded if terminated or truncated else None
            if terminated:
                termination_reason = "task_success"
            elif ended:
                termination_reason = "environment_done"
            else:
                termination_reason = None
            # Wrist and mobile-base cameras move with the robot. Pair this
            # frame's depth with its current pose, dropping stale calibration
            # if the camera metadata is no longer available.
            self._cameras = self._on_gl_thread(_camera_metadata, self._environment, raw_observation)
            observation = self._convert_observation_after_step(
                raw_observation,
                task=self._task,
            )
            info = self._transition_info(raw_info, reward)
            transition = RobotTransition(
                observation=observation,
                steps_used=steps_used,
                terminated=terminated,
                truncated=truncated,
                success=success,
                termination_reason=termination_reason,
                info=info,
            )
        except BaseException:
            # Once env.step has returned, one native Action was consumed even
            # when post-step validation cannot publish a Transition.
            consumed_steps = previous_steps + int(native_step_completed)
            self._invalidate_episode(steps_used=consumed_steps)
            raise

        self._steps_used = steps_used
        self._terminated = terminated
        self._truncated = truncated
        self._success = success
        self._termination_reason = termination_reason
        self._observation = observation
        return transition

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Closing resources must not erase the measured episode outcome.
        self._task = None
        self._environment_metadata = None
        self._observation = None
        self._cameras = {}
        self._action_dim = None
        try:
            self._close_environment()
        finally:
            # Capture before nulling: a worker cannot join itself, and
            # close() reached from the GL thread (a marshalled teardown
            # fault) must leave the worker to the interpreter, the same
            # trade the LIBERO backend makes.
            self._shutdown_gl_executor()

    def _validate_reset(
        self,
        environment: RoboCasaEnvironment,
        task: RobotTask,
        scene: Mapping[str, Any],
    ) -> None:
        if int(environment.layout_id) != scene["layout_id"]:
            raise _RoboCasaProtocolValueError("RoboCasa reset produced a different layout_id")
        if int(environment.style_id) != scene["style_id"]:
            raise _RoboCasaProtocolValueError("RoboCasa reset produced a different style_id")
        metadata = self._on_gl_thread(environment.get_ep_meta)
        if not isinstance(metadata, Mapping):
            raise _RoboCasaProtocolTypeError("RoboCasa get_ep_meta must return a mapping")
        instruction = str(metadata.get("lang", "")).strip()
        # Strip both sides: a prepared instruction with stray whitespace must
        # not spuriously fail the correct scene (LIBERO compares the same way).
        if instruction != task.instruction.strip():
            raise _RoboCasaProtocolValueError(
                "RoboCasa reset instruction does not match the prepared task; "
                "refusing to run a different sampled scene"
            )

    def _convert_observation(
        self,
        raw: Any,
        *,
        task: RobotTask | None,
        cameras: Mapping[str, Any] | None = None,
        environment: Any | None = None,
        environment_metadata: Mapping[str, Any] | None = None,
    ) -> RobotObservation:
        if not isinstance(raw, Mapping):
            raise TypeError("RoboCasa observation must be a mapping")
        resolved_cameras = self._cameras if cameras is None else cameras
        depth_warnings = self._update_depth_maps(
            raw,
            environment=environment or self._environment,
            cameras=resolved_cameras,
        )
        state: dict[str, Any] = {}
        artifact_refs: list[ArtifactRef] = []
        artifact_roles: dict[str, str] = {}
        for key, value in raw.items():
            name = str(key)
            if name.endswith("_depth"):
                continue
            if name.endswith("_image") or name.endswith("_rgb"):
                if value is None:
                    continue
                if self._artifact_store is None:
                    raise RuntimeError(
                        f"RoboCasa observation contains {name!r}, but no artifact_store "
                        "was configured"
                    )
                encoded = self._image_encoder(value)
                if not isinstance(encoded, bytes):
                    raise TypeError("image_encoder must return bytes")
                artifact = self._artifact_store.put(
                    encoded,
                    type_="image/png",
                    created_by="robocasa-backend",
                )
                ref = self._artifact_store.ref(artifact)
                artifact_refs.append(ref)
                artifact_roles[name] = ref.id
                continue
            state[name] = _json_value(value, path=f"$.state.{name}")
        metadata: dict[str, Any] = {
            "backend": "robocasa",
            "artifact_roles": artifact_roles,
        }
        # The per-episode environment block (orientation, identity, scene)
        # rides every observation; on later steps it is the stored episode
        # metadata from reset.
        episode_environment = environment_metadata or self._environment_metadata
        if episode_environment is not None:
            metadata["environment"] = dict(episode_environment)
        # Pin the contract shape both in-process backends publish: robot state
        # nests under state.proprio (matching LIBERO), so consumers never need
        # to guess between nested and flat layouts.
        state = {"proprio": state}
        if resolved_cameras:
            metadata["cameras"] = dict(resolved_cameras)
        if depth_warnings:
            metadata["depth_warnings"] = depth_warnings
        if task is not None:
            metadata["task_id"] = task.task_id
        return RobotObservation(
            state=state,
            artifact_refs=tuple(artifact_refs),
            timestamp=self._clock(),
            backend_metadata=metadata,
        )

    @staticmethod
    def _depth_value(depth: Any, *, pixel_x: int, pixel_y: int) -> float:
        try:
            value = depth[pixel_y][pixel_x]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("depth buffer does not match the advertised camera size") from exc
        if hasattr(value, "item") and callable(value.item):
            value = value.item()
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            if len(value) != 1:
                raise ValueError("depth pixels must be scalar or single-channel")
            value = value[0]
        depth_m = float(value)
        if not math.isfinite(depth_m) or depth_m <= 0:
            raise ValueError(f"invalid metric depth {depth_m!r} at pixel ({pixel_x}, {pixel_y})")
        return depth_m

    def _update_depth_maps(
        self,
        raw: Mapping[str, Any],
        *,
        environment: Any,
        cameras: Mapping[str, Any],
    ) -> list[str]:
        """Refresh the backend-private depth maps, degrading instead of raising.

        Depth is an opt-in grounding side channel. A conversion fault must cost
        the episode its ``back_project`` support for that camera, never the
        camera images, the proprio state, or the terminal transition that the
        observation carries, so failures are reported and the camera is simply
        left ungrounded.
        """

        self._depth_maps = {}
        if not self._enable_depth:
            return []
        maps: dict[str, Any] = {}
        warnings: list[str] = []
        for key, value in raw.items():
            name = str(key)
            if not name.endswith("_depth") or value is None:
                continue
            base = name[: -len("_depth")]
            camera = next(
                (
                    candidate
                    for candidate in (f"{base}_image", f"{base}_rgb", base)
                    if candidate in cameras
                ),
                None,
            )
            if camera is None:
                continue
            if environment is None:
                warnings.append(
                    f"{camera}: RoboCasa environment is unavailable for depth conversion"
                )
                continue
            try:
                maps[camera] = self._depth_converter(environment, value)
            except Exception as exc:  # noqa: BLE001 - optional grounding data degrades
                warnings.append(f"{camera}: {type(exc).__name__}: {exc}")
        self._depth_maps = maps
        for warning in warnings:
            logger.warning("RoboCasa depth unavailable (%s)", warning)
        return warnings

    def _convert_observation_after_step(
        self, raw: Any, *, task: RobotTask | None
    ) -> RobotObservation:
        """Publish the post-step state even when optional image storage fails."""

        try:
            return self._convert_observation(raw, task=task)
        except Exception as exc:
            if not isinstance(raw, Mapping):
                raise
            # A failed artifact encoder must not roll back the simulator step
            # or leave observe() returning the pre-step frame.  Preserve all
            # non-image state and annotate the degraded observation.
            state: dict[str, Any] = {}
            dropped: list[str] = []
            for key, value in raw.items():
                name = str(key)
                if name.endswith("_image") or name.endswith("_rgb") or name.endswith("_depth"):
                    continue
                try:
                    state[name] = _json_value(value, path=f"$.state.{name}")
                except Exception:
                    dropped.append(name)
            metadata: dict[str, Any] = {
                "backend": "robocasa",
                "artifact_roles": {},
                "observation_warning": (
                    f"observation conversion failed: {type(exc).__name__}: {exc}"
                ),
            }
            if self._environment_metadata is not None:
                metadata["environment"] = dict(self._environment_metadata)
            if self._cameras:
                metadata["cameras"] = self._cameras
            if task is not None:
                metadata["task_id"] = task.task_id
            if dropped:
                metadata["dropped_state_fields"] = dropped
            return RobotObservation(
                state={"proprio": state},
                artifact_refs=(),
                timestamp=self._clock(),
                backend_metadata=metadata,
            )

    @staticmethod
    def _transition_info(raw_info: Mapping[str, Any], reward: Any) -> dict[str, Any]:
        """Preserve a transition while dropping non-canonical auxiliary data."""

        info: dict[str, Any] = {}
        warnings: list[str] = []
        for key, value in raw_info.items():
            name = str(key)
            try:
                info[name] = _json_value(value, path=f"$.info.{name}")
            except Exception as exc:
                warnings.append(f"info.{name}: {type(exc).__name__}: {exc}")
        try:
            info["reward"] = _json_value(reward, path="$.reward")
        except Exception as exc:
            warnings.append(f"reward: {type(exc).__name__}: {exc}")
        if warnings:
            info["transition_warnings"] = warnings
        return info

    def _arm_control_layout(self) -> tuple[Any, Any, str, str, Mapping, Mapping, bool]:
        """Validate the named arm and neutral-body layout without changing controller state."""
        import numpy as np

        robots = getattr(self._environment, "robots", ())
        if len(robots) != 1:
            raise ValueError("control_arm requires exactly one RoboCasa robot")
        robot = robots[0]
        arms = tuple(robot.arms)
        if len(arms) != 1 or not isinstance(arms[0], str):
            raise ValueError("control_arm requires a single-arm RoboCasa robot")
        arm = arms[0]
        gripper = f"{arm}_gripper"
        composite = robot.composite_controller
        if composite.name not in {"BASIC", "HYBRID_MOBILE_BASE"}:
            raise ValueError(
                "control_arm requires a BASIC or HYBRID_MOBILE_BASE composite controller"
            )
        if tuple(composite.arms) != arms:
            raise ValueError("RoboCasa robot and controller arm identities disagree")
        parts = composite.part_controllers
        splits = composite._action_split_indexes
        if not isinstance(parts, Mapping) or not isinstance(splits, Mapping):
            raise ValueError("control_arm requires a named composite action layout")
        if not {arm, gripper} <= parts.keys() or parts.keys() != splits.keys():
            raise ValueError("control_arm requires matching arm/gripper controller action slices")
        if set(parts) - {arm, gripper, "base", "torso"}:
            raise ValueError("control_arm cannot hold unknown RoboCasa body-part controllers")
        if composite.grippers[gripper].dof != 1:
            raise ValueError("control_arm requires a one-dimensional parallel gripper command")
        hybrid = composite.name == "HYBRID_MOBILE_BASE"
        if hybrid and "base" not in parts:
            raise ValueError("HYBRID_MOBILE_BASE requires an explicit base controller")
        cursor = 0
        for part, bounds in sorted(splits.items(), key=lambda item: item[1][0]):
            start, end = bounds
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, Integral)
                or not isinstance(end, Integral)
                or start != cursor
                or end <= start
            ):
                raise ValueError("control_arm requires contiguous, disjoint native action slices")
            width = 1 if part == gripper else parts[part].control_dim
            if (
                isinstance(width, bool)
                or not isinstance(width, Integral)
                or end - start != width
                or (part == arm and width != 6)
            ):
                raise ValueError(
                    "control_arm controller widths do not match the native action layout"
                )
            cursor = end
        if cursor + int(hybrid) != self._action_dim:
            raise ValueError("control_arm composite layout does not cover the native action vector")
        for part in set(parts) - {arm, gripper}:
            controller = parts[part]
            if (
                (part == "base" and controller.name != "JOINT_VELOCITY")
                or (
                    part == "torso"
                    and (controller.name != "JOINT_POSITION" or controller.input_type != "delta")
                )
                or getattr(controller, "impedance_mode", "fixed") != "fixed"
            ):
                raise ValueError(f"control_arm cannot safely hold {part} with zero commands")
            for prefix in ("input", "output"):
                lower = np.asarray(getattr(controller, f"{prefix}_min"), dtype=float)
                upper = np.asarray(getattr(controller, f"{prefix}_max"), dtype=float)
                if (
                    lower.shape not in {(), (controller.control_dim,)}
                    or upper.shape not in {(), (controller.control_dim,)}
                    or not np.isfinite(lower).all()
                    or not np.isfinite(upper).all()
                    or (upper <= 0).any()
                    or not np.allclose(lower, -upper)
                ):
                    raise ValueError(f"control_arm requires zero-centered {part} command scaling")
        return robot, composite, arm, gripper, parts, splits, hybrid

    def _pose_action_values(self, action: RobotAction) -> tuple[float, ...]:
        """Map one arm target through the live composite layout, keeping the base still."""
        import numpy as np

        from alphaapollo.common.execution.robotics.pose import osc_action
        from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

        robot, composite, arm, gripper, parts, splits, hybrid = self._arm_control_layout()
        controller = parts[arm]
        # A previous VLA action may have selected base tracking (desired mode).
        # Our explicit arm mode uses the newly achieved EEF pose instead.
        if hybrid:
            controller.set_goal_update_mode("achieved")
        composite.update_state()
        proprio = to_public_robot_observation(self._observation).proprioception
        if proprio is None or proprio.end_effector_frame != "world":
            raise ValueError("control_arm requires measured world-frame RoboCasa EEF pose")
        arm_action = osc_action(
            controller,
            position=action.arguments["position"],
            quaternion_xyzw=action.arguments["quaternion_xyzw"],
            gripper_closed=action.arguments["gripper_closed"],
            current_position=proprio.end_effector_position_m,
            current_quaternion=proprio.end_effector_quaternion_xyzw,
        )
        commands = {arm: arm_action[:6], gripper: arm_action[6:]}
        if hybrid:
            commands["base_mode"] = -1
        values = robot.create_action_vector(commands)
        # The upstream helper silently ignores unrecognized part names. Verify
        # its result rather than allowing an apparently successful no-op.
        expected = np.zeros(self._action_dim)
        for part in (arm, gripper):
            start, end = splits[part]
            expected[start:end] = commands[part]
        if hybrid:
            expected[-1] = -1
        if np.shape(values) != expected.shape or not np.allclose(values, expected):
            raise ValueError("control_arm named action mapping changed uncontrolled body parts")
        return self._action_values(
            RobotAction(kind="continuous", arguments={"values": expected.tolist()})
        )

    def _action_values(self, action: RobotAction) -> tuple[float, ...]:
        if action.kind != "continuous":
            raise _RoboCasaProtocolValueError(
                f"RoboCasa actions require kind='continuous', got {action.kind!r}"
            )
        raw = action.arguments.get("values")
        if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
            raise _RoboCasaProtocolValueError(
                "RoboCasa actions require a numeric arguments.values array"
            )
        values: list[float] = []
        for index, value in enumerate(raw):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise _RoboCasaProtocolTypeError(f"RoboCasa action value {index} must be numeric")
            number = float(value)
            if not math.isfinite(number):
                raise _RoboCasaProtocolValueError(f"RoboCasa action value {index} must be finite")
            values.append(number)
        if not values:
            raise _RoboCasaProtocolValueError("RoboCasa action values must not be empty")
        if self._action_dim is None:
            raise RuntimeError("RoboCasa action dimension is unavailable; reset must be called")
        if len(values) != self._action_dim:
            raise _RoboCasaProtocolValueError(
                "RoboCasa action values have the wrong dimension: "
                f"expected {self._action_dim}, got {len(values)}"
            )
        return tuple(values)

    def _close_environment(self) -> None:
        environment = self._environment
        self._environment = None
        if environment is not None:
            self._on_gl_thread(environment.close)

    def _quiet_close(self, environment: RoboCasaEnvironment) -> None:
        """Release the simulator on a failure path without replacing the cause.

        A MuJoCo teardown fault raised here would surface instead of the reset
        or step failure that actually ended the episode, leaving the caller
        chasing the wrong error.
        """

        try:
            self._on_gl_thread(environment.close)
        except Exception:
            logger.warning("closing the RoboCasa environment failed", exc_info=True)

    def _invalidate_episode(self, *, steps_used: int = 0) -> None:
        """Discard the episode while preserving any completed native step count."""

        self._task = None
        self._environment_metadata = None
        self._observation = None
        self._cameras = {}
        self._depth_maps = {}
        self._terminated = False
        self._truncated = False
        self._success = None
        self._termination_reason = None
        self._steps_used = steps_used
        self._action_dim = None
        environment, self._environment = self._environment, None
        if environment is not None:
            self._quiet_close(environment)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("RoboCasa backend is closed")

    def _require_active(self, operation: str) -> None:
        self._require_open()
        if self._environment is None or self._task is None:
            raise RuntimeError(f"reset must be called before {operation}")


__all__ = [
    "RoboCasaBackend",
    "RoboCasaEnvironment",
    "create_robocasa_environment",
    "validate_robocasa_task",
]
