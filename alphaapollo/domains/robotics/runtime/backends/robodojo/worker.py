"""One isolated native harness benchmark per task, with serial Apollo RPC.

RoboDojoBenchmark owns construction, reset, observation conversion, termination
and scoring. This process owns transport, evidence and explicit diagnostic
step-limit extensions; the native success oracle remains authoritative.
"""

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import re
import socket
import sys
import uuid
from pathlib import Path

import numpy as np
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import PROTOCOL, TASK_HORIZONS
from alphadiana.data_preprocess.robotics.protocols.robodojo_memory import (
    TASK_HORIZONS as MEMORY_HORIZONS,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_official import (
    PROTOCOL as OFFICIAL_PROTOCOL,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_official import (
    TASK_HORIZONS as OFFICIAL_HORIZONS,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_panel import case_identity, native_panel

from alphaapollo.domains.robotics.runtime.backends import harness
from alphaapollo.domains.robotics.runtime.backends.robodojo import protocol
from alphaapollo.domains.robotics.runtime.backends.robodojo.control import Control

# Diana's robodojo_fast5x50 PROTOCOL (named so older Diana installs still import):
# the official streams of the Fast tasks, scored with the official exclusion rule.
FAST_OFFICIAL_LOOP_PROTOCOL = "robodojo_fast5x50_officialloop_v1"
OFFICIAL_EXCLUSION_PANELS = {OFFICIAL_PROTOCOL, FAST_OFFICIAL_LOOP_PROTOCOL}


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


# Measured robot and object state after reset and after each step, so two replays
# of one trace can be compared step by step. The reply to the evaluator keeps its
# original fields.
_TRACE_STATE = ("states", "eef_positions", "eef_quaternions_wxyz", "finger_joint_positions_m")
_ENV_ROOT = "/World/envs/env_0"


def _rigid_body_paths():
    """Rigid-body prims of env 0, listed once per reset as rdsim_agent_check lists them."""
    import omni.usd
    from pxr import Usd, UsdPhysics

    prim = omni.usd.get_context().get_stage().GetPrimAtPath(_ENV_ROOT)
    if not prim or not prim.IsValid():
        raise RuntimeError(f"RoboDojo stage has no {_ENV_ROOT}")
    return [str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def _body_poses(env, paths):
    """Rigid-body poses in the environment frame (world minus the env origin)."""
    from omni.physx import get_physx_interface

    physx = get_physx_interface()
    origin = env.env_origins[0]
    origin = np.asarray(origin.detach().cpu().numpy() if hasattr(origin, "detach") else origin)
    poses = {}
    for path in paths:
        pose = physx.get_rigidbody_transformation(path)
        if pose and pose.get("ret_val", True):
            poses[path[len(_ENV_ROOT) :]] = {
                "pos": (np.asarray(pose["position"], dtype=np.float64) - origin).tolist(),
                "quat_xyzw": np.asarray(pose["rotation"], dtype=np.float64).tolist(),
            }
    return poses


def _observed_state(observation, bodies):
    state = {
        name: np.asarray(observation[name], dtype=np.float64).tolist()
        for name in _TRACE_STATE
        if observation.get(name) is not None
    }
    numbers = list(state.values())
    numbers += [[*b["pos"], *b["quat_xyzw"]] for b in (bodies or {}).values()]
    if not all(np.isfinite(np.asarray(value, dtype=np.float64)).all() for value in numbers):
        return None
    return {**state, "bodies": bodies}


def _read_reward_score(manager, *, success: bool) -> float:
    """Read env 0's tiered score with explicit success gating when supported.

    RoboDojo v1.1 ``eval_env.run_eval()`` passes ``reward_lst`` explicitly so
    ``get_score()`` never returns an ungated success-tier score on a failed or
    early-stopped episode. Legacy 0-arg ``get_score()`` doubles keep working.
    """
    get_score = manager.get_score
    try:
        params = inspect.signature(get_score).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_reward_lst = "reward_lst" in params or any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    values = get_score(reward_lst=[1.0 if success else 0.0]) if accepts_reward_lst else get_score()
    return float(values[0])


def _tier_summary(manager):
    """Return ``(tiers, completed_count)`` across RoboDojo v1.1 score/final_score state."""
    meta = manager.score_meta[0]
    use_final_only = meta.get("mode") is None and bool(getattr(manager, "final_score_meta", None))
    if use_final_only:
        final_meta = manager.final_score_meta[0]
        if final_meta.get("mode") is not None:
            meta = final_meta
            achieved = manager.final_score_achieved[0]
            completed_count = manager.final_score_completed_count[0]
        else:
            achieved = getattr(manager, "score_achieved", [[]])[0]
            completed_count = manager.score_completed_count[0]
    else:
        achieved = getattr(manager, "score_achieved", [[]])[0]
        completed_count = manager.score_completed_count[0]
    tiers = [float(tier) for tier in meta["gradient"]]
    if not all(np.isfinite(tier) for tier in tiers):
        raise ValueError("nonfinite score tier")
    if "reported_count" in meta:
        completed = int(meta["reported_count"])
    elif meta["mode"] == "paired":
        completed = len(achieved)
    else:
        completed = int(completed_count)
    return tiers, completed


def _trace_row(row, observation, bodies=None):
    return {**row, "observed_state": _observed_state(observation, bodies)}


class NativeWorker:
    """Preserve one benchmark's layout cursor across independently recorded episodes."""

    def __init__(
        self,
        benchmark,
        panel,
        case_file,
        output,
        resume_layout_cursor=None,
        depth_audit=False,
        monocular=None,
    ):
        self.depth_audit = depth_audit
        # RGB + calibration setting: depth comes from a monocular estimator, not the renderer.
        self.monocular = monocular
        self.benchmark, self.panel = benchmark, panel
        self.resume_layout_cursor = resume_layout_cursor
        self.case = None
        self.finished = False
        self.poisoned = False
        self._applied_horizon = None
        self._prepare(Path(case_file), Path(output))

    def _prepare(self, case_file, output):
        selected = json.loads(case_file.read_text())
        case = selected["case"]
        if case not in self.panel["cases"] or selected["identity"] != case_identity(
            self.panel, case
        ):
            raise ValueError("Worker case is not in the frozen panel")
        previous = self.case
        if previous is not None and (
            case["runtime_task"] != previous["runtime_task"]
            or case["layout_id"] != previous["layout_id"] + 1
        ):
            raise ValueError("Next case must continue the same frozen task stream")
        if previous is None and case["layout_id"] != 0 and self.resume_layout_cursor is None:
            raise ValueError("Native harness task streams must start at layout zero")
        if previous is None and self.resume_layout_cursor is not None:
            candidates = self.panel["layout_candidates"][case["runtime_task"]]
            if not case["layout_id"] <= self.resume_layout_cursor < len(candidates):
                raise ValueError("Resume cursor is outside the remaining native layout reserve")
        extra_steps = selected.get("extra_episode_steps", 0)
        if type(extra_steps) is not int or extra_steps < 0:
            raise ValueError("extra_episode_steps must be a nonnegative integer")
        if extra_steps and self.panel["panel_id"] != PROTOCOL:
            raise ValueError("extra_episode_steps requires the standard RoboDojo panel")
        output.mkdir(parents=True, exist_ok=False)
        self.output, self.case, self.identity = output, case, selected["identity"]
        self.task = {"name": case["runtime_task"], "suite": "robodojo"}
        self.steps = 0
        self.episode_id = None
        self.finished = False
        self.done = False
        self.success = False
        self.score = 0.0
        self.observation = None
        self.depth_frames = {}
        self.kinematics = None
        self.native_horizon = {**TASK_HORIZONS, **MEMORY_HORIZONS, **OFFICIAL_HORIZONS}[
            case["task"]
        ]
        self.horizon = self.native_horizon + extra_steps
        self.metadata = dict(
            simulator="RoboDojo",
            robot_adapter="dual_arx_x5",
            action_dim=14,
            action_horizon=50,
            frame="environment_origin",
            gripper_semantics="continuous_0_closed_1_open",
            gripper_command_protocol="named_gripper_command.v1",
            task=case["runtime_task"],
            max_episode_steps=self.horizon,
            harness_revision=harness.REVISION,
            episode_lifecycle="task",
            capture_lifecycle="soft_reset_reuse_v1",
            resume_layout_cursor=self.resume_layout_cursor,
            policy_stream_restarted=self.resume_layout_cursor is not None,
            rpc_version=protocol.VERSION,
        )
        if extra_steps:
            self.metadata["extra_episode_steps"] = extra_steps
        _write(output / "resolved_config.json", dict(metadata=self.metadata, case=case))

    def _observe(self, raw):
        native = self.benchmark.make_obs(raw, self.task)
        images = native["images"]
        manager = self.benchmark._env.robot_manager
        robots = {r.arm_name.split("_")[0]: r for r in manager.robot_list if r.type == "target"}
        poses = np.asarray([manager.get_real_endpose(robots[arm])[0] for arm in ("left", "right")])
        observation = dict(
            cam_high=images.get("cam_head", images.get("cam_high")),
            cam_left_wrist=images["cam_left_wrist"],
            cam_right_wrist=images["cam_right_wrist"],
            # Keep the native gripper command channels in the canonical policy stream.
            states=native["state"],
            instruction=native["task_description"],
            eef_positions=poses[:, :3],
            eef_quaternions_wxyz=poses[:, 3:],
        )
        # Only this official text field crosses the boundary from extra_info.
        for source in (native, raw):
            extra = source.get("extra_info")
            if isinstance(extra, dict) and "detailed_instruction" in extra:
                observation["detailed_instruction"] = extra["detailed_instruction"]
                break
        if any(observation[name] is None for name in ("cam_high", "states")):
            raise ValueError("Native harness omitted required camera/state")
        capture = getattr(self.benchmark._env, "capture_manager", None)
        if hasattr(capture, "_apollo_projection"):
            from alphaapollo.domains.robotics.runtime.backends.robodojo.depth import depth_frames

            self.depth_frames = depth_frames(self.benchmark._env, raw["vision"])
            observation["camera_calibration"] = {
                name: params for name, (_, params) in self.depth_frames.items()
            }
            observation["metric_depth_cameras"] = [
                name for name, (depth, _) in self.depth_frames.items() if depth is not None
            ]
            if "fixed_camera" in observation["metric_depth_cameras"]:
                # Physical slider positions are an additional diagnostic measurement.
                observation["finger_joint_positions_m"] = np.asarray(
                    [manager.get_end_effector_real_val(robots[arm])[0] for arm in ("left", "right")]
                )
        self.observation = observation

    def _depth_frame(self, camera):
        """(depth, calibration) for a public camera: rendered depth, or estimated from RGB."""
        frame = self.depth_frames.get(camera)
        if frame is None or self.monocular is None:
            return frame
        from alphaapollo.domains.robotics.runtime.backends.robodojo.observation import CAMERAS

        native = {public: name for name, public in CAMERAS.items()}[camera]
        _, calibration = frame
        depth = self.monocular.depth(
            (camera, self.steps),
            self.observation[native],
            calibration,
            self.observation["eef_positions"],
        )
        return depth, calibration

    def _save_depth_audit(self, camera, frame):
        """Development label only: the frame a surface map was measured on, kept on the
        evaluator side for offline checks of RGB-only estimators; never sent to the agent."""
        from alphaapollo.domains.robotics.runtime.backends.robodojo.observation import CAMERAS

        native = {public: name for name, public in CAMERAS.items()}[camera]
        depth, calibration = frame
        folder = self.output / "depth-audit"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(
            folder / f"{self.episode_id}-s{self.steps:04d}-{camera}.npz",
            rgb=np.asarray(self.observation[native]),
            depth=np.asarray(depth, dtype=np.float32),
            intrinsics=np.asarray(calibration["intrinsics"]),
            extrinsics=np.asarray(calibration["extrinsics"]),
            eef_positions=np.asarray(self.observation["eef_positions"]),
            eef_quaternions_wxyz=np.asarray(self.observation["eef_quaternions_wxyz"]),
            states=np.asarray(self.observation["states"]),
        )

    def _reset(self, args):
        if self.episode_id is not None or args["seed"] != self.case["layout_id"]:
            raise ValueError("Reset must match the next declared rollout slot")
        if self.benchmark._env is None and self.resume_layout_cursor is not None:
            self.benchmark._env = self.benchmark._build_env(self.task["name"])
            self.benchmark._current_task_name = self.task["name"]
            self.benchmark._layout_cursor = self.resume_layout_cursor
        start = self.benchmark._layout_cursor
        raw = self.benchmark.reset(self.task)
        actual = self.benchmark._current_layout_id
        candidates = self.panel["layout_candidates"][self.case["runtime_task"]]
        if not start <= actual < len(candidates):
            raise ValueError("Native harness selected a layout outside the frozen reserve")
        if int(self.benchmark._env.step_lim) not in {
            self.native_horizon,
            self._applied_horizon,
        }:
            raise ValueError("Native horizon differs from the prepared catalog")
        # Some native resets retain the previous limit. Admit only the pinned
        # task limit or a value this worker applied; never alter the SDK source.
        self.benchmark._env.step_lim = self.horizon
        self._applied_horizon = self.horizon
        self._observe(raw)
        self.episode_id = uuid.uuid4().hex
        identity = dict(
            self.identity,
            layout_id=actual,
            reset_seed=actual,
            layout_sha256=candidates[actual]["layout"]["sha256"],
            rollout_index=self.case["rollout_index"],
        )
        selection = dict(
            selected_layout_id=actual,
            skipped_layout_ids=list(range(start, actual)),
            rollout_index=self.case["rollout_index"],
            semantics="native_harness",
        )
        _write(self.output / "layout_selection.json", selection)
        result = dict(
            episode_id=self.episode_id,
            step_id=0,
            instruction=self.observation["instruction"],
            metadata=dict(
                eval_seed=self.case["eval_seed"],
                layout_id=actual,
                evaluation_case=identity,
                layout_selection="native_harness",
                rollout_index=self.case["rollout_index"],
            ),
        )
        _write(self.output / "reset.json", result)
        try:
            self._body_paths = _rigid_body_paths()
        except Exception:  # Outside Isaac, or a stage without env_0: record no bodies.
            self._body_paths = None
        _write(
            self.output / "initial_state.json",
            {"observed_state": _observed_state(self.observation, self._bodies())},
        )
        _write(
            self.output / "initial_observation_fingerprint.json",
            {
                name: hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
                for name, value in self.observation.items()
                if isinstance(value, np.ndarray)
            },
        )
        return result

    def _bodies(self):
        """Object poses for the trace; a probe failure records none, never fails a step."""
        if getattr(self, "_body_paths", None) is None:
            return None
        try:
            return _body_poses(self.benchmark._env, self._body_paths)
        except Exception:
            return None

    def _step(self, args):
        if self.done or len(args["actions"]) != 1:
            raise ValueError("Worker requires one acknowledged action in an active episode")
        values = np.asarray(Control._validate_action(args["actions"][0]), dtype=np.float32)
        result = self.benchmark.step({"actions": values})
        self.steps += 1
        self.done, self.success = bool(result.done), bool(result.info["success"])
        self.score = float(result.info["score"])
        if self.done and not self.success:
            env = self.benchmark._env
            manager = getattr(env, "reward_manager", None)
            if hasattr(env, "get_score") and getattr(manager, "get_score", None) is not None:
                try:
                    raw_score = _read_reward_score(manager, success=False)
                except Exception:  # noqa: BLE001 - preserve harness score on minimal doubles
                    raw_score = None
                if raw_score is not None:
                    if not np.isfinite(raw_score):
                        raise ValueError("Native reward manager returned a nonfinite score")
                    if 0 <= raw_score <= 100:
                        self.score = raw_score / 100.0
        if not np.isfinite(self.score):
            raise ValueError("Native harness returned a nonfinite score")
        self._observe(result.obs)
        truncated = self.done and not self.success and self.steps >= self.horizon
        row = dict(
            step_id=self.steps,
            valid=True,
            executed_action=values.tolist(),
            terminated=self.done and not truncated,
            truncated=truncated,
            success=self.success,
            score=self.score,
        )
        with (self.output / "actions.jsonl").open("a") as stream:
            stream.write(
                json.dumps(_trace_row(row, self.observation, self._bodies()), allow_nan=False)
                + "\n"
            )
        return dict(episode_id=self.episode_id, step_id=self.steps, steps=[row])

    def _graded_score(self):
        """Official tiered score, read once after the episode's last action.

        Evaluation side only: this goes to ``evaluation_outcome.json`` and never
        into a step reply. The pinned harness reads the score only on the step
        that ends the episode natively, so stops before that read it here.
        """
        fields = dict(
            native_score=None,
            native_score_raw=None,
            score_tiers_completed=None,
            score_tiers=None,
            native_score_error=None,
        )
        if self.poisoned:
            return {**fields, "native_score_error": "worker_state_uncertain"}
        if self.success:
            fields["native_score"] = 1.0
        try:
            env = self.benchmark._env
            if not hasattr(env, "get_score"):
                return {**fields, "native_score": float(self.success)}
            manager = env.reward_manager
            if (
                not self.done
                and not self.success
                and getattr(manager, "final_score_list", None)
                and manager.final_score_list[0]
                and callable(getattr(manager, "get_reward", None))
            ):
                manager.get_reward(final_check=True, env_idx_list=[0])
            raw = _read_reward_score(manager, success=self.success)
            if not 0 <= raw <= 100:
                raise ValueError("native score outside [0, 100]")
            fields["native_score_raw"] = raw
            if not self.success:
                fields["native_score"] = raw / 100.0
            tiers, completed = _tier_summary(manager)
            fields["score_tiers_completed"] = completed
            fields["score_tiers"] = tiers
        except Exception as error:  # noqa: BLE001 - scoring must never fail the episode
            fields["native_score_error"] = f"{type(error).__name__}: {error}"
        return fields

    def _finish(self, reason):
        self.finished = True
        # The native official evaluator excludes support-arm instability from
        # the score denominator. Other runtime errors remain errors, not exclusions.
        unstable = (
            self.done
            and not self.poisoned
            and self.panel["panel_id"] in OFFICIAL_EXCLUSION_PANELS
            and 0 in getattr(self.benchmark._env, "unstable_envs", set())
        )
        # A clean stop before native termination keeps the native success and
        # score read at that step; Apollo decides whether that stop is a
        # protocol stop (scored) or a censored budget (excluded).
        outcome = dict(
            status="native_unstable_excluded"
            if unstable
            else "native_completed"
            if self.done
            else "native_stopped"
            if not self.poisoned
            else "incomplete",
            complete=self.done,
            valid_for_success_rate=self.done and not self.poisoned and not unstable,
            native_control_steps=self.steps,
            native_step_limit=self.horizon,
            native_success=self.success,
            score=self.score,
            layout_id=self.benchmark._current_layout_id,
            reason=reason,
            metric_authority="vla-evaluation-harness",
            harness_revision=harness.REVISION,
            **self._graded_score(),
        )
        if self.panel["panel_id"] in OFFICIAL_EXCLUSION_PANELS:
            outcome["native_unstable"] = unstable
        _write(self.output / "evaluation_outcome.json", outcome)
        return outcome

    def dispatch(self, op, args):
        if self.poisoned:
            raise RuntimeError("Worker state is uncertain; motion cannot be replayed")
        if op == "metadata":
            return self.metadata
        if op == "next_episode":
            if not self.finished:
                raise RuntimeError("Previous episode must finish before advancing")
            case_file, output = Path(args["case_file"]).resolve(), Path(args["output"]).resolve()
            if (
                case_file.name != "case.json"
                or output != case_file.parent / "worker"
                or case_file.parent.parent != self.output.resolve().parent.parent
                or output.exists()
            ):
                raise ValueError("Next episode requires a fresh sibling output directory")
            self._prepare(case_file, output)
            return dict(ready=True, case_id=self.case["case_id"])
        try:
            if op == "reset":
                return self._reset(args)
            if (
                self.episode_id is None
                or args.get("episode_id") != self.episode_id
                or args.get("step_id") != self.steps
                or self.finished
            ):
                raise ValueError("Worker episode/step identity mismatch")
            if op == "teacher_observation":
                return self.observation
            if op == "depth_sample":
                frame = self._depth_frame(args["camera"])
                if frame is None or frame[0] is None:
                    return {"error": "calibrated depth unavailable in this view"}
                depth, calibration = frame
                x, y = args["pixel_x"], args["pixel_y"]
                if not (
                    type(x) is int
                    and type(y) is int
                    and 0 <= x < depth.shape[1]
                    and 0 <= y < depth.shape[0]
                ):
                    return {"error": "pixel outside the current RGB image"}
                z = float(depth[y, x])
                if not np.isfinite(z) or z <= 0:
                    return {"error": "no finite foreground depth at this pixel"}
                return {"step_id": self.steps, "depth_m": z, **calibration}
            if op == "surface_objects":
                from alphaapollo.domains.robotics.runtime.backends.robodojo.depth import (
                    tabletop_objects,
                )

                frame = self._depth_frame(args["camera"])
                if frame is None or frame[0] is None:
                    return {"error": "calibrated depth unavailable in this view"}
                if self.depth_audit:
                    self._save_depth_audit(args["camera"], frame)
                return {"step_id": self.steps, **tabletop_objects(*frame)}
            if op == "chunk_step":
                return self._step(args)
            if op in {"eef_joint_target", "eef_joint_target_numeric"}:
                from alphaapollo.domains.robotics.runtime.backends.robodojo.kinematics import (
                    DualKinematics,
                )

                if self.kinematics is None:
                    self.kinematics = DualKinematics(self.benchmark._env)
                target = (
                    self.kinematics.target_numeric
                    if op == "eef_joint_target_numeric"
                    else self.kinematics.target
                )
                return target(args["targets"])
            if op == "ik_plan":
                from alphaapollo.domains.robotics.runtime.backends.robodojo.kinematics import (
                    DualKinematics,
                )

                # Advisory and read-only: a failure is reported, never allowed to
                # poison the worker the way a failed motion must.
                try:
                    if self.kinematics is None:
                        self.kinematics = DualKinematics(self.benchmark._env)
                    planned = self.kinematics.plan(args["arm"], args["waypoints"])
                except Exception as error:  # noqa: BLE001
                    return {
                        "step_id": self.steps,
                        "error": f"reach check failed: {type(error).__name__}",
                    }
                return {"step_id": self.steps, **planned}
            if op == "finish_pilot":
                return self._finish(args["reason"])
            raise ValueError(f"Unknown worker operation: {op}")
        except BaseException:
            self.poisoned = True
            raise


# --kit-args: host-only Kit arguments appended to the benchmark's own (for example
# "--/app/extensions/fsWatcherEnabled=0", which stops Kit from watching its extension
# folders: each simulator otherwise holds about 2000 inotify watches, and a user's
# limit of 8192 caps a host at four). Not part of the method: the model sees nothing of it,
# and host configurations must not pass settings that alter rendering, cameras or physics.
_KIT_ARG = re.compile(r"--(?:enable [A-Za-z0-9_.]+|/[A-Za-z0-9_/]+=[A-Za-z0-9_.-]+)")


def _kit_arguments(text):
    """The validated Kit arguments in ``text``: only ``--/setting=value`` and ``--enable <ext>``."""

    if isinstance(text, (list, tuple)):
        text = " ".join(text)
    text = " ".join(text.split())
    if not text:
        return ""
    parts = re.findall(r"--enable [^ ]+|[^ ]+", text)
    for part in parts:
        if not _KIT_ARG.fullmatch(part):
            raise ValueError(f"--kit-args: unsupported Kit argument {part!r}")
    return " ".join(parts)


def _native_zero_delay_kit_args() -> str:
    """Return RoboDojo v1.1+ zero-delay render Kit flags when shipped by the SDK.

    The pinned ``vla-evaluation-harness`` does not pass these settings; adding
    them here matches RoboDojo's ``src/eval_client/main.py`` so camera capture
    does not lag physics or double-render.
    """
    try:
        from env.camera_manager.capture.render_sync import zero_delay_kit_args
    except ImportError:
        return ""
    return _kit_arguments(zero_delay_kit_args())


def _merge_kit_args(*groups) -> str:
    """Combine validated Kit argument groups while avoiding duplicate setting keys."""
    tokens = []
    for group in groups:
        cleaned = _kit_arguments(group)
        if cleaned:
            tokens.extend(re.findall(r"--enable [^ ]+|[^ ]+", cleaned))
    merged = []
    setting_index = {}
    for token in tokens:
        if token.startswith("--/"):
            key = token.split("=", 1)[0]
            if key in setting_index:
                merged[setting_index[key]] = token
            else:
                setting_index[key] = len(merged)
                merged.append(token)
        elif token not in merged:
            merged.append(token)
    return " ".join(merged)


def _extend_kit_args(text):
    """Append host Kit arguments to the ``kit_args`` the benchmark passes to AppLauncher."""

    extra = _kit_arguments(text)
    if not extra:
        from isaaclab.app import AppLauncher

        original = getattr(AppLauncher.__init__, "_apollo_original_init", None)
        if original is not None:
            AppLauncher.__init__ = original
        return
    from isaaclab.app import AppLauncher

    if getattr(AppLauncher.__init__, "_apollo_kit_args", None) == extra:
        return
    original = getattr(AppLauncher.__init__, "_apollo_original_init", AppLauncher.__init__)

    def init(self, *args, **kwargs):
        kwargs["kit_args"] = " ".join(filter(None, [kwargs.get("kit_args", ""), extra]))
        return original(self, *args, **kwargs)

    init._apollo_kit_args = extra
    init._apollo_original_init = original
    AppLauncher.__init__ = init


def _prepare_native_imports(native_checkout):
    """Bind the checked SDK helpers before Kit changes the process import paths."""
    root = Path(native_checkout).resolve()
    roots = [str(root), str(root / "XPolicyLab")]
    sys.path[:] = roots + [path for path in sys.path if path not in roots]
    expected = root / "utils" / "load_file.py"
    try:
        parent = importlib.util.find_spec("utils")
        locations = list(parent.submodule_search_locations or ()) if parent else []
        if not locations or Path(locations[0]).resolve() != expected.parent:
            raise RuntimeError("RoboDojo utils namespace resolved outside its checked SDK")
        spec = importlib.util.find_spec("utils.load_file")
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != expected:
            raise RuntimeError("RoboDojo utils.load_file resolved outside its checked SDK")
    except (ImportError, ValueError) as exc:
        raise RuntimeError("Cannot resolve the checked RoboDojo utils namespace") from exc
    # The SDK uses a namespace package. Loading it only after Kit starts lets a
    # later regular `utils` package replace its resolution, despite root order.
    importlib.import_module("utils.load_file")


def serve_connection(connection, worker):
    """Negotiate transport over metadata; never replay a simulator operation."""
    allow_msgpack = False
    while True:
        try:
            request, codec = protocol.receive_frame(connection, allow_msgpack=allow_msgpack)
        except EOFError:
            return
        reply = dict(version=protocol.VERSION, id=request.get("id"))
        try:
            if request.get("version") != protocol.VERSION:
                raise ValueError("Worker RPC version mismatch")
            result = worker.dispatch(request["op"], request["args"])
            if request["op"] == "metadata":
                result = {**result, "rpc_codecs": protocol.available_codecs()}
                allow_msgpack = protocol.MSGPACK in result["rpc_codecs"]
            reply.update(ok=True, result=result)
        except Exception as error:
            reply.update(ok=False, error=f"{type(error).__name__}: {error}")
            protocol.send(connection, reply, codec=codec)
            raise
        protocol.send(connection, reply, codec=codec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task", "output", "eval-manifest", "case-file", "native-checkout"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--eval-seed", required=True, type=int)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--resume-layout-cursor", type=int)
    parser.add_argument("--enable-depth", action="store_true")
    parser.add_argument("--enable-calibration", action="store_true")
    parser.add_argument("--depth-audit", action="store_true")
    parser.add_argument(
        "--kit-args",
        action="append",
        default=[],
        help="host-only Kit runtime arguments appended to the benchmark's own (must not alter "
        "rendering, cameras or physics); pass them as --kit-args=--/setting=value (the value "
        "starts with '-', so the '=' form is needed; repeatable)",
    )
    parser.add_argument("--monocular-depth-code")
    parser.add_argument("--monocular-depth-weights")
    parser.add_argument("--monocular-depth-encoder", default="vits")
    args = parser.parse_args()
    monocular = None
    if args.monocular_depth_weights:
        if args.enable_depth or not args.enable_calibration or not args.monocular_depth_code:
            raise ValueError(
                "monocular depth needs calibration, its code path and no rendered depth"
            )
        from alphaapollo.domains.robotics.runtime.backends.robodojo.monocular import (
            MonocularDepth,
        )

        monocular = MonocularDepth(
            code=args.monocular_depth_code,
            weights=args.monocular_depth_weights,
            encoder=args.monocular_depth_encoder,
        )
    panel = native_panel(
        native_checkout=args.native_checkout,
        eval_seed=args.eval_seed,
        panel=json.loads(Path(args.eval_manifest).read_text()),
    )
    _prepare_native_imports(args.native_checkout)
    benchmark_type = harness.resolve("vla_eval.benchmarks.robodojo.benchmark", "RoboDojoBenchmark")
    benchmark = benchmark_type(root=args.native_checkout, tasks=[args.task], seed=args.eval_seed)
    try:
        worker = NativeWorker(
            benchmark,
            panel,
            args.case_file,
            args.output,
            args.resume_layout_cursor,
            depth_audit=args.depth_audit,
            monocular=monocular,
        )
        if worker.case["runtime_task"] != args.task:
            raise ValueError("Worker task differs from frozen case")
        _extend_kit_args(_merge_kit_args(_native_zero_delay_kit_args(), args.kit_args))
        benchmark._launch_app()
        from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager

        from alphaapollo.domains.robotics.runtime.backends.robodojo.capture import (
            install_capture_reset,
        )

        install_capture_reset(
            TiledCaptureManager,
            enable_depth=args.enable_depth,
            enable_calibration=args.enable_calibration,
        )
        # Conveyor scenes need this extension before environment construction.
        if args.task in {"match_and_pick_from_conveyor", "pick_from_conveyor_by_image"}:
            benchmark._launch_app()
            from isaacsim.core.utils.extensions import enable_extension

            if not enable_extension("isaacsim.asset.gen.conveyor"):
                raise RuntimeError("Cannot enable RoboDojo conveyor extension")
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", args.port))
            listener.listen(1)
            connection, _ = listener.accept()
            with connection:
                serve_connection(connection, worker)
    finally:
        benchmark.cleanup()


if __name__ == "__main__":
    main()
