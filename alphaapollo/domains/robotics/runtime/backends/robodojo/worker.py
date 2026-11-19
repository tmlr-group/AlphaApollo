"""One isolated native harness benchmark per task, with serial Apollo RPC.

RoboDojoBenchmark owns construction, reset, observation conversion, termination
and scoring. This process owns transport, evidence and explicit diagnostic
step-limit extensions; the native success oracle remains authoritative.
"""

import argparse
import hashlib
import importlib
import importlib.util
import json
import socket
import sys
import uuid
from pathlib import Path

import numpy as np
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import PROTOCOL, TASK_HORIZONS
from alphadiana.data_preprocess.robotics.protocols.robodojo_memory import (
    TASK_HORIZONS as MEMORY_HORIZONS,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_panel import case_identity, native_panel

from alphaapollo.domains.robotics.runtime.backends import harness
from alphaapollo.domains.robotics.runtime.backends.robodojo import protocol
from alphaapollo.domains.robotics.runtime.backends.robodojo.control import Control


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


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
        self.native_horizon = {**TASK_HORIZONS, **MEMORY_HORIZONS}[case["task"]]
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
            from alphaapollo.domains.robotics.runtime.backends.robodojo.geometry import depth_frames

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
        _write(
            self.output / "initial_observation_fingerprint.json",
            {
                name: hashlib.sha256(np.asarray(value).tobytes()).hexdigest()
                for name, value in self.observation.items()
                if isinstance(value, np.ndarray)
            },
        )
        return result

    def _step(self, args):
        if self.done or len(args["actions"]) != 1:
            raise ValueError("Worker requires one acknowledged action in an active episode")
        values = np.asarray(Control._validate_action(args["actions"][0]), dtype=np.float32)
        result = self.benchmark.step({"actions": values})
        self.steps += 1
        self.done, self.success = bool(result.done), bool(result.info["success"])
        self.score = float(result.info["score"])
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
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        return dict(episode_id=self.episode_id, step_id=self.steps, steps=[row])

    def _finish(self, reason):
        self.finished = True
        outcome = dict(
            status="native_completed" if self.done else "incomplete",
            complete=self.done,
            valid_for_success_rate=self.done and not self.poisoned,
            # False only when every executed step is confirmed, so a stop before
            # native termination can be scored as an ordinary failure.
            state_uncertain=self.poisoned,
            native_control_steps=self.steps,
            native_step_limit=self.horizon,
            native_success=self.success,
            score=self.score,
            layout_id=self.benchmark._current_layout_id,
            reason=reason,
            metric_authority="vla-evaluation-harness",
            harness_revision=harness.REVISION,
        )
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
                from alphaapollo.domains.robotics.runtime.backends.robodojo.geometry import (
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
                    return {"step_id": self.steps, "error": f"reach check failed: {type(error).__name__}"}
                return {"step_id": self.steps, **planned}
            if op == "finish_pilot":
                return self._finish(args["reason"])
            raise ValueError(f"Unknown worker operation: {op}")
        except BaseException:
            self.poisoned = True
            raise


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
                while True:
                    try:
                        request = protocol.receive(connection)
                    except EOFError:
                        break
                    reply = dict(version=protocol.VERSION, id=request.get("id"))
                    try:
                        if request.get("version") != protocol.VERSION:
                            raise ValueError("Worker RPC version mismatch")
                        reply.update(
                            ok=True, result=worker.dispatch(request["op"], request["args"])
                        )
                    except Exception as error:
                        reply.update(ok=False, error=f"{type(error).__name__}: {error}")
                        protocol.send(connection, reply)
                        raise
                    protocol.send(connection, reply)
    finally:
        benchmark.cleanup()


if __name__ == "__main__":
    main()
