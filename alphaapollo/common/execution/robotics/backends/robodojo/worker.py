"""Launch the pinned native worker with Apollo's frozen-panel harness adapter.

Run in the existing Isaac environment with GPT-as-Policy and RoboDojo on its
import path. Native app/config construction and evidence recording remain in the
audited upstream launcher; all RPC motion crosses the benchmark adapter.
"""

from __future__ import annotations

import inspect
import shutil
from pathlib import Path

from alphaapollo.common.execution.robotics.backends import harness
from alphaapollo.common.execution.robotics.sources import git_output

from .contracts import GPT_AS_POLICY_REVISION


def _enable_task_extensions(task):
    # Minimal Isaac Lab experiences omit the node that moves conveyor assets.
    # Enable it before the first reset instead of silently evaluating a static belt.
    if task not in {"match_and_pick_from_conveyor", "pick_from_conveyor_by_image"}:
        return
    from isaacsim.core.utils.extensions import enable_extension, get_extension_id

    name = "isaacsim.asset.gen.conveyor"
    if not get_extension_id(name):
        if not enable_extension(name) or not get_extension_id(name):
            raise RuntimeError(f"RoboDojo task {task} requires Isaac extension {name}")


def _reuse_capture_on_soft_reset(env):
    # The pinned reset appends new render products but reads only the original
    # views. Keep those views across the task's soft resets instead of leaking
    # three unused GPU render products per episode.
    capture = env.capture_manager

    def reset():
        if not capture.tiled_cameras:
            return capture.init_cameras()
        from isaacsim.core.utils.prims import is_prim_path_valid

        paths = [[camera.prim_path for camera in row] for row in capture.camera_manager.cameras]
        if (
            paths != capture.camera_prim_paths
            or not all(is_prim_path_valid(path) for row in paths for path in row)
            or len(capture.tiled_cameras) != capture.num_cams
            or len(capture.tiled_render_products) != capture.num_cams
        ):
            raise RuntimeError("RoboDojo soft reset changed the task's camera render resources")

    capture.reset = reset


def main():
    import json
    import sys

    from hybrid_rollout.robodojo.robodojo_server import server, session

    memory_panel = None
    if "--eval-manifest" in sys.argv:
        manifest = Path(sys.argv[sys.argv.index("--eval-manifest") + 1])
        if json.loads(manifest.read_text()).get("panel_id") == "robodojo_harness_memory60_v1":
            from hybrid_rollout.robodojo import evaluation

            from .memory_panel import case_specs, verify_candidates

            evaluation.case_specs = case_specs
            memory_panel = evaluation.read_panel(manifest)
            from env.global_configs import ROOT_DIR

            verify_candidates(evaluation, ROOT_DIR, memory_panel)

    root = Path(inspect.getfile(server)).resolve().parents[3]
    if git_output(root, "rev-parse", "HEAD") != GPT_AS_POLICY_REVISION or git_output(
        root, "status", "--porcelain", "--", "hybrid_rollout/robodojo"
    ):
        raise ValueError("RoboDojo worker requires the clean pinned GPT-as-Policy source")
    from .protocol import Benchmark, NativeEnvironment

    native_session = session.RoboDojoSession

    class HarnessSession(native_session):
        def __init__(self, env, output, task, evaluation_identity=None):
            if evaluation_identity is None:
                raise ValueError("Apollo RoboDojo worker requires a frozen evaluation case")
            _enable_task_extensions(task)
            _reuse_capture_on_soft_reset(env)
            benchmark = Benchmark(env=env, task=task, seed=evaluation_identity["eval_seed"])
            super().__init__(
                NativeEnvironment(benchmark), output, task, evaluation_identity=evaluation_identity
            )
            self.metadata["harness_revision"] = harness.REVISION
            self.metadata["episode_lifecycle"] = "task"
            self.metadata["capture_lifecycle"] = "task"
            self._native_env = env
            self._native_task = task
            self._requested_identity = dict(evaluation_identity)
            self._layout_cursor = 0

        def reset(self, seed, source, policy_version):
            if memory_panel is None:
                return super().reset(seed, source, policy_version)
            from env.global_configs import ROOT_DIR
            from hybrid_rollout.robodojo import evaluation
            from hybrid_rollout.robodojo.io import write_json

            if seed != self._requested_identity["layout_id"] or self.episode_id is not None:
                raise ValueError("Memory reset must match the next declared rollout slot")
            attempts = []
            candidates = memory_panel["layout_candidates"][self._native_task]
            while self._layout_cursor < len(candidates):
                candidate = candidates[self._layout_cursor]
                layout = candidate["layout_id"]
                self._layout_cursor += 1
                # The full reserve was hashed before startup. Verify the selected
                # layout and support data again before consuming it.
                case = dict(
                    candidate,
                    runtime_task=self._native_task,
                    eval_seed=self._requested_identity["eval_seed"],
                    case_id=self._requested_identity["case_id"],
                )
                evaluation.verify_assets(memory_panel, ROOT_DIR, [case])
                self.evaluation_identity = dict(
                    self._requested_identity,
                    layout_id=layout,
                    reset_seed=layout,
                    layout_sha256=candidate["layout"]["sha256"],
                    rollout_index=seed,
                )
                self.env = NativeEnvironment(
                    Benchmark(
                        env=self._native_env,
                        task=self._native_task,
                        seed=self.evaluation_identity["eval_seed"],
                    )
                )
                shutil.copyfile(
                    Path(ROOT_DIR) / candidate["layout"]["path"], self.output / "scene_layout.json"
                )
                try:
                    result = super().reset(layout, source, policy_version)
                except Exception as error:
                    if type(error).__name__ != "UnStableError" or self.episode_id is not None:
                        raise
                    attempts.append(
                        dict(
                            layout_id=layout,
                            status="invalid_native_layout",
                            error_type=type(error).__name__,
                            error=str(error),
                            layout_sha256=candidate["layout"]["sha256"],
                        )
                    )
                    write_json(
                        self.output / "layout_selection.json",
                        dict(rollout_index=seed, skipped=attempts, selected_layout_id=None),
                    )
                    continue
                result["metadata"].update(
                    layout_selection="ordered_native_layouts_skip_unstable",
                    rollout_index=seed,
                    skipped_layouts=attempts,
                )
                write_json(
                    self.output / "layout_selection.json",
                    dict(rollout_index=seed, skipped=attempts, selected_layout_id=layout),
                )
                write_json(self.output / "reset.json", result)
                return result
            raise RuntimeError(
                f"RoboDojo exhausted all {len(candidates)} layouts for {self._native_task}"
            )

        def dispatch(self, op, args):
            if op != "next_episode":
                return super().dispatch(op, args)
            if not self.finished or self.poisoned:
                raise RuntimeError("Previous RoboDojo episode must finish before advancing")
            from env.global_configs import ROOT_DIR
            from hybrid_rollout.robodojo.evaluation import (
                case_identity,
                read_panel,
                verify_assets,
            )

            case_file = Path(args["case_file"]).resolve()
            output = Path(args["output"]).resolve()
            run_root = self.output.resolve().parent.parent
            if (
                case_file.name != "case.json"
                or case_file.parent.parent != run_root
                or output != case_file.parent / "worker"
                or output.exists()
            ):
                raise ValueError("Next RoboDojo episode must use a fresh sibling output directory")
            panel_path = Path(sys.argv[sys.argv.index("--eval-manifest") + 1])
            panel = read_panel(panel_path)
            selected = json.loads(case_file.read_text())
            case = selected["case"]
            identity = case_identity(panel, case)
            if (
                case not in panel["cases"]
                or selected["identity"] != identity
                or case["runtime_task"] != self._native_task
                or case["eval_seed"] != self.evaluation_identity["eval_seed"]
                or case["layout_id"] != self._requested_identity["layout_id"] + 1
            ):
                raise ValueError("Next RoboDojo case must continue the same frozen task stream")
            verify_assets(panel, ROOT_DIR, [case])
            output.mkdir()
            shutil.copyfile(Path(ROOT_DIR) / case["layout"]["path"], output / "scene_layout.json")
            shutil.copyfile(self.output / "resolved_config.json", output / "resolved_config.json")
            # Recreate episode bookkeeping, retaining the task's native simulator.
            cursor = self._layout_cursor
            self.__init__(self._native_env, output, self._native_task, identity)
            self._layout_cursor = cursor
            return {"ready": True, "case_id": identity["case_id"]}

    # The pinned launcher has no session factory argument. Keep this sole
    # dependency-injection seam scoped to its dedicated single-threaded worker.
    session.RoboDojoSession = HarnessSession
    try:
        server.main()
    finally:
        session.RoboDojoSession = native_session


if __name__ == "__main__":
    main()
