"""Dual-arm action validation and acknowledged native control."""

from collections.abc import Callable, Mapping

import numpy as np
from alphacore.environments.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION
from alphacore.environments.robotics.schemas import (
    RobotAction,
    RobotActionCapabilities,
    RobotEpisodeStatus,
    RobotTransition,
)
from alphadiana.data_preprocess.robotics.protocols.robodojo_contracts import ACTION_LAYOUT

from alphaapollo.domains.robotics.runtime.episode import ActionDispatchExpired
from alphaapollo.domains.robotics.runtime.gripper_commands import (
    NUMERIC_GRIPPER_COMMAND_ACTION,
    NUMERIC_GRIPPER_EEF_ACTION,
    NUMERIC_GRIPPER_EEF_KIND,
    NUMERIC_GRIPPER_PROTOCOL,
    GripperCommandSpec,
)
from alphaapollo.domains.robotics.runtime.pose import quaternion


def _array(value, shape, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"RoboDojo {name} must be finite with shape {shape}")
    return array.astype(float)


class Control:
    def action_capabilities(self):
        from alphaapollo.domains.robotics.runtime.grasp_geometry import PARALLEL_JAW_GRASP

        semantics = {EEF_POSE_NAMED_ARMS_ACTION}
        if self.grasp_geometry() is not None:
            semantics.add(PARALLEL_JAW_GRASP)
        if self.gripper_command_specs():
            semantics.update({NUMERIC_GRIPPER_COMMAND_ACTION, NUMERIC_GRIPPER_EEF_ACTION})
        return RobotActionCapabilities(ACTION_LAYOUT, frozenset(semantics))

    def motion_declaration(self):
        """Candidate target-step profiles and explicitly reset-scoped return routes."""
        from alphaapollo.domains.robotics.runtime.backends.robodojo.motion_policy import (
            reset_return_checks,
            reset_return_routes,
            target_step_profiles,
        )
        from alphaapollo.domains.robotics.runtime.motion_declaration import MotionDeclaration
        from alphaapollo.domains.robotics.runtime.motion_intent import (
            ControlPointContract,
            MotionContract,
            SemanticAxes,
        )

        geometry = self.grasp_geometry()
        if geometry is None:
            return None
        axes = SemanticAxes(
            geometry.approach_axis_local,
            geometry.jaw_axis_local,
            geometry.up_world,
            geometry.preferred_forward_world,
        )
        return MotionDeclaration(
            MotionContract(
                geometry.profile_id + ".target_step_policy.candidate.v1",
                geometry.arm_names,
                profiles=target_step_profiles(),
                until_kinds=frozenset({"reached", "max_steps"}),
            ),
            {
                name: ControlPointContract("environment_origin", name, point, axes)
                for name, point in (
                    ("eef_link", (0, 0, 0)),
                    ("grasp_control_point", geometry.tool_point_local_m),
                )
            },
            episode_generation=self._episode_id,
            robot_identity=geometry.profile_id,
            geometry_identity=geometry.profile_id,
            orientation_converter=geometry.orientation,
            scoped_home_routes=reset_return_routes(getattr(self, "_motion_reset_reference", None)),
            recovery_check_reader=lambda route, observation: reset_return_checks(
                getattr(self, "_motion_reset_reference", None),
                generation=self._episode_id,
                route=route,
                observation=observation,
                native_step=self.steps_used,
            ),
        )

    def gripper_command_specs(self):
        """ARX-X5 adapter declaration; no meter calibration is inferred from geometry."""
        self.observe()
        if getattr(self, "_gripper_command_protocol", None) != NUMERIC_GRIPPER_PROTOCOL:
            return ()
        return tuple(
            GripperCommandSpec(name, f"{name}_gripper", 0.0, 1.0, True)
            for name in ACTION_LAYOUT.end_effector_ids
        )

    def grasp_geometry(self):
        from alphaapollo.domains.robotics.runtime.backends.robodojo.grasp_geometry import (
            X5_GRASP_GEOMETRY,
        )

        metadata = self.observe().backend_metadata
        cameras = metadata.get("environment", {}).get("cameras", {})
        if "fixed_camera" in cameras and "fixed_camera" in metadata.get("metric_depth_cameras", ()):
            return X5_GRASP_GEOMETRY
        return None

    def reach_check(self, *, arm, waypoints):
        """Predict, without moving, whether bounded servo steps reach each link-tip pose."""

        converted = []
        for waypoint in waypoints:
            q = quaternion(waypoint["quaternion_xyzw"])
            p = _array(waypoint["position"], (3,), "reach waypoint")
            converted.append(dict(position=p.tolist(), quaternion_wxyz=q[[3, 0, 1, 2]].tolist()))
        reply = self._active_request("ik_plan", arm=arm, waypoints=converted)
        if "error" in reply:
            raise ValueError(reply["error"])
        if reply.get("physical_steps") != 0 or reply.get("step_id") != self.steps_used:
            raise ValueError("reach check must not advance the simulator")
        return reply["waypoints"]

    def execute(self, action: RobotAction) -> RobotTransition:
        return self.execute_guarded(action, before_dispatch=None)

    def execute_guarded(
        self, action: RobotAction, *, before_dispatch: Callable[[], None] | None
    ) -> RobotTransition:
        self.observe()
        if self._status.done:
            raise RuntimeError("RoboDojo episode is terminal")
        if action.kind in {"eef_pose", NUMERIC_GRIPPER_EEF_KIND}:
            targets = action.arguments.get("targets")
            if not isinstance(targets, Mapping) or set(targets) != {"left", "right"}:
                raise ValueError("RoboDojo eef_pose requires explicit left/right targets")
            converted = {}
            for name, target in targets.items():
                field = (
                    "gripper_command"
                    if action.kind == NUMERIC_GRIPPER_EEF_KIND
                    else "gripper_closed"
                )
                if set(target) != {"position", "quaternion_xyzw", field}:
                    raise ValueError("Invalid RoboDojo EEF target fields")
                q = quaternion(target["quaternion_xyzw"])
                p = _array(target["position"], (3,), "EEF position")
                if action.kind == NUMERIC_GRIPPER_EEF_KIND:
                    if not self.gripper_command_specs():
                        raise ValueError(
                            "RoboDojo numeric gripper command capability is unavailable"
                        )
                    raw = target["gripper_command"]
                    if type(raw) not in (int, float) or not np.isfinite(raw) or not 0 <= raw <= 1:
                        raise ValueError("RoboDojo declared gripper command must be in [0,1]")
                elif type(target["gripper_closed"]) is not bool:
                    raise ValueError("RoboDojo requires unit quaternion and boolean gripper")
                converted[name] = dict(
                    position=p.tolist(), quaternion_wxyz=q[[3, 0, 1, 2]].tolist()
                )
                converted[name][field] = target[field]
        elif action.kind == "joint_position":
            if set(action.arguments) != {"values"}:
                raise ValueError("RoboDojo joint_position expects values only")
            values = self._validate_action(action.arguments["values"])
        else:
            raise ValueError(f"Unsupported RoboDojo action: {action.kind}")
        try:
            if action.kind in {"eef_pose", NUMERIC_GRIPPER_EEF_KIND}:
                op = (
                    "eef_joint_target_numeric"
                    if action.kind == NUMERIC_GRIPPER_EEF_KIND
                    else "eef_joint_target"
                )
                ik = self._active_request(op, targets=converted)
                if ik.get("physical_steps") != 0:
                    raise ValueError("RoboDojo IK unexpectedly advanced the simulator")
                values = self._validate_action(ik["action"])
            reply = self._active_request(
                "chunk_step", actions=[values], before_dispatch=before_dispatch
            )
            next_step = self.steps_used + 1
            rows = reply["steps"]
            if (
                reply["episode_id"] != self._episode_id
                or reply["step_id"] != next_step
                or len(rows) != 1
                or rows[0]["step_id"] != next_step
                or rows[0].get("valid") is not True
            ):
                raise ValueError("RoboDojo motion ACK mismatch; never retry")
            row = rows[0]
            if not np.array_equal(
                _array(row["executed_action"], (14,), "executed action"),
                np.asarray(values, dtype=np.float32).astype(float),
            ):
                raise ValueError("RoboDojo ACK reports a different action; never retry")
            terminated, truncated = row["terminated"], row["truncated"]
            if type(row["success"]) is not bool:
                raise ValueError("Invalid RoboDojo success flag")
            done = terminated or truncated
            if row["success"] and not done:
                raise ValueError("RoboDojo success without terminal ACK")
            reason = (
                (
                    "task_success"
                    if row["success"]
                    else "native_step_limit"
                    if truncated
                    else "native_terminal"
                )
                if done
                else None
            )
            self._status = RobotEpisodeStatus(
                terminated, truncated, row["success"] if done else None, reason, next_step
            )
            self._observation = self._convert_observation(
                self._active_request("teacher_observation")
            )
            return RobotTransition(
                self._observation,
                next_step,
                terminated,
                truncated,
                self.success,
                reason,
                info={"control_source": action.kind, "native_score": row.get("score")},
            )
        except ActionDispatchExpired:
            # The guard declined the native send; the episode remains usable.
            raise
        except BaseException:
            self._poisoned = True
            self._client.close()
            raise

    @staticmethod
    def _validate_action(value):
        values = _array(value, (14,), "action")
        if np.any(values[[6, 13]] < 0) or np.any(values[[6, 13]] > 1):
            raise ValueError("RoboDojo gripper openings must be in [0,1]")
        return values.tolist()
