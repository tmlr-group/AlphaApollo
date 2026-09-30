"""Arm/body control and read-only previews through the official Gym action layout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

from alphaapollo.common.execution.robotics.body import BODY_COMMAND_ACTION, body_command
from alphaapollo.common.execution.robotics.protocol import RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import RobotAction


class Control:
    def _body_proprioception(self) -> dict[str, list[float]]:
        """Read only the torso's own slide-joint sensors on the simulator thread."""
        import numpy as np

        robots = getattr(self._native, "robots", ())
        if len(robots) != 1:
            return {}
        composite = getattr(robots[0], "composite_controller", None)
        torso = getattr(composite, "part_controllers", {}).get("torso")
        sim = getattr(torso, "sim", None)
        if sim is None:
            return {}
        indices = np.asarray(torso.joint_index)
        if indices.shape != (1,) or np.any(sim.model.jnt_type[indices] != 2):
            raise ValueError("body control requires one measured torso slide joint")
        if not np.all(sim.model.jnt_limited[indices]):
            raise ValueError("body control requires a bounded torso joint")
        position = np.asarray(sim.data.qpos[torso.qpos_index], dtype=float)
        limits = np.asarray(sim.model.jnt_range[indices], dtype=float).reshape(-1)
        if (
            position.shape != (1,)
            or limits.shape != (2,)
            or not np.isfinite(position).all()
            or not np.isfinite(limits).all()
            or limits[0] >= limits[1]
        ):
            raise ValueError("body control requires finite torso position and limits")
        return {
            "torso_joint_positions_m": position.tolist(),
            "torso_joint_limits_m": limits.tolist(),
        }

    def _body_action_values(self, action: RobotAction) -> tuple[float, ...]:
        """Map body commands in mobile mode; never reinterpret them as EEF targets."""
        import numpy as np

        x, y, yaw, delta, closed = body_command(action.arguments)
        robot, composite, arm, gripper, parts, splits = self._arm_control_layout()
        state = self._body_proprioception()
        if not state:
            raise ValueError("control_body requires measured torso position and limits")
        for name in ("base", "torso"):
            if not np.all(np.asarray(parts[name].input_min) == -1) or not np.all(
                np.asarray(parts[name].input_max) == 1
            ):
                raise ValueError("control_body requires normalized [-1, 1] controller inputs")
        current = state["torso_joint_positions_m"][0]
        lower, upper = state["torso_joint_limits_m"]
        target = current + delta * float(np.asarray(parts["torso"].output_max).reshape(-1)[0])
        # MuJoCo permits tiny contact/limit overshoots. Neutral or inward motion
        # remains available for recovery, but outward targets are refused.
        if delta and not min(current, lower) - 1e-9 <= target <= max(current, upper) + 1e-9:
            raise ValueError("torso_command would exceed the measured torso joint limits")
        commands = {
            arm: np.zeros(6),
            gripper: np.array([1.0 if closed else -1.0]),
            "base": np.array([x, y, yaw]),
            "torso": np.array([delta]),
            "base_mode": 1,
        }
        values = robot.create_action_vector(commands)
        expected = np.zeros(self._native.action_dim)
        for part, (start, end) in splits.items():
            expected[start:end] = commands[part]
        expected[-1] = 1
        if np.shape(values) != expected.shape or not np.allclose(values, expected):
            raise ValueError("control_body named action mapping changed body commands")
        # The official Gym wrapper converts 0/1 gripper and mode to native +/-1.
        return (0.0,) * 6 + (float(closed), x, y, yaw, delta, 1.0)

    def preview_actions(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        """Read arm targets or mobile commands without stepping or changing controllers."""
        with self._lock:
            # Fail with the closed-backend error before the executor, which
            # would otherwise reject the submission with a scheduler error.
            self._open()
            return self._executor.submit(self._preview_actions_bound, actions).result()

    def _preview_actions_bound(self, actions: Sequence[RobotAction]) -> dict[str, Any]:
        from alphaapollo.common.execution.robotics.pose import osc_action_layout, osc_target_preview
        from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

        self._active("preview_actions")
        if self._state.done:
            raise RobotProtocolError(
                "cannot preview actions after the RoboCasa episode is terminal"
            )
        if (
            not isinstance(actions, Sequence)
            or isinstance(actions, (str, bytes))
            or not 1 <= len(actions) <= 50
            or any(not isinstance(a, RobotAction) for a in actions)
        ):
            raise ValueError("preview_actions requires 1..50 RobotAction values")
        _, _, arm, _, parts, _ = self._arm_control_layout()
        values_list = [self._action_values(action) for action in actions]
        if any(any(v != 0 for v in values[7:11]) or values[11] >= 0.5 for values in values_list):
            osc_action_layout(parts[arm], goal_update_mode="achieved")
            if getattr(parts[arm], "input_ref_frame", "world") != "base":
                raise ValueError("mobile preview requires the robot-base OSC input frame")
            return {
                "kind": "mobile_commands",
                "frame": "robot_base",
                "steps": [
                    {
                        "arm_command": list(values[:6]),
                        "base_command": dict(zip(("x", "y", "yaw"), values[7:10], strict=True)),
                        "torso_command": values[10],
                        "gripper_closed": values[6] >= 0.5,
                        "base_mode": values[11] >= 0.5,
                    }
                    for values in values_list
                ],
                "limitations": (
                    "Decoded controller inputs, not a world-frame EEF trajectory or physics "
                    "rollout. Arm inputs are normalized controller deltas; base x/y/yaw are "
                    "local-base velocity inputs; torso is a joint-position increment each step. "
                    "base_mode selects desired-pose arm goals when true, achieved-pose goals "
                    "when false. Values are shown before native controller clipping/scaling. "
                    "The base frame moves; no future world EEF pose, object motion, contact or "
                    "success is predicted. Use measured feedback after short execution segments. "
                    "Arm edit offsets require an arm-only controller_targets preview; use eef "
                    "or body replacement for this proposal."
                ),
            }
        arm_actions = []
        for values in values_list:
            arm_actions.append([*values[:6], 1.0 if values[6] >= 0.5 else -1.0])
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
            goal_update_mode="achieved",
        )
        result["limitations"] += " RoboCasa preview supports neutral base/torso, arm mode only."
        return result

    def _arm_control_layout(self) -> tuple[Any, Any, str, str, Mapping, Mapping]:
        """Validate the named arm and neutral-body layout without changing controller state."""
        import numpy as np

        robots = getattr(self._native, "robots", ())
        if len(robots) != 1:
            raise ValueError("control_arm requires exactly one RoboCasa robot")
        robot = robots[0]
        arms = tuple(robot.arms)
        if len(arms) != 1 or not isinstance(arms[0], str):
            raise ValueError("control_arm requires a single-arm RoboCasa robot")
        arm = arms[0]
        gripper = f"{arm}_gripper"
        composite = robot.composite_controller
        if composite.name != "HYBRID_MOBILE_BASE":
            raise ValueError(
                "control_arm requires the official HYBRID_MOBILE_BASE composite controller"
            )
        if tuple(composite.arms) != arms:
            raise ValueError("RoboCasa robot and controller arm identities disagree")
        parts = composite.part_controllers
        splits = composite._action_split_indexes
        if not isinstance(parts, Mapping) or not isinstance(splits, Mapping):
            raise ValueError("control_arm requires a named composite action layout")
        if not {arm, gripper} <= parts.keys() or parts.keys() != splits.keys():
            raise ValueError("control_arm requires matching arm/gripper controller action slices")
        if arm != "right" or set(parts) != {arm, gripper, "base", "torso"}:
            raise ValueError("RoboCasa Gym requires the PandaOmron right arm, base and torso")
        if robot.robot_model.naming_prefix != "robot0_":
            raise ValueError("RoboCasa Gym requires the robot0 naming prefix")
        if parts["base"].control_dim != 3 or parts["torso"].control_dim != 1:
            raise ValueError("RoboCasa Gym requires three base and one torso action dimensions")
        if composite.grippers[gripper].dof != 1:
            raise ValueError("control_arm requires a one-dimensional parallel gripper command")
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
        if cursor + 1 != self._native.action_dim:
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
        return robot, composite, arm, gripper, parts, splits

    def action_capabilities(self):
        with self._lock:
            self._active("action_capabilities")
            return self._executor.submit(self._action_capabilities_bound).result()

    def _action_capabilities_bound(self):
        from alphaapollo.common.execution.robotics.pose import osc_action_layout
        from alphaapollo.common.execution.robotics.schemas import (
            RobotActionCapabilities,
            RobotActionComponent,
            RobotActionLayout,
        )

        _, _, arm, _, parts, _ = self._arm_control_layout()
        arm_layout = osc_action_layout(parts[arm], goal_update_mode="achieved")
        # The pinned Gym decoder owns gripper/mode thresholds and named reordering;
        # the live composite above establishes which controller receives each group.
        layout = RobotActionLayout(
            layout_id="native_robocasa_wrapper_12d.v1",
            action_kind="continuous",
            controller_type="hybrid_mobile_base",
            control_mode="mode_selected_delta",
            components=(
                *arm_layout.components[:2],
                RobotActionComponent(
                    "gripper", 1, "binary_close_01", "binary", "gripper", (0.0, 1.0)
                ),
                RobotActionComponent(
                    "base_motion",
                    4,
                    "base_velocity3_torso1",
                    "normalized_command",
                    "robot_base",
                    (-1.0, 1.0),
                ),
                RobotActionComponent(
                    "control_mode", 1, "base_mode_01", "binary", "controller", (0.0, 1.0)
                ),
            ),
            robot_ids=("primary",),
            end_effector_ids=(arm,),
        )
        semantic_actions = {"eef_pose.world_m.quaternion_xyzw.gripper_closed_bool.v1"}
        if self._body_proprioception():
            semantic_actions.add(BODY_COMMAND_ACTION)
        return RobotActionCapabilities(
            native_layout=layout,
            semantic_actions=frozenset(semantic_actions),
        )

    def _pose_action_values(self, action: RobotAction) -> tuple[float, ...]:
        """Map one arm target through the live composite layout, keeping the base still."""
        import numpy as np

        from alphaapollo.common.execution.robotics.pose import osc_action
        from alphaapollo.common.execution.robotics.schemas import to_public_robot_observation

        robot, composite, arm, gripper, parts, splits = self._arm_control_layout()
        controller = parts[arm]
        # A previous VLA action may have selected base tracking (desired mode).
        # Our explicit arm mode uses the newly achieved EEF pose instead.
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
        commands["base_mode"] = -1
        values = robot.create_action_vector(commands)
        # The upstream helper silently ignores unrecognized part names. Verify
        # its result rather than allowing an apparently successful no-op.
        expected = np.zeros(self._native.action_dim)
        for part in (arm, gripper):
            start, end = splits[part]
            expected[start:end] = commands[part]
        expected[-1] = -1
        if np.shape(values) != expected.shape or not np.allclose(values, expected):
            raise ValueError("control_arm named action mapping changed uncontrolled body parts")
        # Gym remaps the canonical 12-D vector into the native named slices.
        # Gripper and mode use a 0.5 threshold, not native +/-1 commands.
        return (*arm_action[:6], float(arm_action[6] > 0), 0.0, 0.0, 0.0, 0.0, 0.0)
