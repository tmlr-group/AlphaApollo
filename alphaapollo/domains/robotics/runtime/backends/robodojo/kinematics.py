"""Robot-only ARX-X5 pose-to-joint projection for the control_arm tool.

Finite-difference damped least squares, bounded per acknowledged simulator step.
The VLA joint-action path does not use this solver.
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

# Per-step bounds of one projection. The official RoboDojo policy moves the X5 joints
# up to 0.10 rad per step at its 90th percentile (0.16 max, group-1 episodes); at
# 0.05 rad and 2 cm the scripted motions sat at the joint bound on most steps and a
# typical 30-40 cm approach took about 45 steps.
_STEP_M = 0.04
_STEP_RAD = 0.2
_JOINT_STEP_RAD = 0.10


def _transform(position, wxyz):
    result = np.eye(4)
    result[:3, 3] = position
    result[:3, :3] = Rotation.from_quat(np.asarray(wxyz)[[1, 2, 3, 0]]).as_matrix()
    return result


class ArmFK:
    def __init__(self, path, names, base, tip):
        self.names = list(names)
        joints = {j.find("child").get("link"): j for j in ET.parse(path).getroot().findall("joint")}
        self.chain = []
        visited = set()
        while tip != base:
            if tip in visited or tip not in joints:
                raise ValueError("URDF arm chain does not reach its base")
            visited.add(tip)
            joint = joints[tip]
            origin = joint.find("origin")
            xyz = (
                np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            rpy = (
                np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                if origin is not None
                else np.zeros(3)
            )
            transform = np.eye(4)
            transform[:3, 3] = xyz
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            axis = joint.find("axis")
            axis = (
                np.fromstring(axis.get("xyz"), sep=" ")
                if axis is not None
                else np.array([1.0, 0.0, 0.0])
            )
            kind = joint.get("type")
            if kind not in {"fixed", "revolute", "continuous"}:
                raise ValueError("Unsupported ARX-X5 joint type")
            self.chain.insert(0, (joint.get("name"), kind, transform, axis))
            tip = joint.find("parent").get("link")
        if [n for n, kind, _, _ in self.chain if kind != "fixed"] != self.names:
            raise ValueError("URDF chain does not match the robot's ordered arm joints")

    def matrix(self, joints):
        result = np.eye(4)
        values = dict(zip(self.names, joints, strict=True))
        for name, kind, origin, axis in self.chain:
            result = result @ origin
            if kind != "fixed":
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(axis * values[name]).as_matrix()
                result = result @ motion
        return result

    def target(self, joints, limits, root, goal):
        joints = np.asarray(joints, dtype=float)
        current = root @ self.matrix(joints)
        translation = goal[:3, 3] - current[:3, 3]
        rotation = Rotation.from_matrix(goal[:3, :3] @ current[:3, :3].T).as_rotvec()
        translation *= min(1.0, _STEP_M / max(np.linalg.norm(translation), 1e-12))
        rotation *= min(1.0, _STEP_RAD / max(np.linalg.norm(rotation), 1e-12))
        jacobian = np.empty((6, len(joints)))
        for index in range(len(joints)):
            displaced = joints.copy()
            displaced[index] += 1e-5
            shifted = root @ self.matrix(displaced)
            jacobian[:3, index] = (shifted[:3, 3] - current[:3, 3]) / 1e-5
            jacobian[3:, index] = (
                Rotation.from_matrix(shifted[:3, :3] @ current[:3, :3].T).as_rotvec() / 1e-5
            )
        delta = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + 0.05**2 * np.eye(6), np.r_[translation, rotation]
        )
        low = np.maximum(limits[:, 0], joints - _JOINT_STEP_RAD)
        high = np.minimum(limits[:, 1], joints + _JOINT_STEP_RAD)
        if np.any(low > high):
            raise ValueError("Robot joint lies outside the bounded valid interval")
        return np.clip(joints + delta, low, high).astype(np.float32)

    def plan(
        self, joints, limits, root, goals, *, tol_m=0.008, tol_rad=0.06, patience=12, max_iter=400
    ):
        """Predict where repeated bounded steps toward each goal end, without moving.

        Iterates the same per-step projection the servo uses, so a goal the servo
        would stall on (joint limit, singular wrist) also stalls here. Each goal
        starts from the joints the previous one ended at. Contact is not modelled.
        """

        joints = np.asarray(joints, dtype=float)
        results = []
        for goal in goals:
            best, last_progress = np.inf, 0
            for iteration in range(max_iter):
                current = root @ self.matrix(joints)
                position_error = float(np.linalg.norm(goal[:3, 3] - current[:3, 3]))
                orientation_error = float(
                    Rotation.from_matrix(goal[:3, :3] @ current[:3, :3].T).magnitude()
                )
                if position_error <= tol_m and orientation_error <= tol_rad:
                    break
                normalized = position_error / tol_m + orientation_error / tol_rad
                if np.isinf(best) or normalized < best - max(0.25, 0.02 * best):
                    best, last_progress = normalized, iteration
                elif iteration - last_progress >= patience:
                    break
                joints = self.target(joints, limits, root, goal).astype(float)
            results.append(
                {
                    "reached": position_error <= tol_m and orientation_error <= tol_rad,
                    "position_error_m": round(position_error, 4),
                    "orientation_error_rad": round(orientation_error, 3),
                    "iterations": iteration,
                }
            )
        return results


class DualKinematics:
    def __init__(self, env):
        self.manager = env.robot_manager
        self.robots = {
            r.arm_name.split("_")[0]: r for r in self.manager.robot_list if r.type == "target"
        }
        if set(self.robots) != {"left", "right"}:
            raise ValueError("control_arm requires the two ARX-X5 target arms")
        self.fk = {
            arm: ArmFK(r.urdf_path, r.arm_joints_name, r.base_link, r.ee_link_name)
            for arm, r in self.robots.items()
        }

    def plan(self, arm, waypoints):
        """Read-only reach prediction for one arm through link-tip waypoints."""

        if arm not in self.robots:
            raise ValueError("reach check requires the left or right arm")
        robot = self.robots[arm]
        goals = []
        for waypoint in waypoints:
            p = np.asarray(waypoint["position"], float)
            q = np.asarray(waypoint["quaternion_wxyz"], float)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p, q]).all():
                raise ValueError("reach check requires finite positions and quaternions")
            goals.append(_transform(p, q / np.linalg.norm(q)))
        measured_root = self.manager.get_link_pose(robot, robot.base_link, is_relative=True)[0]
        root = _transform(measured_root[:3], measured_root[3:])
        joints = self.manager.get_joint(robot)[0]
        key = self.manager.robot_key[self.manager.robot_list.index(robot)]
        limits = key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
        return {"physical_steps": 0, "waypoints": self.fk[arm].plan(joints, limits, root, goals)}

    def target(self, targets):
        return self._target(targets, numeric_gripper=False)

    def target_numeric(self, targets):
        return self._target(targets, numeric_gripper=True)

    def _target(self, targets, *, numeric_gripper):
        if set(targets) != {"left", "right"}:
            raise ValueError("Explicit left/right targets required")
        action = []
        for arm in ("left", "right"):
            robot, target = self.robots[arm], targets[arm]
            p, q = (
                np.asarray(target["position"], float),
                np.asarray(target["quaternion_wxyz"], float),
            )
            grip = (
                target.get("gripper_command") if numeric_gripper else target.get("gripper_closed")
            )
            if numeric_gripper:
                if set(target) != {"position", "quaternion_wxyz", "gripper_command"}:
                    raise ValueError(
                        "numeric EEF targets require explicit pose and native gripper command"
                    )
                valid_grip = type(grip) in (int, float) and np.isfinite(grip) and 0 <= grip <= 1
            else:
                valid_grip = type(grip) is bool
            if (
                p.shape != (3,)
                or q.shape != (4,)
                or not np.isfinite(np.r_[p, q]).all()
                or abs(np.linalg.norm(q) - 1) > 1e-4
                or not valid_grip
            ):
                raise ValueError(
                    "control_arm requires finite pose, unit quaternion and boolean gripper"
                )
            measured_root = self.manager.get_link_pose(robot, robot.base_link, is_relative=True)[0]
            root = _transform(measured_root[:3], measured_root[3:])
            joints = self.manager.get_joint(robot)[0]
            predicted = root @ self.fk[arm].matrix(joints)
            measured = self.manager.get_real_endpose(robot)[0]
            angle = Rotation.from_matrix(
                predicted[:3, :3] @ _transform(measured[:3], measured[3:])[:3, :3].T
            ).magnitude()
            if np.linalg.norm(predicted[:3, 3] - measured[:3]) >= 0.002 or angle >= 0.01:
                raise ValueError("URDF kinematics disagree with the measured robot pose")
            key = self.manager.robot_key[self.manager.robot_list.index(robot)]
            limits = key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
            result = self.fk[arm].target(joints, limits, root, _transform(p, q))
            action.extend([*result.tolist(), float(grip) if numeric_gripper else float(not grip)])
        return dict(action=action, physical_steps=0)
