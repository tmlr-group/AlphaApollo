"""Robot-only ARX-X5 pose-to-joint projection for the control_arm tool.

Finite-difference damped least squares, bounded per acknowledged simulator step.
The VLA joint-action path does not use this solver.
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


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
        translation *= min(1.0, 0.02 / max(np.linalg.norm(translation), 1e-12))
        rotation *= min(1.0, 0.1 / max(np.linalg.norm(rotation), 1e-12))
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
        low, high = np.maximum(limits[:, 0], joints - 0.05), np.minimum(limits[:, 1], joints + 0.05)
        if np.any(low > high):
            raise ValueError("Robot joint lies outside the bounded valid interval")
        return np.clip(joints + delta, low, high).astype(np.float32)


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
