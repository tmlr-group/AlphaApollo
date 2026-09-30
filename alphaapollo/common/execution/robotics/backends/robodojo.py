"""One Apollo episode over GPT-as-Policy's pinned RoboDojo native RPC worker.

The external worker owns Isaac Sim, reset settling, IK, native task checks and
video recording. This adapter never retries a motion or restarts that worker.
Each worker accepts one reset only; a new episode requires a fresh worker.
"""

from __future__ import annotations

import hashlib
import types
from collections.abc import Mapping
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import numpy as np

from alphaapollo.common.execution.robotics.backends.robodojo_protocol import (
    ACTION_LAYOUT,
    GPT_AS_POLICY_REVISION,
    PROTOCOL,
    ROBODOJO_REVISION,
)
from alphaapollo.common.execution.robotics.pose import quaternion
from alphaapollo.common.execution.robotics.protocol import EEF_POSE_NAMED_ARMS_ACTION
from alphaapollo.common.execution.robotics.schemas import (
    EpisodeResetContext,
    PublicRobotArmState,
    RobotAction,
    RobotActionCapabilities,
    RobotEpisodeStatus,
    RobotObservation,
    RobotResetResult,
    RobotTask,
    RobotTransition,
)

_PROTOCOL_SHA256 = "815c2ee8b6a5086825b057ddeff3261c37411eabd6a2a5541e297307cf3c4942"
CAMERAS = {
    "cam_high": "fixed_camera",
    "cam_left_wrist": "left_wrist_camera",
    "cam_right_wrist": "right_wrist_camera",
}


def connect_robodojo(
    *,
    source_checkout: str,
    host: str,
    port: int,
    timeout_s: float,
    connect_timeout_s: float | None = None,
):
    """Reuse the exact upstream wire codec without adding its tree to sys.path.

    The digest verifies the local codec only, not the remote simulator install.
    Source checkout is a trusted operator configuration, never a model input.
    """
    path = Path(source_checkout) / "hybrid_rollout/robodojo/robodojo_server/protocol.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != _PROTOCOL_SHA256:
        raise ValueError(f"RoboDojo RPC codec must match GPT-as-Policy {GPT_AS_POLICY_REVISION}")
    module = types.ModuleType("_apollo_robodojo_wire")
    exec(compile(source, str(path), "exec"), module.__dict__)
    client = module.RPCClient(
        host, port, timeout=timeout_s if connect_timeout_s is None else connect_timeout_s
    )
    try:
        # The native constructor keeps its connect timeout on the socket.
        # A nearly exhausted startup budget must not shorten later RPCs.
        client.sock.settimeout(timeout_s)
    except BaseException:
        client.close()
        raise
    return client


def _array(value, shape, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"RoboDojo {name} must be finite with shape {shape}")
    return array.astype(float)


class RoboDojoBackend:
    """ARX-X5 dual-arm backend; one ACK is one native control step."""

    def __init__(self, *, client, artifact_store):
        self._client = client
        self._store = artifact_store
        self._episode_id = None
        self._reset_attempted = False
        self._closed = False
        self._poisoned = False
        self._observation = None
        self._status = RobotEpisodeStatus(False, False, None, None, 0)
        self._source = None
        self._finished = False

    def action_capabilities(self):
        self.observe()
        return RobotActionCapabilities(ACTION_LAYOUT, frozenset({EEF_POSE_NAMED_ARMS_ACTION}))

    def _request(self, op, **args):
        if self._closed or self._poisoned:
            raise RuntimeError("RoboDojo connection closed or uncertain; motion cannot be replayed")
        try:
            return self._client.request(op, **args)
        except BaseException:
            self._poisoned = True
            self._client.close()
            raise

    def _active_request(self, op, **args):
        if self._episode_id is None:
            raise RuntimeError("RoboDojo episode has not reset")
        return self._request(op, episode_id=self._episode_id, step_id=self.steps_used, **args)

    def reset(self, task: RobotTask, context: EpisodeResetContext) -> RobotResetResult:
        if self._reset_attempted:
            raise RuntimeError(
                "RoboDojo requires a fresh worker for each episode; reset cannot repeat"
            )
        if task.benchmark != "robodojo" or task.environment_version != ROBODOJO_REVISION:
            raise ValueError("RoboDojo task must declare the pinned benchmark/environment revision")
        native_task = task.backend_metadata.get("native_task")
        if not isinstance(native_task, str) or not native_task.strip():
            raise ValueError("RoboDojo task.backend_metadata.native_task is required")
        self._reset_attempted = True
        try:
            meta = self._request("metadata")
            expected = {
                "simulator": "RoboDojo",
                "robot_adapter": "dual_arx_x5",
                "action_dim": 14,
                "action_horizon": 50,
                "frame": "environment_origin",
                "gripper_semantics": "continuous_0_closed_1_open",
                "task": native_task,
            }
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError("RoboDojo worker task/embodiment metadata does not match")
            evaluated = task.backend_metadata.get("protocol") == PROTOCOL
            if (
                evaluated
                and meta.get("max_episode_steps") != task.backend_metadata["max_episode_steps"]
            ):
                raise ValueError("RoboDojo native horizon differs from the prepared catalog")
            reply = self._request(
                "reset",
                seed=context.initial_state_index,
                source="student",
                policy_version="apollo-diagnostic",
            )
            self._episode_id = reply["episode_id"]
            if (
                not isinstance(self._episode_id, str)
                or not self._episode_id
                or reply["step_id"] != 0
            ):
                raise ValueError("Invalid RoboDojo reset identity")
            reset_meta = reply["metadata"]
            if (
                reset_meta.get("eval_seed") != context.simulator_seed
                or reset_meta.get("layout_id") != context.initial_state_index
            ):
                raise ValueError("RoboDojo eval_seed/layout_id differs from the prepared task")
            raw = self._active_request("teacher_observation")
            if not isinstance(raw["instruction"], str) or not raw["instruction"].strip():
                raise ValueError("RoboDojo requires a native task instruction")
            if raw["instruction"] != reply["instruction"] or (
                not evaluated and raw["instruction"] != task.instruction
            ):
                raise ValueError("RoboDojo native instruction differs from the public task prompt")
            if evaluated:
                identity = reset_meta.get("evaluation_case", {})
                if (
                    identity.get("case_id") != task.backend_metadata["case"]["case_id"]
                    or identity.get("panel_sha256") != task.backend_metadata["panel_sha256"]
                ):
                    raise ValueError("RoboDojo worker did not verify the prepared evaluation case")
            self._source = "student"
            self._observation = self._convert_observation(raw)
            return RobotResetResult(
                self._observation,
                info={
                    "native_reset": reply,
                    "rpc_codec_sha256": _PROTOCOL_SHA256,
                    "remote_source_revision_verified": False,
                    "apollo_episode_id": context.episode_id,
                },
            )
        except BaseException:
            self._poisoned = True
            self._client.close()
            raise

    def _convert_observation(self, raw):
        from PIL import Image

        states = _array(raw["states"], (14,), "state")
        poses = _array(raw["eef_positions"], (2, 3), "EEF positions")
        quats = _array(raw["eef_quaternions_wxyz"], (2, 4), "EEF rotations")
        arms, refs, roles = {}, [], {}
        for i, name in enumerate(("left", "right")):
            offset = i * 7
            values = dict(
                joint_positions_rad=states[offset : offset + 6].tolist(),
                end_effector_position_m=poses[i].tolist(),
                end_effector_quaternion_xyzw=quats[i, [1, 2, 3, 0]].tolist(),
                gripper_opening=float(states[offset + 6]),
                end_effector_frame="environment_origin",
            )
            PublicRobotArmState(**values)
            arms[name] = values
        for native, public in CAMERAS.items():
            rgb = np.asarray(raw[native])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"RoboDojo {native} must be uint8 HWC RGB")
            encoded = BytesIO()
            Image.fromarray(rgb).save(encoded, format="PNG")
            artifact = self._store.put(
                encoded.getvalue(),
                type_="image/png",
                created_by="robodojo-backend",
            )
            ref = self._store.ref(artifact)
            refs.append(ref)
            roles[public] = ref.id
        return RobotObservation(
            state={"arms": arms, "instruction": raw["instruction"]},
            artifact_refs=tuple(refs),
            timestamp=datetime.now(timezone.utc).isoformat(),
            backend_metadata={
                "artifact_roles": roles,
                "environment": {"image_orientation": "upright"},
            },
        )

    def observe(self):
        if self._observation is None or self._poisoned or self._closed:
            raise RuntimeError("No valid RoboDojo observation")
        return self._observation

    def execute(self, action: RobotAction) -> RobotTransition:
        self.observe()
        if self._status.done:
            raise RuntimeError("RoboDojo episode is terminal")
        if action.kind == "eef_pose":
            targets = action.arguments.get("targets")
            if not isinstance(targets, Mapping) or set(targets) != {"left", "right"}:
                raise ValueError("RoboDojo eef_pose requires explicit left/right targets")
            converted = {}
            for name, target in targets.items():
                if set(target) != {"position", "quaternion_xyzw", "gripper_closed"}:
                    raise ValueError("Invalid RoboDojo EEF target fields")
                q = quaternion(target["quaternion_xyzw"])
                p = _array(target["position"], (3,), "EEF position")
                if type(target["gripper_closed"]) is not bool:
                    raise ValueError("RoboDojo requires unit quaternion and boolean gripper")
                converted[name] = dict(
                    position=p.tolist(),
                    quaternion_wxyz=q[[3, 0, 1, 2]].tolist(),
                    gripper_closed=target["gripper_closed"],
                )
            source = "gpt_eef"
        elif action.kind == "joint_position":
            if set(action.arguments) != {"values"}:
                raise ValueError("RoboDojo joint_position expects values only")
            values = self._validate_action(action.arguments["values"])
            source = "student"
        else:
            raise ValueError(f"Unsupported RoboDojo action: {action.kind}")
        try:
            if source != self._source:
                self._active_request("switch_control_source", source=source)
                self._source = source
            if source == "gpt_eef":
                ik = self._active_request("eef_joint_target", targets=converted)
                if ik.get("physical_steps") != 0:
                    raise ValueError("RoboDojo IK unexpectedly advanced the simulator")
                values = self._validate_action(ik["action"])
            reply = self._active_request("chunk_step", actions=[values])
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
                info={"control_source": source},
            )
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

    def status(self):
        if self._poisoned:
            raise RuntimeError("RoboDojo state is uncertain; episode is invalid")
        return self._status

    @property
    def steps_used(self):
        return self._status.episode_steps_used

    @property
    def terminated(self):
        return self._status.terminated

    @property
    def truncated(self):
        return self._status.truncated

    @property
    def success(self):
        return self._status.success

    @property
    def termination_reason(self):
        return self._status.termination_reason

    def close(self):
        if self._closed:
            return
        try:
            self.finish(reason="apollo_close")
        finally:
            self._closed = True
            self._client.close()

    def finish(self, *, reason):
        if self._episode_id is not None and not self._poisoned and not self._finished:
            result = self._active_request("finish_pilot", reason=reason)
            self._finished = True
            return result
        return None
