# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Canonical LIBERO observation adapter for the pinned OpenPI Pi0.5 policy.

This module owns only the model boundary: select the public fixed and wrist
camera roles, decode the content-addressed PNG artifacts, apply the pinned
OpenPI LIBERO image transform, project public proprioception to the ordered
8-D state, and validate the complete native 7-D action chunk. It never resets
or steps a robot backend, slices a chunk, retries inference, or owns policy
lifecycle.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    RobotActionComponent,
    RobotActionLayout,
    RobotCameraRole,
    RobotEvidenceError,
    RobotImageOrientation,
    RobotProtocolError,
)
from alphaapollo.common.generation.vla.adapters._openpi import (
    QUATERNION_NORM_TOLERANCE,
    ArtifactLoader,
    build_openpi_result,
    decode_openpi_image,
    image_dependencies,
    validate_openpi_actions,
    validated_policy_provenance,
)
from alphaapollo.common.generation.vla.adapters._openpi import (
    numeric_vector as _numeric_vector,
)
from alphaapollo.common.generation.vla.base import VLAPolicy
from alphaapollo.common.generation.vla.result import VLAResult

__all__ = [
    "LIBERO_OPENPI_ACTION_LAYOUT",
    "LIBERO_OPENPI_ADAPTER_IDENTITY",
    "LiberoOpenPIAdapter",
    "LiberoOpenPIAdapterError",
    "LiberoOpenPIAdapterIdentity",
    "LiberoOpenPICompatibilityError",
    "LiberoOpenPIEvidenceError",
    "LiberoOpenPIProtocolError",
]

OPENPI_SOURCE_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"
OPENPI_POLICY_CONFIG = "pi05_libero"
OPENPI_MODEL_TYPE = "pi05"
LIBERO_IMAGE_SIZE = 256
POLICY_IMAGE_SIZE = 224
NATIVE_ACTION_DIM = 7
NATIVE_ACTION_CHUNK_SIZE = 10
ADAPTER_REVISION = "alphaapollo-openpi-libero-v3"
IMAGE_TRANSFORM_REVISION = (
    f"openpi@{OPENPI_SOURCE_REVISION}:examples/libero/main.py::"
    "rotate_180+resize_with_pad_224+convert_to_uint8"
)
ACTION_EXTRACTION_REVISION = (
    f"openpi@{OPENPI_SOURCE_REVISION}:"
    "src/openpi/policies/libero_policy.py::LiberoOutputs(actions[..., :7])"
)

LIBERO_OPENPI_ACTION_LAYOUT = RobotActionLayout(
    layout_id="openpi_libero_osc_7d.v1",
    action_kind="continuous",
    controller_type="osc_pose",
    control_mode="delta_achieved_goal",
    components=(
        RobotActionComponent(
            "position", 3, "delta_xyz", "normalized_command", "world", (-1.0, 1.0)
        ),
        RobotActionComponent(
            "rotation",
            3,
            "axis_angle_delta",
            "normalized_command",
            "world",
            (-1.0, 1.0),
        ),
        RobotActionComponent(
            "gripper",
            1,
            "binary_close_positive",
            "normalized_command",
            "gripper",
            (-1.0, 1.0),
        ),
    ),
    robot_ids=("primary",),
    end_effector_ids=("primary",),
)

_CAMERA_ROLES = (RobotCameraRole.FIXED, RobotCameraRole.WRIST)
_STATE_FIELDS = (
    "end_effector_position_m[0]",
    "end_effector_position_m[1]",
    "end_effector_position_m[2]",
    "end_effector_axis_angle_rad[0]",
    "end_effector_axis_angle_rad[1]",
    "end_effector_axis_angle_rad[2]",
    "gripper_joint_positions_m[0]",
    "gripper_joint_positions_m[1]",
)


@dataclass(frozen=True, slots=True)
class LiberoOpenPIAdapterIdentity:
    """Static compatibility identity available before resources start."""

    schema_version: int
    provider: str
    model_type: str
    openpi_source_revision: str
    policy_config: str
    native_action_chunk_size: int
    native_action_dim: int
    source_image_size: int
    policy_image_size: int
    adapter_revision: str
    image_transform_revision: str
    action_extraction_revision: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "provider": self.provider,
            "model_type": self.model_type,
            "openpi_source_revision": self.openpi_source_revision,
            "policy_config": self.policy_config,
            "native_action_chunk_size": self.native_action_chunk_size,
            "native_action_dim": self.native_action_dim,
            "source_image_size": self.source_image_size,
            "policy_image_size": self.policy_image_size,
            "adapter_revision": self.adapter_revision,
            "image_transform_revision": self.image_transform_revision,
            "action_extraction_revision": self.action_extraction_revision,
        }


LIBERO_OPENPI_ADAPTER_IDENTITY = LiberoOpenPIAdapterIdentity(
    schema_version=1,
    provider="openpi",
    model_type=OPENPI_MODEL_TYPE,
    openpi_source_revision=OPENPI_SOURCE_REVISION,
    policy_config=OPENPI_POLICY_CONFIG,
    native_action_chunk_size=NATIVE_ACTION_CHUNK_SIZE,
    native_action_dim=NATIVE_ACTION_DIM,
    source_image_size=LIBERO_IMAGE_SIZE,
    policy_image_size=POLICY_IMAGE_SIZE,
    adapter_revision=ADAPTER_REVISION,
    image_transform_revision=IMAGE_TRANSFORM_REVISION,
    action_extraction_revision=ACTION_EXTRACTION_REVISION,
)


class LiberoOpenPIAdapterError(ValueError):
    """Base class for adapter-owned validation failures."""


class LiberoOpenPICompatibilityError(LiberoOpenPIAdapterError):
    """The policy identity cannot serve this pinned adapter contract."""


class LiberoOpenPIProtocolError(RobotProtocolError, LiberoOpenPIAdapterError):
    """The canonical request or OpenPI response violates the pinned contract."""


class LiberoOpenPIEvidenceError(RobotEvidenceError, LiberoOpenPIAdapterError):
    """A selected content-addressed image cannot be trusted as evidence."""


class LiberoOpenPIAdapter:
    """Adapt one public LIBERO observation to one pinned OpenPI inference."""

    action_layout = LIBERO_OPENPI_ACTION_LAYOUT

    def __init__(
        self,
        *,
        policy: VLAPolicy,
        load_artifact: ArtifactLoader,
    ) -> None:
        if not isinstance(policy, VLAPolicy):
            raise TypeError("policy must implement VLAPolicy")
        if not callable(load_artifact):
            raise TypeError("load_artifact must be callable")
        policy_provenance = getattr(policy, "provenance", None)
        if not isinstance(policy_provenance, Mapping):
            raise LiberoOpenPICompatibilityError(
                "the OpenPI policy must expose its provenance mapping"
            )

        self._policy = policy
        self._load_artifact = load_artifact
        self._policy_provenance = validated_policy_provenance(
            policy_provenance,
            source_revision=OPENPI_SOURCE_REVISION,
            policy_config=OPENPI_POLICY_CONFIG,
            model_type=OPENPI_MODEL_TYPE,
            error_type=LiberoOpenPICompatibilityError,
            benchmark_name="LIBERO",
        )

    def infer(
        self,
        *,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> VLAResult:
        """Run once and return the complete pinned 10-action native chunk.

        Execution budgets, replanning, per-call deadlines, and backend steps
        belong to the evaluator-facing consumer. Keeping them out of this
        method prevents the Agent tool budget from being mistaken for the
        policy's fixed native output size.
        """

        return build_openpi_result(
            policy=self._policy,
            policy_provenance=self._policy_provenance,
            observation=observation,
            prompt=prompt,
            prepare_inputs=self._prepare_inputs,
            validate_actions=self._validated_actions,
            adapter_identity=LIBERO_OPENPI_ADAPTER_IDENTITY,
            model_type=OPENPI_MODEL_TYPE,
            protocol_error=LiberoOpenPIProtocolError,
        )

    def _prepare_inputs(
        self,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        selected: dict[RobotCameraRole, ArtifactRef] = {}
        for role in _CAMERA_ROLES:
            matching = [view for view in observation.rgb_views if view.role is role]
            if len(matching) != 1:
                raise LiberoOpenPIProtocolError(
                    "LIBERO OpenPI observation requires exactly one "
                    f"{role.value!r} RGB view, got {len(matching)}"
                )
            view = matching[0]
            if view.orientation is not RobotImageOrientation.RAW:
                actual_orientation = None if view.orientation is None else view.orientation.value
                raise LiberoOpenPIProtocolError(
                    f"{role.value} artifact orientation must be 'raw' for the pinned "
                    f"LIBERO transform, got {actual_orientation!r}"
                )
            ref = view.artifact_ref
            if ref.type != "image/png":
                raise LiberoOpenPIProtocolError(
                    f"{role.value} artifact must be image/png, got {ref.type!r}"
                )
            selected[role] = ref

        # Validate the complete public state before resolving either artifact.
        state = self._state(observation)
        image_decoder, image_tools = image_dependencies("LiberoOpenPIAdapter")
        fixed = decode_openpi_image(
            ref=selected[RobotCameraRole.FIXED],
            role=RobotCameraRole.FIXED,
            load_artifact=self._load_artifact,
            image_decoder=image_decoder,
            image_tools=image_tools,
            source_image_size=LIBERO_IMAGE_SIZE,
            policy_image_size=POLICY_IMAGE_SIZE,
            transform=lambda image: image[::-1, ::-1],
            evidence_error=LiberoOpenPIEvidenceError,
            protocol_error=LiberoOpenPIProtocolError,
        )
        wrist = decode_openpi_image(
            ref=selected[RobotCameraRole.WRIST],
            role=RobotCameraRole.WRIST,
            load_artifact=self._load_artifact,
            image_decoder=image_decoder,
            image_tools=image_tools,
            source_image_size=LIBERO_IMAGE_SIZE,
            policy_image_size=POLICY_IMAGE_SIZE,
            transform=lambda image: image[::-1, ::-1],
            evidence_error=LiberoOpenPIEvidenceError,
            protocol_error=LiberoOpenPIProtocolError,
        )
        inputs = {
            "observation/image": fixed,
            "observation/wrist_image": wrist,
            "observation/state": state,
            "prompt": prompt,
        }
        evidence = {
            "selected_camera_artifact_ids": {
                role.value: selected[role].id for role in _CAMERA_ROLES
            },
            "source_image_orientations": {
                role.value: RobotImageOrientation.RAW.value for role in _CAMERA_ROLES
            },
            "required_source_image_orientation": "libero_simulator_raw",
            "policy_image_orientation": "rotate_180_from_raw",
            "image_shape": [POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE, 3],
            "image_dtype": "uint8",
            "state_fields": list(_STATE_FIELDS),
            "state_shape": [8],
            "prompt": prompt,
        }
        return inputs, evidence

    @staticmethod
    def _state(observation: PublicRobotObservation) -> np.ndarray:
        proprio = observation.proprioception
        if proprio is None:
            raise LiberoOpenPIProtocolError("LIBERO OpenPI observation requires proprioception")
        position = _numeric_vector(
            proprio.end_effector_position_m,
            shape=(3,),
            path="$.observation.proprioception.end_effector_position_m",
            error_type=LiberoOpenPIProtocolError,
        )
        quaternion = _numeric_vector(
            proprio.end_effector_quaternion_xyzw,
            shape=(4,),
            path="$.observation.proprioception.end_effector_quaternion_xyzw",
            error_type=LiberoOpenPIProtocolError,
        )
        norm = float(np.linalg.norm(quaternion))
        if abs(norm - 1.0) > QUATERNION_NORM_TOLERANCE:
            # Reject instead of renormalizing: a non-unit quaternion means the
            # Backend published a wrong orientation, and silently repairing it
            # would hide that fault while still reporting a plausible state.
            raise LiberoOpenPIProtocolError(
                "$.observation.proprioception.end_effector_quaternion_xyzw must be a unit "
                f"quaternion, got norm {norm!r}"
            )
        gripper = _numeric_vector(
            proprio.gripper_joint_positions_m,
            shape=(2,),
            path="$.observation.proprioception.gripper_joint_positions_m",
            error_type=LiberoOpenPIProtocolError,
        )
        projected = np.concatenate((position, _quat2axisangle(quaternion), gripper))
        if projected.shape != (8,) or not np.isfinite(projected).all():
            raise LiberoOpenPIProtocolError(
                "OpenPI LIBERO state projection must contain eight finite values"
            )
        return np.ascontiguousarray(projected)

    @staticmethod
    def _validated_actions(
        output: Mapping[str, Any],
    ) -> tuple[np.ndarray, dict[str, Any]]:
        return validate_openpi_actions(
            output,
            action_dim=NATIVE_ACTION_DIM,
            chunk_size=NATIVE_ACTION_CHUNK_SIZE,
            error_type=LiberoOpenPIProtocolError,
        )


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Pinned official LIBERO evaluator conversion (robosuite origin)."""

    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / denominator
