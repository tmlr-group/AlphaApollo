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

"""Canonical RoboCasa365 observation adapter for the pinned fork Pi0.5 policy.

This module owns only the model boundary: select the three public camera roles,
project public proprioception onto the ordered 16-D state, and preserve the
benchmark-specific action channels for the official Gym converter. Shared OpenPI
boundary mechanics live in ``_openpi``; this module keeps the pinned RoboCasa
contract, transforms, and error types auditable in one place. It never resets
or steps a robot backend, slices a chunk, retries inference, or owns policy
lifecycle.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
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
from alphaapollo.common.execution.robotics.sources import VERSIONS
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
    "ROBOCASA_OPENPI_ACTION_LAYOUT",
    "ROBOCASA_OPENPI_ADAPTER_IDENTITY",
    "RoboCasaOpenPIAdapter",
    "RoboCasaOpenPIAdapterError",
    "RoboCasaOpenPIAdapterIdentity",
    "RoboCasaOpenPICompatibilityError",
    "RoboCasaOpenPIEvidenceError",
    "RoboCasaOpenPIProtocolError",
]

OPENPI_SOURCE_REVISION = VERSIONS["robocasa-openpi"]
OPENPI_POLICY_CONFIG = "pi05_pretrain_human300"
OPENPI_MODEL_TYPE = "pi05"
ROBOCASA_IMAGE_SIZE = 256
POLICY_IMAGE_SIZE = 224
NATIVE_ACTION_DIM = 12
NATIVE_ACTION_CHUNK_SIZE = 50
ADAPTER_REVISION = "alphaapollo-openpi-robocasa-v4"
# The official Gym wrapper supplies upright images and owns action conversion.
IMAGE_TRANSFORM_REVISION = (
    f"robocasa-benchmark/openpi@{OPENPI_SOURCE_REVISION}:"
    "examples/robocasa/main.py::upright+resize_with_pad_224+convert_to_uint8"
)
ACTION_EXTRACTION_REVISION = (
    f"robocasa-benchmark/openpi@{OPENPI_SOURCE_REVISION}:"
    "src/openpi/policies/robocasa_policy.py::RobocasaOutputs(actions[..., :12]);"
    "official_gym_action_passthrough"
)
STATE_REVISION = (
    "robocasa-benchmark/openpi@"
    f"{OPENPI_SOURCE_REVISION}:examples/robocasa/main.py::state=concat("
    "end_effector_position_relative, end_effector_rotation_relative, "
    "base_position, base_rotation, gripper_qpos)"
)

ROBOCASA_OPENPI_ACTION_LAYOUT = RobotActionLayout(
    layout_id="openpi_robocasa365_wrapper_12d.v1",
    action_kind="continuous",
    controller_type="hybrid_mobile_base",
    control_mode="mode_selected_delta",
    components=(
        RobotActionComponent(
            "position", 3, "delta_xyz", "normalized_command", "robot_base", (-1.0, 1.0)
        ),
        RobotActionComponent(
            # Gym passes this through; default_pandaomron.json scales the
            # normalized OSC input to [-0.5, 0.5] radians inside the controller.
            "rotation",
            3,
            "axis_angle_delta",
            "normalized_command",
            "robot_base",
            (-1.0, 1.0),
        ),
        RobotActionComponent("gripper", 1, "binary_close_01", "binary", "gripper", (0.0, 1.0)),
        RobotActionComponent(
            "base_motion",
            4,
            "base_velocity3_torso1",
            "normalized_command",
            "robot_base",
            (-1.0, 1.0),
        ),
        RobotActionComponent("control_mode", 1, "base_mode_01", "binary", "controller", (0.0, 1.0)),
    ),
    robot_ids=("primary",),
    end_effector_ids=("right",),
)

# The official 16-D state order, field for field. Every entry is published by
# the RoboCasa Backend straight from the same robosuite sensors the reference
# client reads, so the adapter concatenates instead of re-deriving geometry.
_STATE_FIELDS = (
    "end_effector_position_in_base_m",
    "end_effector_quaternion_in_base_xyzw",
    "base_position_m",
    "base_quaternion_xyzw",
    "gripper_joint_positions_m",
)
_STATE_FIELD_WIDTHS = (3, 4, 3, 4, 2)

# The three public camera roles the fork's three input slots consume, in the
# order the state assembly reads them (fixed left agentview, wrist, exactly
# one auxiliary = right agentview).
_CAMERA_ROLES = (
    RobotCameraRole.FIXED,
    RobotCameraRole.WRIST,
    RobotCameraRole.AUXILIARY,
)


@dataclass(frozen=True, slots=True)
class RoboCasaOpenPIAdapterIdentity:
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
    state_revision: str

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
            "state_revision": self.state_revision,
        }


ROBOCASA_OPENPI_ADAPTER_IDENTITY = RoboCasaOpenPIAdapterIdentity(
    schema_version=1,
    provider="openpi",
    model_type=OPENPI_MODEL_TYPE,
    openpi_source_revision=OPENPI_SOURCE_REVISION,
    policy_config=OPENPI_POLICY_CONFIG,
    native_action_chunk_size=NATIVE_ACTION_CHUNK_SIZE,
    native_action_dim=NATIVE_ACTION_DIM,
    source_image_size=ROBOCASA_IMAGE_SIZE,
    policy_image_size=POLICY_IMAGE_SIZE,
    adapter_revision=ADAPTER_REVISION,
    image_transform_revision=IMAGE_TRANSFORM_REVISION,
    action_extraction_revision=ACTION_EXTRACTION_REVISION,
    state_revision=STATE_REVISION,
)


ISSUE613_OPENPI_REVISION = "ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8"


def robocasa_openpi_identity(
    source_revision: str = OPENPI_SOURCE_REVISION,
) -> RoboCasaOpenPIAdapterIdentity:
    """Select an audited input/output contract, preserving the default pin.

    The two upstream versions differ only in the example evaluator's horizon
    multiplier. Apollo owns horizons and never invokes that evaluation loop.
    """
    if source_revision not in {OPENPI_SOURCE_REVISION, ISSUE613_OPENPI_REVISION}:
        raise ValueError("unsupported RoboCasa OpenPI source revision")
    return replace(
        ROBOCASA_OPENPI_ADAPTER_IDENTITY,
        openpi_source_revision=source_revision,
        image_transform_revision=IMAGE_TRANSFORM_REVISION.replace(
            OPENPI_SOURCE_REVISION, source_revision
        ),
        action_extraction_revision=ACTION_EXTRACTION_REVISION.replace(
            OPENPI_SOURCE_REVISION, source_revision
        ),
        state_revision=STATE_REVISION.replace(OPENPI_SOURCE_REVISION, source_revision),
    )


class RoboCasaOpenPIAdapterError(ValueError):
    """Base class for adapter-owned validation failures."""


class RoboCasaOpenPICompatibilityError(RoboCasaOpenPIAdapterError):
    """The policy identity cannot serve this pinned adapter contract."""


class RoboCasaOpenPIProtocolError(RobotProtocolError, RoboCasaOpenPIAdapterError):
    """The canonical request or OpenPI response violates the pinned contract."""


class RoboCasaOpenPIEvidenceError(RobotEvidenceError, RoboCasaOpenPIAdapterError):
    """A selected content-addressed image cannot be trusted as evidence."""


class RoboCasaOpenPIAdapter:
    """Adapt one public RoboCasa observation to one pinned OpenPI inference."""

    action_layout = ROBOCASA_OPENPI_ACTION_LAYOUT

    def __init__(
        self,
        *,
        policy: VLAPolicy,
        load_artifact: ArtifactLoader,
        source_revision: str = OPENPI_SOURCE_REVISION,
    ) -> None:
        if not isinstance(policy, VLAPolicy):
            raise TypeError("policy must implement VLAPolicy")
        if not callable(load_artifact):
            raise TypeError("load_artifact must be callable")
        policy_provenance = getattr(policy, "provenance", None)
        if not isinstance(policy_provenance, Mapping):
            raise RoboCasaOpenPICompatibilityError(
                "the OpenPI policy must expose its provenance mapping"
            )

        self._identity = robocasa_openpi_identity(source_revision)
        self._policy = policy
        self._load_artifact = load_artifact
        self._policy_provenance = validated_policy_provenance(
            policy_provenance,
            source_revision=source_revision,
            policy_config=OPENPI_POLICY_CONFIG,
            model_type=OPENPI_MODEL_TYPE,
            error_type=RoboCasaOpenPICompatibilityError,
            benchmark_name="RoboCasa",
        )

    def infer(
        self,
        *,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> VLAResult:
        """Run once and return the complete pinned 50-action native chunk.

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
            adapter_identity=self._identity,
            model_type=OPENPI_MODEL_TYPE,
            protocol_error=RoboCasaOpenPIProtocolError,
        )

    def _prepare_inputs(
        self,
        observation: PublicRobotObservation,
        prompt: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        selected = self._selected_cameras(observation)
        # Validate the complete public state before resolving any artifact.
        state = self._state(observation)
        image_decoder, image_tools = image_dependencies("RoboCasaOpenPIAdapter")
        images = {
            role: decode_openpi_image(
                ref=selected[role],
                role=role,
                load_artifact=self._load_artifact,
                image_decoder=image_decoder,
                image_tools=image_tools,
                source_image_size=ROBOCASA_IMAGE_SIZE,
                policy_image_size=POLICY_IMAGE_SIZE,
                transform=np.ascontiguousarray,
                evidence_error=RoboCasaOpenPIEvidenceError,
                protocol_error=RoboCasaOpenPIProtocolError,
            )
            for role in _CAMERA_ROLES
        }
        inputs = {
            "observation/image": images[RobotCameraRole.FIXED],
            "observation/wrist_image": images[RobotCameraRole.WRIST],
            "observation/right_image": images[RobotCameraRole.AUXILIARY],
            "observation/state": state,
            "prompt": prompt,
        }
        evidence = {
            "selected_camera_artifact_ids": {
                role.value: selected[role].id for role in _CAMERA_ROLES
            },
            "source_image_orientations": {
                role.value: RobotImageOrientation.UPRIGHT.value for role in _CAMERA_ROLES
            },
            "required_source_image_orientation": "robocasa_gym_upright",
            "policy_image_orientation": "upright",
            "image_shape": [POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE, 3],
            "image_dtype": "uint8",
            "state_fields": list(_STATE_FIELDS),
            "state_field_widths": list(_STATE_FIELD_WIDTHS),
            "state_shape": [sum(_STATE_FIELD_WIDTHS)],
            "prompt": prompt,
        }
        return inputs, evidence

    @staticmethod
    def _selected_cameras(
        observation: PublicRobotObservation,
    ) -> dict[RobotCameraRole, ArtifactRef]:
        """Pin the three roles the fork client feeds, nothing else.

        The fixed role lands on the left agent view and the wrist role on the
        eye-in-hand camera through the public role map; exactly one auxiliary
        view (the right agent view) must remain, because the fork's Pi0.5
        transform requires the right image rather than zero-padding it.
        """

        selected: dict[RobotCameraRole, ArtifactRef] = {}
        auxiliary = []
        for view in observation.rgb_views:
            if view.orientation is not RobotImageOrientation.UPRIGHT:
                actual_orientation = None if view.orientation is None else view.orientation.value
                raise RoboCasaOpenPIProtocolError(
                    f"{view.name} artifact orientation must be 'upright' for the pinned "
                    f"RoboCasa transform, got {actual_orientation!r}"
                )
            ref = view.artifact_ref
            if ref.type != "image/png":
                raise RoboCasaOpenPIProtocolError(
                    f"{view.name} artifact must be image/png, got {ref.type!r}"
                )
            if view.role is RobotCameraRole.FIXED:
                if RobotCameraRole.FIXED in selected:
                    raise RoboCasaOpenPIProtocolError(
                        "RoboCasa OpenPI observation requires exactly one "
                        f"{RobotCameraRole.FIXED.value!r} RGB view"
                    )
                selected[RobotCameraRole.FIXED] = ref
            elif view.role is RobotCameraRole.WRIST:
                if RobotCameraRole.WRIST in selected:
                    raise RoboCasaOpenPIProtocolError(
                        "RoboCasa OpenPI observation requires exactly one "
                        f"{RobotCameraRole.WRIST.value!r} RGB view"
                    )
                selected[RobotCameraRole.WRIST] = ref
            else:
                auxiliary.append((view.name, ref))
        missing = [
            role for role in (RobotCameraRole.FIXED, RobotCameraRole.WRIST) if role not in selected
        ]
        if missing:
            raise RoboCasaOpenPIProtocolError(
                "RoboCasa OpenPI observation requires exactly one "
                f"{RobotCameraRole.FIXED.value!r} and one "
                f"{RobotCameraRole.WRIST.value!r} RGB view; missing "
                f"{[role.value for role in missing]}"
            )
        if len(auxiliary) != 1:
            raise RoboCasaOpenPIProtocolError(
                "RoboCasa OpenPI observation requires exactly one auxiliary RGB "
                "view (the right agent view) for the Pi0.5 right image, got "
                f"{len(auxiliary)}"
            )
        selected[RobotCameraRole.AUXILIARY] = auxiliary[0][1]
        return selected

    @staticmethod
    def _state(observation: PublicRobotObservation) -> np.ndarray:
        proprio = observation.proprioception
        if proprio is None:
            raise RoboCasaOpenPIProtocolError("RoboCasa OpenPI observation requires proprioception")
        segments = []
        for name, width in zip(_STATE_FIELDS, _STATE_FIELD_WIDTHS, strict=True):
            vector = _numeric_vector(
                getattr(proprio, name),
                shape=(width,),
                path=f"$.observation.proprioception.{name}",
                error_type=RoboCasaOpenPIProtocolError,
            )
            if name.endswith("_quaternion_in_base_xyzw") or name == "base_quaternion_xyzw":
                norm = float(np.linalg.norm(vector))
                if abs(norm - 1.0) > QUATERNION_NORM_TOLERANCE:
                    # Reject instead of renormalizing: a non-unit quaternion
                    # means the Backend published a wrong orientation, and
                    # silently repairing it would hide that fault while still
                    # reporting a plausible state.
                    raise RoboCasaOpenPIProtocolError(
                        f"$.observation.proprioception.{name} must be a unit "
                        f"quaternion, got norm {norm!r}"
                    )
            segments.append(vector)
        projected = np.concatenate(segments)
        if projected.shape != (sum(_STATE_FIELD_WIDTHS),) or not np.isfinite(projected).all():
            raise RoboCasaOpenPIProtocolError(
                "OpenPI RoboCasa state projection must contain sixteen finite values"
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
            error_type=RoboCasaOpenPIProtocolError,
        )
