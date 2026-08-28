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

import hashlib
import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from typing import Any

import numpy as np

from alphaapollo.common.artifacts.schemas import ArtifactRef, require_json_value
from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    RobotAction,
    RobotCameraRole,
    RobotEvidenceError,
    RobotImageOrientation,
    RobotProtocolError,
)
from alphaapollo.common.generation.vla.base import VLAPolicy
from alphaapollo.common.generation.vla.result import VLAResult

__all__ = [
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
# The pinned axis-angle conversion divides by sqrt(1 - w*w), which is only the
# rotation angle when the quaternion is a unit quaternion. Simulator output is
# unit to float rounding, so this bound rejects a genuinely wrong input without
# failing on ordinary float32 drift.
QUATERNION_NORM_TOLERANCE = 1e-6

ADAPTER_REVISION = "alphaapollo-openpi-libero-v3"
IMAGE_TRANSFORM_REVISION = (
    f"openpi@{OPENPI_SOURCE_REVISION}:examples/libero/main.py::"
    "rotate_180+resize_with_pad_224+convert_to_uint8"
)
ACTION_EXTRACTION_REVISION = (
    f"openpi@{OPENPI_SOURCE_REVISION}:"
    "src/openpi/policies/libero_policy.py::LiberoOutputs(actions[..., :7])"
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

# Missing or corrupt evidence is normalized by loaders as ``ValueError``.
# Storage and runtime failures must propagate so evaluation marks the run system-invalid.
ArtifactLoader = Callable[[ArtifactRef], bytes]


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


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return deepcopy(value)


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise LiberoOpenPICompatibilityError(f"{path} must be a mapping")
    copied = _plain_json(value)
    try:
        require_json_value(copied, path=path)
    except ValueError as exc:
        raise LiberoOpenPICompatibilityError(str(exc)) from exc
    return copied


def _require_compatibility_value(
    identity: Mapping[str, Any],
    *,
    key: str,
    expected: str,
    path: str,
) -> None:
    actual = identity.get(key)
    if actual != expected:
        raise LiberoOpenPICompatibilityError(
            f"{path}.{key} must be {expected!r} for the LIBERO OpenPI adapter, got {actual!r}"
        )


def _validated_policy_provenance(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate only identity fields that affect adapter compatibility."""

    provenance = _json_mapping(value, path="$.policy_provenance")
    expected = provenance.get("expected")
    if not isinstance(expected, Mapping):
        raise LiberoOpenPICompatibilityError("$.policy_provenance.expected must be a mapping")
    _require_compatibility_value(
        expected,
        key="openpi_source_revision",
        expected=OPENPI_SOURCE_REVISION,
        path="$.policy_provenance.expected",
    )
    _require_compatibility_value(
        expected,
        key="policy_config",
        expected=OPENPI_POLICY_CONFIG,
        path="$.policy_provenance.expected",
    )
    if "model_type" in expected:
        _require_compatibility_value(
            expected,
            key="model_type",
            expected=OPENPI_MODEL_TYPE,
            path="$.policy_provenance.expected",
        )

    server_reported = provenance.get("server_reported")
    if not isinstance(server_reported, Mapping):
        raise LiberoOpenPICompatibilityError(
            "$.policy_provenance.server_reported must be a mapping"
        )
    server_identity = server_reported.get("alphaapollo")
    if not isinstance(server_identity, Mapping):
        raise LiberoOpenPICompatibilityError(
            "$.policy_provenance.server_reported.alphaapollo must be a mapping"
        )
    _require_compatibility_value(
        server_identity,
        key="openpi_source_revision",
        expected=OPENPI_SOURCE_REVISION,
        path="$.policy_provenance.server_reported.alphaapollo",
    )
    _require_compatibility_value(
        server_identity,
        key="policy_config",
        expected=OPENPI_POLICY_CONFIG,
        path="$.policy_provenance.server_reported.alphaapollo",
    )
    if "model_type" in server_identity:
        _require_compatibility_value(
            server_identity,
            key="model_type",
            expected=OPENPI_MODEL_TYPE,
            path="$.policy_provenance.server_reported.alphaapollo",
        )
    return provenance


class LiberoOpenPIAdapter:
    """Adapt one public LIBERO observation to one pinned OpenPI inference."""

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
        self._policy_provenance = _validated_policy_provenance(policy_provenance)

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

        if not isinstance(observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
        if not isinstance(prompt, str) or not prompt.strip():
            raise LiberoOpenPIProtocolError("prompt must be a non-empty string")

        inputs, input_evidence = self._prepare_inputs(observation, prompt)
        output = self._policy.infer(inputs)
        actions, output_evidence = self._validated_actions(output)

        adapter_identity = LIBERO_OPENPI_ADAPTER_IDENTITY.to_dict()
        inference_evidence = {
            "schema_version": 1,
            "policy": self._policy_provenance,
            "adapter": adapter_identity,
            "input": input_evidence,
            "output": output_evidence,
        }
        action_provenance = {
            "provider": "openpi",
            "model": OPENPI_MODEL_TYPE,
            "adapter": adapter_identity,
            # RoboticsEvaluationMethod and VLAActTool currently retain actions but
            # not VLAResult.metadata. Keep the complete immutable inference
            # record on every native action so Direct and Agent trajectories do
            # not silently lose checkpoint, transform, or input evidence.
            "inference": inference_evidence,
        }
        robot_actions = tuple(
            RobotAction(
                kind="continuous",
                arguments={"values": row.tolist()},
                provenance={**action_provenance, "chunk_index": index},
            )
            for index, row in enumerate(actions)
        )
        return VLAResult(
            actions=robot_actions,
            provider="openpi",
            model=OPENPI_MODEL_TYPE,
            metadata=inference_evidence,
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
        image_decoder, image_tools = self._image_dependencies()
        fixed = self._image(
            selected[RobotCameraRole.FIXED],
            RobotCameraRole.FIXED,
            image_decoder=image_decoder,
            image_tools=image_tools,
        )
        wrist = self._image(
            selected[RobotCameraRole.WRIST],
            RobotCameraRole.WRIST,
            image_decoder=image_decoder,
            image_tools=image_tools,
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
    def _image_dependencies() -> tuple[Any, Any]:
        try:
            from PIL import Image
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError("LiberoOpenPIAdapter image decoding requires Pillow>=10") from exc
        try:
            from openpi_client import image_tools
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "LiberoOpenPIAdapter image transforms require openpi_client"
            ) from exc
        return Image, image_tools

    def _image(
        self,
        ref: ArtifactRef,
        role: RobotCameraRole,
        *,
        image_decoder: Any,
        image_tools: Any,
    ) -> np.ndarray:
        try:
            content = self._load_artifact(ref)
        except ValueError as exc:
            raise LiberoOpenPIEvidenceError(
                f"cannot resolve {role.value} artifact {ref.id!r}: {exc}"
            ) from exc
        if not isinstance(content, bytes):
            raise LiberoOpenPIEvidenceError(f"load_artifact must return bytes for {role.value}")
        digest = hashlib.sha256(content).hexdigest()
        if ref.hash != digest or ref.id != digest:
            raise LiberoOpenPIEvidenceError(
                f"{role.value} artifact content hash mismatch: expected ref.id and ref.hash "
                f"to equal {digest!r}, got id={ref.id!r}, hash={ref.hash!r}"
            )

        try:
            with image_decoder.open(BytesIO(content)) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise LiberoOpenPIEvidenceError(
                        f"{role.value} must decode as RGB PNG, got "
                        f"format={image.format!r}, mode={image.mode!r}"
                    )
                decoded = np.array(image, copy=True)
        except LiberoOpenPIEvidenceError:
            raise
        except Exception as exc:
            raise LiberoOpenPIEvidenceError(
                f"{role.value} artifact is not a readable PNG: {exc}"
            ) from exc
        expected_shape = (LIBERO_IMAGE_SIZE, LIBERO_IMAGE_SIZE, 3)
        if decoded.shape != expected_shape or decoded.dtype != np.uint8:
            raise LiberoOpenPIEvidenceError(
                f"{role.value} must decode as {LIBERO_IMAGE_SIZE}x{LIBERO_IMAGE_SIZE}x3 "
                f"uint8 RGB, got shape={decoded.shape}, dtype={decoded.dtype}"
            )

        policy_view = np.ascontiguousarray(decoded[::-1, ::-1])
        resized = image_tools.resize_with_pad(
            policy_view,
            POLICY_IMAGE_SIZE,
            POLICY_IMAGE_SIZE,
        )
        converted = np.ascontiguousarray(image_tools.convert_to_uint8(resized))
        expected_policy_shape = (POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE, 3)
        if converted.shape != expected_policy_shape:
            raise LiberoOpenPIProtocolError(
                f"OpenPI image transform returned {converted.shape} for {role.value}; "
                f"expected {expected_policy_shape}"
            )
        if converted.dtype != np.uint8:
            raise LiberoOpenPIProtocolError(
                f"OpenPI image transform returned dtype {converted.dtype} for "
                f"{role.value}; expected uint8"
            )
        return converted

    @staticmethod
    def _state(observation: PublicRobotObservation) -> np.ndarray:
        proprio = observation.proprioception
        if proprio is None:
            raise LiberoOpenPIProtocolError("LIBERO OpenPI observation requires proprioception")
        position = _numeric_vector(
            proprio.end_effector_position_m,
            shape=(3,),
            path="$.observation.proprioception.end_effector_position_m",
        )
        quaternion = _numeric_vector(
            proprio.end_effector_quaternion_xyzw,
            shape=(4,),
            path="$.observation.proprioception.end_effector_quaternion_xyzw",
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
        if not isinstance(output, Mapping):
            raise LiberoOpenPIProtocolError("OpenPI policy output must be a mapping")
        if "actions" not in output:
            raise LiberoOpenPIProtocolError("OpenPI policy output has no 'actions' field")
        try:
            actions = np.asarray(output["actions"])
        except (TypeError, ValueError) as exc:
            raise LiberoOpenPIProtocolError(
                f"OpenPI actions cannot be converted to an array: {exc}"
            ) from exc
        if actions.ndim != 2 or actions.shape[1] != NATIVE_ACTION_DIM:
            raise LiberoOpenPIProtocolError(
                f"OpenPI actions must have shape (K, {NATIVE_ACTION_DIM}), got {actions.shape}"
            )
        if actions.shape[0] != NATIVE_ACTION_CHUNK_SIZE:
            raise LiberoOpenPIProtocolError(
                f"OpenPI returned {actions.shape[0]} actions, but the pinned native "
                f"chunk must contain exactly {NATIVE_ACTION_CHUNK_SIZE}"
            )
        if not np.issubdtype(actions.dtype, np.floating):
            raise LiberoOpenPIProtocolError(
                f"OpenPI actions must have floating dtype, got {actions.dtype}"
            )
        if not np.isfinite(actions).all():
            raise LiberoOpenPIProtocolError("OpenPI actions contain NaN or infinity")
        actions = np.ascontiguousarray(actions)
        return actions, {
            "actions_shape": list(actions.shape),
            "actions_count": int(actions.shape[0]),
            "actions_dtype": str(actions.dtype),
            "native_action_chunk_size": NATIVE_ACTION_CHUNK_SIZE,
        }


def _numeric_vector(value: object, *, shape: tuple[int, ...], path: str) -> np.ndarray:
    if value is None:
        raise LiberoOpenPIProtocolError(f"{path} is required")
    array = np.asarray(value)
    if array.shape != shape:
        raise LiberoOpenPIProtocolError(f"{path} must have shape {shape}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        raise LiberoOpenPIProtocolError(f"{path} must contain numeric values")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise LiberoOpenPIProtocolError(f"{path} must contain only finite values")
    return array


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Pinned official LIBERO evaluator conversion (robosuite origin)."""

    quat = quat.copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    denominator = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(denominator, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / denominator
