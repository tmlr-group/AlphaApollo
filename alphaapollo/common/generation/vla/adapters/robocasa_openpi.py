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
decode the content-addressed PNG artifacts, flip the raw bottom-up buffers
upright before ``resize_with_pad`` (the orientation selected by a same-scene
byte comparison against the reference wrapper — see the ``_image`` note for
the measured residual), project public proprioception onto the ordered 16-D
fork state, validate the complete 12-D action chunk of 50, and convert its
gripper and control-mode predictions to native robosuite commands. It never
resets or steps a robot backend, slices a chunk, retries inference, or owns
policy lifecycle.

The skeleton is deliberately a self-contained mirror of ``libero_openpi``
rather than a shared base: each adapter file is an auditable, pinned contract
for one benchmark's fork (different revisions, error types, and constants),
and drift between the copies is guarded by the mirrored failure-path tests in
this package. Extracting the shared skeleton is a recorded follow-up, to be
done as its own mechanical change.
"""

from __future__ import annotations

import hashlib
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
    "ROBOCASA_OPENPI_ADAPTER_IDENTITY",
    "RoboCasaOpenPIAdapter",
    "RoboCasaOpenPIAdapterError",
    "RoboCasaOpenPIAdapterIdentity",
    "RoboCasaOpenPICompatibilityError",
    "RoboCasaOpenPIEvidenceError",
    "RoboCasaOpenPIProtocolError",
]

OPENPI_SOURCE_REVISION = "5a6beda9ff99da30b4e1b59320f6a32971d7c397"
OPENPI_POLICY_CONFIG = "pi05_pretrain_human300"
OPENPI_MODEL_TYPE = "pi05"
ROBOCASA_IMAGE_SIZE = 256
POLICY_IMAGE_SIZE = 224
NATIVE_ACTION_DIM = 12
NATIVE_ACTION_CHUNK_SIZE = 50
# The pinned evaluator relies on simulator quaternions (mat2quat), which are
# unit to float rounding; this bound rejects a genuinely wrong input without
# failing on ordinary float32 drift.
QUATERNION_NORM_TOLERANCE = 1e-6

ADAPTER_REVISION = "alphaapollo-openpi-robocasa-v3"
# The flip lives in the fork's gym wrapper, not the eval entrypoint: the
# wrapper hands the client an upright image (``img[::-1, :, :]``), while the
# eval script only resizes. This adapter starts from the backend's raw
# bottom-up artifact, so it performs the same flip itself.
IMAGE_TRANSFORM_REVISION = (
    f"robocasa-benchmark/openpi@{OPENPI_SOURCE_REVISION}:"
    "examples/robocasa/main.py::resize_with_pad_224+convert_to_uint8;"
    "RoboCasa runtime (external to OpenPI):"
    "robocasa/wrappers/gym_wrapper.py::flipud_from_raw"
)
ACTION_EXTRACTION_REVISION = (
    f"robocasa-benchmark/openpi@{OPENPI_SOURCE_REVISION}:"
    "src/openpi/policies/robocasa_policy.py::RobocasaOutputs(actions[..., :12]);"
    "RoboCasa runtime (external to OpenPI)@921c9a5736a8d0ea5589657898aadcfa55a6a195:"
    "robocasa/wrappers/gym_wrapper.py::PandaOmronKeyConverter.unmap_action"
    "(gripper[6],control_mode[11]:<0.5->-1,>=0.5->+1)"
)
STATE_REVISION = (
    "robocasa-benchmark/openpi@"
    f"{OPENPI_SOURCE_REVISION}:examples/robocasa/main.py::state=concat("
    "end_effector_position_relative, end_effector_rotation_relative, "
    "base_position, base_rotation, gripper_qpos)"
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

# Missing or corrupt evidence is normalized by loaders as ``ValueError``.
# Storage and runtime failures must propagate so evaluation marks the run
# system-invalid.
ArtifactLoader = Callable[[ArtifactRef], bytes]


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


class RoboCasaOpenPIAdapterError(ValueError):
    """Base class for adapter-owned validation failures."""


class RoboCasaOpenPICompatibilityError(RoboCasaOpenPIAdapterError):
    """The policy identity cannot serve this pinned adapter contract."""


class RoboCasaOpenPIProtocolError(RobotProtocolError, RoboCasaOpenPIAdapterError):
    """The canonical request or OpenPI response violates the pinned contract."""


class RoboCasaOpenPIEvidenceError(RobotEvidenceError, RoboCasaOpenPIAdapterError):
    """A selected content-addressed image cannot be trusted as evidence."""


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return deepcopy(value)


def _json_mapping(value: Mapping[str, Any], *, path: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise RoboCasaOpenPICompatibilityError(f"{path} must be a mapping")
    copied = _plain_json(value)
    try:
        require_json_value(copied, path=path)
    except ValueError as exc:
        raise RoboCasaOpenPICompatibilityError(str(exc)) from exc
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
        raise RoboCasaOpenPICompatibilityError(
            f"{path}.{key} must be {expected!r} for the RoboCasa OpenPI adapter, got {actual!r}"
        )


def _validated_policy_provenance(value: Mapping[str, Any]) -> dict[str, Any]:
    """Validate only identity fields that affect adapter compatibility."""

    provenance = _json_mapping(value, path="$.policy_provenance")
    expected = provenance.get("expected")
    if not isinstance(expected, Mapping):
        raise RoboCasaOpenPICompatibilityError("$.policy_provenance.expected must be a mapping")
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
        raise RoboCasaOpenPICompatibilityError(
            "$.policy_provenance.server_reported must be a mapping"
        )
    server_identity = server_reported.get("alphaapollo")
    if not isinstance(server_identity, Mapping):
        raise RoboCasaOpenPICompatibilityError(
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


class RoboCasaOpenPIAdapter:
    """Adapt one public RoboCasa observation to one pinned OpenPI inference."""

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
            raise RoboCasaOpenPICompatibilityError(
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
        """Run once and return the complete pinned 50-action native chunk.

        Execution budgets, replanning, per-call deadlines, and backend steps
        belong to the evaluator-facing consumer. Keeping them out of this
        method prevents the Agent tool budget from being mistaken for the
        policy's fixed native output size.
        """

        if not isinstance(observation, PublicRobotObservation):
            raise TypeError("observation must be a PublicRobotObservation")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RoboCasaOpenPIProtocolError("prompt must be a non-empty string")

        inputs, input_evidence = self._prepare_inputs(observation, prompt)
        output = self._policy.infer(inputs)
        actions, output_evidence = self._validated_actions(output)

        adapter_identity = ROBOCASA_OPENPI_ADAPTER_IDENTITY.to_dict()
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
            # RoboticsEvaluationMethod and VLAActTool currently retain actions
            # but not VLAResult.metadata. Keep the complete immutable inference
            # record on every native action so Direct and Agent trajectories
            # do not silently lose checkpoint, transform, or input evidence.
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
        selected = self._selected_cameras(observation)
        # Validate the complete public state before resolving any artifact.
        state = self._state(observation)
        image_decoder, image_tools = self._image_dependencies()
        images = {
            role: self._image(
                selected[role],
                role,
                image_decoder=image_decoder,
                image_tools=image_tools,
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
                role.value: RobotImageOrientation.RAW.value for role in _CAMERA_ROLES
            },
            "required_source_image_orientation": "robocasa_simulator_raw",
            "policy_image_orientation": "flipud_from_raw",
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
            if view.orientation is not RobotImageOrientation.RAW:
                actual_orientation = None if view.orientation is None else view.orientation.value
                raise RoboCasaOpenPIProtocolError(
                    f"{view.name} artifact orientation must be 'raw' for the pinned "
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
    def _image_dependencies() -> tuple[Any, Any]:
        try:
            from PIL import Image
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError("RoboCasaOpenPIAdapter image decoding requires Pillow>=10") from exc
        try:
            from openpi_client import image_tools
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(
                "RoboCasaOpenPIAdapter image transforms require openpi_client"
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
            raise RoboCasaOpenPIEvidenceError(
                f"cannot resolve {role.value} artifact {ref.id!r}: {exc}"
            ) from exc
        if not isinstance(content, bytes):
            raise RoboCasaOpenPIEvidenceError(f"load_artifact must return bytes for {role.value}")
        digest = hashlib.sha256(content).hexdigest()
        if ref.hash != digest or ref.id != digest:
            raise RoboCasaOpenPIEvidenceError(
                f"{role.value} artifact content hash mismatch: expected ref.id and ref.hash "
                f"to equal {digest!r}, got id={ref.id!r}, hash={ref.hash!r}"
            )

        try:
            with image_decoder.open(BytesIO(content)) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise RoboCasaOpenPIEvidenceError(
                        f"{role.value} must decode as RGB PNG, got "
                        f"format={image.format!r}, mode={image.mode!r}"
                    )
                decoded = np.array(image, copy=True)
        except RoboCasaOpenPIEvidenceError:
            raise
        except Exception as exc:
            raise RoboCasaOpenPIEvidenceError(
                f"{role.value} artifact is not a readable PNG: {exc}"
            ) from exc
        expected_shape = (ROBOCASA_IMAGE_SIZE, ROBOCASA_IMAGE_SIZE, 3)
        if decoded.shape != expected_shape or decoded.dtype != np.uint8:
            raise RoboCasaOpenPIEvidenceError(
                f"{role.value} must decode as {ROBOCASA_IMAGE_SIZE}x"
                f"{ROBOCASA_IMAGE_SIZE}x3 uint8 RGB, got shape={decoded.shape}, "
                f"dtype={decoded.dtype}"
            )

        # Vertical flip here, by measurement: the pinned robosuite raw buffer
        # is stored bottom-up (same as LIBERO), while the reference client
        # consumes the wrapper's upright image. A same-scene, same-seed byte
        # comparison on the real runtime (2026-09-03) selected this
        # orientation: the flip lowers the mean pixel difference from ~71/255
        # to ~27/255. The residual is not byte-equality proof — the two frames
        # come from two pipelines' independent encoders — but every
        # alternative orientation scored ~71 or worse. LIBERO's 180-degree
        # flip is that benchmark's own training-time convention.
        upright = np.ascontiguousarray(decoded[::-1])
        resized = image_tools.resize_with_pad(
            upright,
            POLICY_IMAGE_SIZE,
            POLICY_IMAGE_SIZE,
        )
        converted = np.ascontiguousarray(image_tools.convert_to_uint8(resized))
        expected_policy_shape = (POLICY_IMAGE_SIZE, POLICY_IMAGE_SIZE, 3)
        if converted.shape != expected_policy_shape:
            raise RoboCasaOpenPIProtocolError(
                f"OpenPI image transform returned {converted.shape} for {role.value}; "
                f"expected {expected_policy_shape}"
            )
        if converted.dtype != np.uint8:
            raise RoboCasaOpenPIProtocolError(
                f"OpenPI image transform returned dtype {converted.dtype} for "
                f"{role.value}; expected uint8"
            )
        return converted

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
        if not isinstance(output, Mapping):
            raise RoboCasaOpenPIProtocolError("OpenPI policy output must be a mapping")
        if "actions" not in output:
            raise RoboCasaOpenPIProtocolError("OpenPI policy output has no 'actions' field")
        try:
            actions = np.asarray(output["actions"])
        except (TypeError, ValueError) as exc:
            raise RoboCasaOpenPIProtocolError(
                f"OpenPI actions cannot be converted to an array: {exc}"
            ) from exc
        if actions.ndim != 2 or actions.shape[1] != NATIVE_ACTION_DIM:
            raise RoboCasaOpenPIProtocolError(
                f"OpenPI actions must have shape (K, {NATIVE_ACTION_DIM}), got {actions.shape}"
            )
        if actions.shape[0] != NATIVE_ACTION_CHUNK_SIZE:
            raise RoboCasaOpenPIProtocolError(
                f"OpenPI returned {actions.shape[0]} actions, but the pinned native "
                f"chunk must contain exactly {NATIVE_ACTION_CHUNK_SIZE}"
            )
        if not np.issubdtype(actions.dtype, np.floating):
            raise RoboCasaOpenPIProtocolError(
                f"OpenPI actions must have floating dtype, got {actions.dtype}"
            )
        if not np.isfinite(actions).all():
            raise RoboCasaOpenPIProtocolError("OpenPI actions contain NaN or infinity")
        # The reference client goes through PandaOmronKeyConverter.unmap_action;
        # this adapter hands commands straight to robosuite. Match the wrapper's
        # discrete channels after validating every prediction, including those
        # beyond the replan window. Copy because the policy owns its output.
        actions = np.array(actions, copy=True, order="C")
        actions[:, [6, 11]] = np.where(actions[:, [6, 11]] < 0.5, -1.0, 1.0)
        return actions, {
            "actions_shape": list(actions.shape),
            "actions_count": int(actions.shape[0]),
            "actions_dtype": str(actions.dtype),
            "native_action_chunk_size": NATIVE_ACTION_CHUNK_SIZE,
        }


def _numeric_vector(value: object, *, shape: tuple[int, ...], path: str) -> np.ndarray:
    if value is None:
        raise RoboCasaOpenPIProtocolError(f"{path} is required")
    array = np.asarray(value)
    if array.shape != shape:
        raise RoboCasaOpenPIProtocolError(f"{path} must have shape {shape}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        raise RoboCasaOpenPIProtocolError(f"{path} must contain numeric values")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise RoboCasaOpenPIProtocolError(f"{path} must contain only finite values")
    return array
