# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Shiduo OpenPI VLABench policy boundary: three views and absolute EE actions.

Matches examples/vlabench/eval.py at the pinned fork. Scheduling, simulator
steps, episode resets and action-chunk consumption belong to the evaluator.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from alphaapollo.common.execution.robotics import RobotCameraRole, RobotImageOrientation
from alphaapollo.common.execution.robotics.backends.vlabench.contracts import (
    ACTION_LAYOUT,
    OPENPI_REVISION,
    ROBOT_FRAME_OFFSET,
)
from alphaapollo.common.execution.robotics.protocol import RobotEvidenceError, RobotProtocolError
from alphaapollo.common.execution.robotics.schemas import PublicRobotObservation
from alphaapollo.common.generation.vla.adapters._openpi import (
    build_openpi_result,
    decode_openpi_image,
    image_dependencies,
    numeric_vector,
    validate_openpi_actions,
    validated_policy_provenance,
)
from alphaapollo.common.generation.vla.base import VLAPolicy
from alphaapollo.common.generation.vla.result import VLAResult


@dataclass(frozen=True, slots=True)
class VLABenchOpenPIAdapterIdentity:
    schema_version: int = 1
    provider: str = "openpi"
    model_type: str = "pi0"
    openpi_source_revision: str = OPENPI_REVISION
    policy_config: str = "pi0_ft_vlabench_primitive"
    native_action_chunk_size: int = 50
    native_action_dim: int = 7
    source_image_size: int = 480
    policy_image_size: int = 480
    adapter_revision: str = "alphaapollo-vlabench-openpi-v3"
    image_transform_revision: str = "eval.py:front+right+wrist_upright;server_ResizeImages"
    action_extraction_revision: str = "VLABenchOutputs:actions[:,:7];absolute_ee_training_origin"
    state_revision: str = "eval.py:world_pos-minus-training_offset+euler_xyz+binary_gripper_closed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


VLABENCH_OPENPI_ADAPTER_IDENTITY = VLABenchOpenPIAdapterIdentity()


class VLABenchOpenPIProtocolError(RobotProtocolError, ValueError):
    """The public observation or returned action chunk violates the policy contract."""


class VLABenchOpenPIAdapter:
    action_layout = ACTION_LAYOUT

    def __init__(self, *, policy: VLAPolicy, load_artifact):
        if not isinstance(policy, VLAPolicy) or not callable(load_artifact):
            raise TypeError("VLABench adapter requires a VLAPolicy and artifact loader")
        self._policy = policy
        self._load_artifact = load_artifact
        identity = VLABENCH_OPENPI_ADAPTER_IDENTITY
        self._provenance = validated_policy_provenance(
            getattr(policy, "provenance", None),
            source_revision=identity.openpi_source_revision,
            policy_config=identity.policy_config,
            model_type=identity.model_type,
            error_type=VLABenchOpenPIProtocolError,
            benchmark_name="VLABench",
        )

    def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
        return build_openpi_result(
            policy=self._policy,
            policy_provenance=self._provenance,
            observation=observation,
            prompt=prompt,
            prepare_inputs=self._prepare_inputs,
            validate_actions=self._validated_actions,
            adapter_identity=VLABENCH_OPENPI_ADAPTER_IDENTITY,
            model_type="pi0",
            protocol_error=VLABenchOpenPIProtocolError,
        )

    def _prepare_inputs(
        self, observation: PublicRobotObservation, prompt: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        from scipy.spatial.transform import Rotation

        proprio = observation.proprioception
        if proprio is None:
            raise VLABenchOpenPIProtocolError("VLABench requires proprioception")

        def vector(value, width, name):
            return numeric_vector(
                value, shape=(width,), path=name, error_type=VLABenchOpenPIProtocolError
            )

        position = vector(proprio.end_effector_position_m, 3, "position")
        quat = vector(proprio.end_effector_quaternion_xyzw, 4, "quaternion")
        if proprio.gripper_closed is None:
            raise VLABenchOpenPIProtocolError("VLABench requires the gripper_closed sensor")
        if abs(np.linalg.norm(quat) - 1) > 1e-6:
            raise VLABenchOpenPIProtocolError("VLABench quaternion must be unit length")
        state = np.concatenate(
            (
                position - ROBOT_FRAME_OFFSET,
                Rotation.from_quat(quat).as_euler("xyz"),
                [float(proprio.gripper_closed)],
            )
        )
        selected = {}
        slots = {
            RobotCameraRole.FIXED: "observation/image",
            RobotCameraRole.AUXILIARY: "observation/second_image",
            RobotCameraRole.WRIST: "observation/wrist_image",
        }
        for view in observation.rgb_views:
            if (
                view.role not in slots
                or view.role in selected
                or view.orientation is not RobotImageOrientation.UPRIGHT
            ):
                raise VLABenchOpenPIProtocolError(
                    "VLABench requires exactly front, right and wrist upright views"
                )
            selected[view.role] = view.artifact_ref
        if set(selected) != set(slots):
            raise VLABenchOpenPIProtocolError("VLABench observation is missing a required camera")
        decoder, image_tools = image_dependencies("VLABenchOpenPIAdapter")
        # The fork's evaluator sends the original 480x480 frames. Its policy
        # transform owns the 224x224 resize; do not resize twice on the client.
        inputs = {
            slot: decode_openpi_image(
                ref=selected[role],
                role=role,
                load_artifact=self._load_artifact,
                image_decoder=decoder,
                image_tools=image_tools,
                source_image_size=480,
                policy_image_size=480,
                transform=np.ascontiguousarray,
                evidence_error=RobotEvidenceError,
                protocol_error=VLABenchOpenPIProtocolError,
            )
            for role, slot in slots.items()
        }
        inputs.update({"observation/state": state, "prompt": prompt})
        return inputs, {
            "selected_camera_artifact_ids": {role.value: ref.id for role, ref in selected.items()},
            "image_shape": [480, 480, 3],
            "state_shape": [7],
            "prompt": prompt,
        }

    @staticmethod
    def _validated_actions(output: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        return validate_openpi_actions(
            output, action_dim=7, chunk_size=50, error_type=VLABenchOpenPIProtocolError
        )
