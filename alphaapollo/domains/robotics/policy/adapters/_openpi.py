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

"""Shared, benchmark-neutral mechanics for the pinned OpenPI adapters.

LIBERO and RoboCasa keep their benchmark-specific input projections and
transforms in their public adapter modules. This module owns only the
identical boundary mechanics: provenance validation, artifact decoding,
action-shape validation, and result construction.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from copy import deepcopy
from io import BytesIO
from typing import Any, Protocol, runtime_checkable

import numpy as np
from alphacore.artifacts.schemas import ArtifactRef, require_json_value
from alphacore.generation.vla.base import PublicVLAAdapter, VLAPolicy
from alphacore.generation.vla.result import VLAResult

from alphaapollo.domains.robotics.runtime import (
    PublicRobotObservation,
    RobotAction,
    RobotCameraRole,
)
from alphaapollo.domains.robotics.runtime.evidence import occurrence, record_service_receipt

__all__ = [
    "ArtifactLoader",
    "OpenPIAdapterFactory",
    "OpenPIAdapterIdentity",
    "OpenPIAdapterProtocol",
    "QUATERNION_NORM_TOLERANCE",
    "decode_openpi_image",
    "image_dependencies",
    "numeric_vector",
    "validate_openpi_actions",
    "validated_policy_provenance",
]

ArtifactLoader = Callable[[ArtifactRef], bytes]
ErrorType = type[Exception]
QUATERNION_NORM_TOLERANCE = 1e-6


@runtime_checkable
class OpenPIAdapterIdentity(Protocol):
    """The common identity contract consumed by workflow composition."""

    model_type: str
    openpi_source_revision: str
    policy_config: str
    native_action_chunk_size: int
    native_action_dim: int
    source_image_size: int
    policy_image_size: int

    def to_dict(self) -> dict[str, Any]:
        """Return the immutable identity as JSON-compatible data."""
        ...


# Preserve the former OpenPI-specific import as an alias of the public contract.
OpenPIAdapterProtocol = PublicVLAAdapter


class OpenPIAdapterFactory(Protocol):
    """Construct one benchmark adapter around a long-lived VLA policy."""

    def __call__(
        self,
        *,
        policy: VLAPolicy,
        load_artifact: ArtifactLoader,
    ) -> PublicVLAAdapter: ...


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return deepcopy(value)


def _json_mapping(value: object, *, path: str, error_type: ErrorType) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise error_type(f"{path} must be a mapping")
    copied = _plain_json(value)
    try:
        require_json_value(copied, path=path)
    except ValueError as exc:
        raise error_type(str(exc)) from exc
    return copied


def _require_compatibility_value(
    identity: Mapping[str, Any],
    *,
    key: str,
    expected: str,
    path: str,
    error_type: ErrorType,
    benchmark_name: str,
) -> None:
    actual = identity.get(key)
    if actual != expected:
        raise error_type(
            f"{path}.{key} must be {expected!r} for the {benchmark_name} OpenPI adapter, "
            f"got {actual!r}"
        )


def validated_policy_provenance(
    value: object,
    *,
    source_revision: str,
    policy_config: str,
    model_type: str,
    error_type: ErrorType,
    benchmark_name: str,
) -> dict[str, Any]:
    """Validate the identity fields shared by both pinned OpenPI adapters."""

    provenance = _json_mapping(value, path="$.policy_provenance", error_type=error_type)
    expected = provenance.get("expected")
    if not isinstance(expected, Mapping):
        raise error_type("$.policy_provenance.expected must be a mapping")
    _require_compatibility_value(
        expected,
        key="openpi_source_revision",
        expected=source_revision,
        path="$.policy_provenance.expected",
        error_type=error_type,
        benchmark_name=benchmark_name,
    )
    _require_compatibility_value(
        expected,
        key="policy_config",
        expected=policy_config,
        path="$.policy_provenance.expected",
        error_type=error_type,
        benchmark_name=benchmark_name,
    )
    if "model_type" in expected:
        _require_compatibility_value(
            expected,
            key="model_type",
            expected=model_type,
            path="$.policy_provenance.expected",
            error_type=error_type,
            benchmark_name=benchmark_name,
        )

    server_reported = provenance.get("server_reported")
    if not isinstance(server_reported, Mapping):
        raise error_type("$.policy_provenance.server_reported must be a mapping")
    server_identity = server_reported.get("alphaapollo")
    if not isinstance(server_identity, Mapping):
        raise error_type("$.policy_provenance.server_reported.alphaapollo must be a mapping")
    _require_compatibility_value(
        server_identity,
        key="openpi_source_revision",
        expected=source_revision,
        path="$.policy_provenance.server_reported.alphaapollo",
        error_type=error_type,
        benchmark_name=benchmark_name,
    )
    _require_compatibility_value(
        server_identity,
        key="policy_config",
        expected=policy_config,
        path="$.policy_provenance.server_reported.alphaapollo",
        error_type=error_type,
        benchmark_name=benchmark_name,
    )
    if "model_type" in server_identity:
        _require_compatibility_value(
            server_identity,
            key="model_type",
            expected=model_type,
            path="$.policy_provenance.server_reported.alphaapollo",
            error_type=error_type,
            benchmark_name=benchmark_name,
        )
    return provenance


def image_dependencies(adapter_name: str) -> tuple[Any, Any]:
    try:
        from PIL import Image
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(f"{adapter_name} image decoding requires Pillow>=10") from exc
    try:
        from openpi_client import image_tools
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(f"{adapter_name} image transforms require openpi_client") from exc
    return Image, image_tools


def decode_openpi_image(
    *,
    ref: ArtifactRef,
    role: RobotCameraRole,
    load_artifact: ArtifactLoader,
    image_decoder: Any,
    image_tools: Any,
    source_image_size: int,
    policy_image_size: int,
    transform: Callable[[np.ndarray], np.ndarray],
    evidence_error: ErrorType,
    protocol_error: ErrorType,
) -> np.ndarray:
    try:
        content = load_artifact(ref)
    except ValueError as exc:
        raise evidence_error(f"cannot resolve {role.value} artifact {ref.id!r}: {exc}") from exc
    if not isinstance(content, bytes):
        raise evidence_error(f"load_artifact must return bytes for {role.value}")
    digest = hashlib.sha256(content).hexdigest()
    if ref.hash != digest or ref.id != digest:
        raise evidence_error(
            f"{role.value} artifact content hash mismatch: expected ref.id and ref.hash "
            f"to equal {digest!r}, got id={ref.id!r}, hash={ref.hash!r}"
        )

    try:
        with image_decoder.open(BytesIO(content)) as image:
            if image.format != "PNG" or image.mode != "RGB":
                raise evidence_error(
                    f"{role.value} must decode as RGB PNG, got "
                    f"format={image.format!r}, mode={image.mode!r}"
                )
            decoded = np.array(image, copy=True)
    except evidence_error:
        raise
    except Exception as exc:
        raise evidence_error(f"{role.value} artifact is not a readable PNG: {exc}") from exc
    expected_shape = (source_image_size, source_image_size, 3)
    if decoded.shape != expected_shape or decoded.dtype != np.uint8:
        raise evidence_error(
            f"{role.value} must decode as {source_image_size}x"
            f"{source_image_size}x3 uint8 RGB, got shape={decoded.shape}, "
            f"dtype={decoded.dtype}"
        )

    policy_view = np.ascontiguousarray(transform(decoded))
    resized = image_tools.resize_with_pad(policy_view, policy_image_size, policy_image_size)
    converted = np.ascontiguousarray(image_tools.convert_to_uint8(resized))
    expected_policy_shape = (policy_image_size, policy_image_size, 3)
    if converted.shape != expected_policy_shape:
        raise protocol_error(
            f"OpenPI image transform returned {converted.shape} for {role.value}; "
            f"expected {expected_policy_shape}"
        )
    if converted.dtype != np.uint8:
        raise protocol_error(
            f"OpenPI image transform returned dtype {converted.dtype} for "
            f"{role.value}; expected uint8"
        )
    return converted


def numeric_vector(
    value: object,
    *,
    shape: tuple[int, ...],
    path: str,
    error_type: ErrorType,
) -> np.ndarray:
    if value is None:
        raise error_type(f"{path} is required")
    array = np.asarray(value)
    if array.shape != shape:
        raise error_type(f"{path} must have shape {shape}, got {array.shape}")
    if not np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_):
        raise error_type(f"{path} must contain numeric values")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise error_type(f"{path} must contain only finite values")
    return array


def validate_openpi_actions(
    output: Mapping[str, Any],
    *,
    action_dim: int,
    chunk_size: int,
    error_type: ErrorType,
    postprocess: Callable[[np.ndarray], None] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not isinstance(output, Mapping):
        raise error_type("OpenPI policy output must be a mapping")
    if "actions" not in output:
        raise error_type("OpenPI policy output has no 'actions' field")
    try:
        actions = np.asarray(output["actions"])
    except (TypeError, ValueError) as exc:
        raise error_type(f"OpenPI actions cannot be converted to an array: {exc}") from exc
    if actions.ndim != 2 or actions.shape[1] != action_dim:
        raise error_type(f"OpenPI actions must have shape (K, {action_dim}), got {actions.shape}")
    if actions.shape[0] != chunk_size:
        raise error_type(
            f"OpenPI returned {actions.shape[0]} actions, but the pinned native "
            f"chunk must contain exactly {chunk_size}"
        )
    if not np.issubdtype(actions.dtype, np.floating):
        raise error_type(f"OpenPI actions must have floating dtype, got {actions.dtype}")
    if not np.isfinite(actions).all():
        raise error_type("OpenPI actions contain NaN or infinity")
    actions = np.array(actions, copy=True, order="C")
    if postprocess is not None:
        postprocess(actions)
    return actions, {
        "actions_shape": list(actions.shape),
        "actions_count": int(actions.shape[0]),
        "actions_dtype": str(actions.dtype),
        "native_action_chunk_size": chunk_size,
    }


def resolve_prediction(prediction, policy: VLAPolicy) -> VLAResult:
    """Resolve one adapter request through the existing synchronous policy client."""
    try:
        inputs = next(prediction)
        try:
            output = policy.infer(inputs)
        except Exception as exc:
            prediction.throw(exc)
            raise
        try:
            prediction.send(output)
        except StopIteration as finished:
            return finished.value
        raise RuntimeError("OpenPI adapter produced more than one prediction request")
    finally:
        prediction.close()


def iterate_openpi_result(
    *,
    policy_provenance: Mapping[str, Any],
    observation: PublicRobotObservation,
    prompt: str,
    prepare_inputs: Callable[[PublicRobotObservation, str], tuple[dict[str, Any], dict[str, Any]]],
    validate_actions: Callable[[Mapping[str, Any]], tuple[np.ndarray, dict[str, Any]]],
    adapter_identity: OpenPIAdapterIdentity,
    model_type: str,
    protocol_error: ErrorType,
    require_harness: bool = False,
    require_task_session: bool = False,
):
    service_id = (
        policy_provenance["server_reported"].get("alphaapollo", {}).get("harness_service_id")
    )
    if require_harness and (not isinstance(service_id, str) or not service_id):
        raise protocol_error(
            "Harness evaluation requires an identified native model service; "
            "start it with --harness-port"
        )
    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be a PublicRobotObservation")
    if not isinstance(prompt, str) or not prompt.strip():
        raise protocol_error("prompt must be a non-empty string")

    with occurrence("adapter", adapter=adapter_identity.to_dict(), prompt=prompt) as adapter_scope:
        inputs, input_evidence = prepare_inputs(observation, prompt)
        if adapter_scope is not None:
            adapter_scope.journal.update(
                adapter_scope.parent_id, input=input_evidence, stage="prepared"
            )
        with occurrence("policy_client", remote_model_evidence="unavailable") as policy_scope:
            from alphaapollo.domains.robotics.policy.sampling import prediction_request

            output = yield from prediction_request(inputs, policy_provenance["server_reported"])
            if not isinstance(output, Mapping):
                raise protocol_error("OpenPI policy output must be a mapping")
            if require_harness and output.get("alphaapollo_harness_service_id") != service_id:
                raise protocol_error(
                    "Harness inference came from a different model-service instance"
                )
            session_id = output.get("alphaapollo_policy_session_id")
            if require_task_session and (
                output.get("alphaapollo_policy_scope") != "task"
                or not isinstance(session_id, str)
                or not session_id
            ):
                raise protocol_error("The model service did not use a task-scoped policy session")
            if policy_scope is not None:
                receipt = output.get("alphaapollo_inference")
                record_service_receipt(policy_scope, receipt)
        if adapter_scope is not None:
            adapter_scope.journal.update(adapter_scope.parent_id, stage="output_validation")
        actions, output_evidence = validate_actions(output)
        if require_harness and session_id is not None:
            output_evidence["policy_session_id"] = session_id
            output_evidence["policy_scope"] = output.get("alphaapollo_policy_scope")
        if "batch_timing" in output:
            batch = output["batch_timing"]
            if not isinstance(batch, Mapping) or any(
                type(batch.get(key)) is not int or batch[key] < 1
                for key in ("batch_size", "bucket_size")
            ):
                raise protocol_error(
                    "OpenPI batch_timing must contain positive integer batch_size and bucket_size"
                )
            if batch["batch_size"] > batch["bucket_size"]:
                raise protocol_error("OpenPI batch_size must not exceed bucket_size")
            output_evidence["batching"] = {
                "batch_size": batch["batch_size"],
                "bucket_size": batch["bucket_size"],
            }
        if "alphaapollo_sampling" in output:
            output_evidence["sampling"] = dict(output["alphaapollo_sampling"])
        if adapter_scope is not None:
            adapter_scope.journal.update(
                adapter_scope.parent_id, output=output_evidence, stage="decoded"
            )

    identity = adapter_identity.to_dict()
    inference_evidence = {
        "schema_version": 1,
        "policy": dict(policy_provenance),
        "adapter": identity,
        "input": input_evidence,
        "output": output_evidence,
    }
    action_provenance = {
        "provider": "openpi",
        "model": model_type,
        "adapter": identity,
        # RoboticsEvaluationMethod and VLAActTool currently retain actions but
        # not VLAResult.metadata. Keep the complete immutable inference record
        # on every native action so Direct and Agent trajectories do not lose
        # checkpoint, transform, or input evidence.
        "inference": inference_evidence,
    }
    if adapter_scope is not None:
        action_provenance["inference_execution"] = {
            "execution_id": adapter_scope.journal.execution_id,
            "occurrence_id": adapter_scope.parent_id,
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
        model=model_type,
        metadata=inference_evidence,
    )
