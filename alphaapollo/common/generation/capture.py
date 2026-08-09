"""Safe, configurable capture of inference and rollout data."""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import sys
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.generation.types import GenerationRequest, GenerationResponse
from alphaapollo.schema import (
    ArrayArtifact,
    ArtifactRef,
    CaptureDisposition,
    CapturePolicy,
    CapturePreset,
    CaptureStatus,
    InferenceCaptureRecord,
)

_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "auth_token",
        "access_token",
        "bearer_token",
        "client_secret",
        "credential",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "session_key",
        "token",
        "aws_secret_access_key",
    }
)
_REDACTED_SECRET = "[REDACTED]"


class CaptureError(RuntimeError):
    """Base error for durable inference capture."""


class CaptureCompletenessError(CaptureError):
    """Raised when a training capture is missing a required rollout field."""


class UnsafeCaptureValue(CaptureError):
    """Raised when a value cannot be represented without executable serialization."""


class SecretCaptureValue(UnsafeCaptureValue):
    """Raised when a nested value looks like a credential or secret."""


class RolloutExecutionError(CaptureError):
    """A rollout stage failed after its durable input manifest was stored."""

    def __init__(self, input_capture: StoredInferenceCapture, *, stage: str = "rollout") -> None:
        super().__init__(f"{stage} failed after input capture; inspect input_capture.manifest_ref")
        self.input_capture = input_capture
        self.stage = stage


class RolloutAlignmentError(CaptureCompletenessError):
    """Output was stored, but its rows could not be aligned to input rows."""

    def __init__(
        self,
        message: str,
        input_capture: StoredInferenceCapture,
        output_capture: StoredInferenceCapture,
    ) -> None:
        super().__init__(message)
        self.input_capture = input_capture
        self.output_capture = output_capture


@dataclass(frozen=True)
class InferenceCaptureInput:
    """All fields visible at a generation/rollout boundary."""

    model: str
    request: GenerationRequest | Mapping[str, Any] | None = None
    response: GenerationResponse | Mapping[str, Any] | None = None
    input_tensor_batch: Mapping[str, Any] = field(default_factory=dict)
    input_non_tensor_batch: Mapping[str, Any] = field(default_factory=dict)
    input_meta_info: Mapping[str, Any] = field(default_factory=dict)
    tensor_batch: Mapping[str, Any] = field(default_factory=dict)
    non_tensor_batch: Mapping[str, Any] = field(default_factory=dict)
    meta_info: Mapping[str, Any] = field(default_factory=dict)
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)
    raw_backend: Mapping[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    request_id: str | None = None


@dataclass(frozen=True, init=False)
class StoredInferenceCapture:
    """A hash-bound snapshot and the durable artifact containing its manifest.

    ``record`` returns a fresh deep model on every access. Mutating a returned
    model therefore cannot make this stored capture disagree with its manifest.
    """

    _record_json: bytes
    _manifest_ref_json: bytes

    def __init__(self, record: InferenceCaptureRecord, manifest_ref: ArtifactRef) -> None:
        content = _canonical_json(record.model_dump(mode="json"))
        digest = hashlib.sha256(content).hexdigest()
        if manifest_ref.hash != digest:
            raise CaptureError("stored capture record does not match its manifest hash")
        object.__setattr__(self, "_record_json", content)
        object.__setattr__(
            self,
            "_manifest_ref_json",
            _canonical_json(manifest_ref.model_dump(mode="json")),
        )

    @property
    def record(self) -> InferenceCaptureRecord:
        return InferenceCaptureRecord.model_validate_json(self._record_json)

    @property
    def manifest_ref(self) -> ArtifactRef:
        return ArtifactRef.model_validate_json(self._manifest_ref_json)


class InferenceRecorder:
    """Write immutable inference fields to a content-addressed ArtifactStore."""

    def __init__(self, artifact_store: ArtifactStore, policy: CapturePolicy | None = None) -> None:
        self._artifacts = artifact_store
        self._policy = policy or CapturePolicy()

    @property
    def policy(self) -> CapturePolicy:
        return self._policy

    def capture(self, source: InferenceCaptureInput) -> InferenceCaptureRecord:
        if not source.model.strip():
            raise ValueError("model must be non-empty")

        tensors = dict(source.tensor_batch)
        non_tensors = dict(source.non_tensor_batch)
        input_tensors = dict(source.input_tensor_batch)
        input_non_tensors = dict(source.input_non_tensor_batch)
        missing = sorted(self._policy.required_tensor_fields.difference(tensors))
        if self._policy.preset in {CapturePreset.TRAINING, CapturePreset.FULL} and missing:
            raise CaptureCompletenessError(
                "training capture missing required tensor fields: " + ", ".join(missing)
            )

        input_batch_size = _validate_batch_size(input_tensors, input_non_tensors)
        batch_size = _validate_batch_size(tensors, non_tensors)
        dispositions: list[CaptureDisposition] = []
        captured_tensors: dict[str, ArrayArtifact] = {}
        captured_non_tensors: dict[str, ArrayArtifact] = {}
        captured_input_tensors: dict[str, ArrayArtifact] = {}
        captured_input_non_tensors: dict[str, ArrayArtifact] = {}
        captured_input_meta: dict[str, Any] = {}
        captured_meta: dict[str, Any] = {}
        captured_backend: dict[str, Any] = {}
        captured_raw: dict[str, Any] = {}

        request_value = _semantic_request(source.request)
        response_value = _semantic_response(source.response)
        request_value = self._capture_inline("semantic.request", request_value, dispositions)
        response_value = self._capture_inline("semantic.response", response_value, dispositions)

        self._capture_arrays(
            "input_tensor",
            input_tensors,
            captured_input_tensors,
            dispositions,
            tensor=True,
        )
        self._capture_arrays(
            "input_non_tensor",
            input_non_tensors,
            captured_input_non_tensors,
            dispositions,
            tensor=False,
        )

        for key, value in tensors.items():
            path = f"tensor.{key}"
            if not self._selected(path):
                dispositions.append(_disposition(path, CaptureStatus.OMITTED, "policy_omitted"))
                continue
            try:
                captured_tensors[key] = self._store_array(value, path, tensor=True)
                dispositions.append(_disposition(path, CaptureStatus.CAPTURED, "artifact_written"))
            except (TypeError, ValueError, UnsafeCaptureValue) as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "unsafe_encoding", str(exc))
                )

        if self._policy.preset in {CapturePreset.TRAINING, CapturePreset.FULL}:
            uncaptured = sorted(self._policy.required_tensor_fields.difference(captured_tensors))
            if uncaptured:
                raise CaptureCompletenessError(
                    "training capture did not persist required tensor fields: "
                    + ", ".join(uncaptured)
                )

        for key, value in non_tensors.items():
            path = f"non_tensor.{key}"
            if not self._selected(path):
                dispositions.append(_disposition(path, CaptureStatus.OMITTED, "policy_omitted"))
                continue
            try:
                captured_non_tensors[key] = self._store_array(value, path, tensor=False)
                dispositions.append(_disposition(path, CaptureStatus.CAPTURED, "artifact_written"))
            except (TypeError, ValueError, UnsafeCaptureValue) as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "unsafe_encoding", str(exc))
                )

        self._capture_mapping("meta", source.meta_info, captured_meta, dispositions)
        self._capture_mapping(
            "input_meta", source.input_meta_info, captured_input_meta, dispositions
        )
        response_backend = (
            dict(source.response.backend_metadata)
            if isinstance(source.response, GenerationResponse)
            else {}
        )
        # Explicit capture metadata may enrich or override the transport's
        # normalized response metadata, but the transport metadata is never
        # silently discarded merely because the caller passed a typed response.
        response_backend.update(source.backend_metadata)
        self._capture_mapping("backend", response_backend, captured_backend, dispositions)
        self._capture_raw(source.raw_backend, captured_raw, dispositions)

        return InferenceCaptureRecord(
            record_id=str(uuid.uuid4()),
            created_at=datetime.now(timezone.utc),
            session_id=source.session_id,
            request_id=source.request_id,
            model=source.model,
            request=request_value,
            response=response_value,
            input_batch_size=input_batch_size,
            input_tensor_batch=captured_input_tensors,
            input_non_tensor_batch=captured_input_non_tensors,
            input_meta_info=captured_input_meta,
            batch_size=batch_size,
            tensor_batch=captured_tensors,
            non_tensor_batch=captured_non_tensors,
            meta_info=captured_meta,
            backend_metadata=captured_backend,
            raw_backend=captured_raw,
            dispositions=dispositions,
        )

    def capture_and_store(self, source: InferenceCaptureInput) -> StoredInferenceCapture:
        record = self.capture(source)
        return StoredInferenceCapture(
            record=record,
            manifest_ref=self.store_record(record),
        )

    def store_record(self, record: InferenceCaptureRecord) -> ArtifactRef:
        content = _canonical_json(record.model_dump(mode="json"))
        artifact = self._artifacts.put(
            content,
            type_="application/vnd.alphaapollo.inference-capture+json",
            created_by="common.generation.capture",
        )
        return self._artifacts.ref(artifact)

    def load_record(self, ref: ArtifactRef) -> InferenceCaptureRecord:
        content = self._artifacts.get(ref)
        try:
            value = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CaptureError("invalid inference capture manifest") from exc
        return InferenceCaptureRecord.model_validate(value)

    def capture_dataproto(
        self,
        data: Any,
        *,
        model: str,
        request: GenerationRequest | Mapping[str, Any] | None = None,
        response: GenerationResponse | Mapping[str, Any] | None = None,
        raw_backend: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> InferenceCaptureRecord:
        """Capture a v2/verl-compatible DataProto without importing verl."""

        batch = getattr(data, "batch", None)
        tensor_batch = {} if batch is None else {str(key): value for key, value in batch.items()}
        return self.capture(
            InferenceCaptureInput(
                model=model,
                request=request,
                response=response,
                tensor_batch=tensor_batch,
                non_tensor_batch=getattr(data, "non_tensor_batch", {}) or {},
                meta_info=getattr(data, "meta_info", {}) or {},
                raw_backend=raw_backend or {},
                session_id=session_id,
                request_id=request_id,
            )
        )

    def capture_dataproto_and_store(
        self,
        data: Any,
        *,
        model: str,
        request: GenerationRequest | Mapping[str, Any] | None = None,
        response: GenerationResponse | Mapping[str, Any] | None = None,
        raw_backend: Mapping[str, Any] | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> StoredInferenceCapture:
        record = self.capture_dataproto(
            data,
            model=model,
            request=request,
            response=response,
            raw_backend=raw_backend,
            session_id=session_id,
            request_id=request_id,
        )
        return StoredInferenceCapture(
            record=record,
            manifest_ref=self.store_record(record),
        )

    def run_rollout_and_capture(
        self,
        rollout: Callable[[Any], Any],
        prompts: Any,
        *,
        model: str,
        request: GenerationRequest | Mapping[str, Any] | None = None,
        response_factory: Callable[[Any], GenerationResponse | Mapping[str, Any] | None]
        | None = None,
        raw_factory: Callable[[Any], Mapping[str, Any]] | None = None,
        sample_mapping_factory: Callable[[Any, Any], Any] | None = None,
        session_id: str | None = None,
        request_id: str | None = None,
    ) -> tuple[Any, StoredInferenceCapture]:
        """Run a rollout while preserving its input before backend mutation."""

        input_batch = getattr(prompts, "batch", None)
        input_policy = self._policy.model_copy(update={"required_tensor_fields": set()})
        input_recorder = InferenceRecorder(self._artifacts, input_policy)
        input_record = input_recorder.capture(
            InferenceCaptureInput(
                model=model,
                request=request,
                input_tensor_batch=(
                    {}
                    if input_batch is None
                    else {str(key): value for key, value in input_batch.items()}
                ),
                input_non_tensor_batch=getattr(prompts, "non_tensor_batch", {}) or {},
                input_meta_info=getattr(prompts, "meta_info", {}) or {},
                session_id=session_id,
                request_id=request_id,
            )
        )

        input_capture = StoredInferenceCapture(
            record=input_record,
            manifest_ref=self.store_record(input_record),
        )
        try:
            outputs = rollout(prompts)
        except Exception as exc:
            raise RolloutExecutionError(input_capture, stage="rollout") from exc
        output_batch = getattr(outputs, "batch", None)
        try:
            response = response_factory(outputs) if response_factory else None
            raw_backend = raw_factory(outputs) if raw_factory else {}
            output_record = self.capture(
                InferenceCaptureInput(
                    model=model,
                    request=request,
                    response=response,
                    tensor_batch=(
                        {}
                        if output_batch is None
                        else {str(key): value for key, value in output_batch.items()}
                    ),
                    non_tensor_batch=getattr(outputs, "non_tensor_batch", {}) or {},
                    meta_info=getattr(outputs, "meta_info", {}) or {},
                    raw_backend=raw_backend,
                    session_id=session_id,
                    request_id=request_id,
                )
            )
            output_capture = StoredInferenceCapture(
                record=output_record,
                manifest_ref=self.store_record(output_record),
            )
        except Exception as exc:
            raise RolloutExecutionError(input_capture, stage="output_capture") from exc
        if output_record.batch_size is None or input_record.input_batch_size is None:
            raise RolloutAlignmentError(
                "rollout capture requires both input and output batch dimensions",
                input_capture,
                output_capture,
            )
        if sample_mapping_factory is None:
            if output_record.batch_size != input_record.input_batch_size:
                raise RolloutAlignmentError(
                    "output batch differs from input batch; provide sample_mapping_factory",
                    input_capture,
                    output_capture,
                )
            mapping = np.arange(output_record.batch_size, dtype=np.int64)
        else:
            try:
                raw_mapping = np.asarray(sample_mapping_factory(prompts, outputs))
            except Exception as exc:
                raise RolloutAlignmentError(
                    "sample_mapping_factory failed",
                    input_capture,
                    output_capture,
                ) from exc
            if not np.issubdtype(raw_mapping.dtype, np.integer) or np.issubdtype(
                raw_mapping.dtype, np.bool_
            ):
                raise RolloutAlignmentError(
                    "sample mapping values must be strict integers",
                    input_capture,
                    output_capture,
                )
            mapping = raw_mapping.astype(np.int64, copy=False)
        if mapping.shape != (output_record.batch_size,):
            raise RolloutAlignmentError(
                "sample mapping must contain exactly one input index per output row",
                input_capture,
                output_capture,
            )
        if np.any(mapping < 0) or np.any(mapping >= input_record.input_batch_size):
            raise RolloutAlignmentError(
                "sample mapping contains an invalid input row",
                input_capture,
                output_capture,
            )
        mapping_spec = self._store_array(mapping, "alignment.output_to_input", tensor=False)
        input_dispositions = [
            item
            for item in input_record.dispositions
            if item.field.startswith(("input_tensor.", "input_non_tensor.", "input_meta."))
        ]
        record = output_record.model_copy(
            update={
                "record_id": str(uuid.uuid4()),
                "input_batch_size": input_record.input_batch_size,
                "input_tensor_batch": input_record.input_tensor_batch,
                "input_non_tensor_batch": input_record.input_non_tensor_batch,
                "input_meta_info": input_record.input_meta_info,
                "input_manifest_ref": input_capture.manifest_ref,
                "output_manifest_ref": output_capture.manifest_ref,
                "output_to_input": mapping_spec,
                "dispositions": input_dispositions
                + output_record.dispositions
                + [
                    _disposition(
                        "alignment.output_to_input",
                        CaptureStatus.CAPTURED,
                        "artifact_written",
                    )
                ],
            }
        )
        record = InferenceCaptureRecord.model_validate(record.model_dump())
        try:
            final_capture = StoredInferenceCapture(
                record=record,
                manifest_ref=self.store_record(record),
            )
        except Exception as exc:
            raise RolloutAlignmentError(
                "final aligned capture could not be stored",
                input_capture,
                output_capture,
            ) from exc
        return outputs, final_capture

    def _selected(self, path: str) -> bool:
        if _matches(path, self._policy.exclude_fields):
            return False
        if path.startswith("raw.") and not self._policy.capture_raw_backend:
            return False
        base = {
            CapturePreset.NONE: (),
            CapturePreset.SEMANTIC: ("semantic.", "backend."),
            CapturePreset.TRAINING: (
                "semantic.",
                "input_tensor.",
                "input_non_tensor.",
                "input_meta.",
                "tensor.",
                "non_tensor.",
                "meta.",
                "backend.",
            ),
            CapturePreset.FULL: (
                "semantic.",
                "input_tensor.",
                "input_non_tensor.",
                "input_meta.",
                "tensor.",
                "non_tensor.",
                "meta.",
                "backend.",
                "raw.",
            ),
        }[self._policy.preset]
        if path.startswith(base):
            return True
        return _matches(path, self._policy.include_fields)

    def _capture_inline(
        self,
        path: str,
        value: dict[str, Any] | None,
        dispositions: list[CaptureDisposition],
    ) -> dict[str, Any] | None:
        if value is None:
            dispositions.append(_disposition(path, CaptureStatus.UNAVAILABLE, "not_produced"))
            return None
        if not self._selected(path):
            dispositions.append(_disposition(path, CaptureStatus.OMITTED, "policy_omitted"))
            return None
        try:
            safe = _json_safe_with_redaction(value, path, dispositions)
        except UnsafeCaptureValue as exc:
            dispositions.append(
                _disposition(path, CaptureStatus.REJECTED, "unsafe_encoding", str(exc))
            )
            return None
        dispositions.append(_disposition(path, CaptureStatus.CAPTURED, "inline_json"))
        return safe

    def _capture_mapping(
        self,
        namespace: str,
        source: Mapping[str, Any],
        destination: dict[str, Any],
        dispositions: list[CaptureDisposition],
    ) -> None:
        for key, value in source.items():
            path = f"{namespace}.{key}"
            if _looks_secret(key):
                dispositions.append(_disposition(path, CaptureStatus.REJECTED, "secret_field"))
                continue
            if not self._selected(path):
                dispositions.append(_disposition(path, CaptureStatus.OMITTED, "policy_omitted"))
                continue
            try:
                destination[str(key)] = _json_safe(value)
                dispositions.append(_disposition(path, CaptureStatus.CAPTURED, "inline_json"))
            except SecretCaptureValue as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "secret_field", str(exc))
                )
            except UnsafeCaptureValue as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "unsafe_encoding", str(exc))
                )

    def _capture_arrays(
        self,
        namespace: str,
        source: Mapping[str, Any],
        destination: dict[str, ArrayArtifact],
        dispositions: list[CaptureDisposition],
        *,
        tensor: bool,
    ) -> None:
        for key, value in source.items():
            path = f"{namespace}.{key}"
            if not self._selected(path):
                dispositions.append(_disposition(path, CaptureStatus.OMITTED, "policy_omitted"))
                continue
            try:
                destination[str(key)] = self._store_array(value, path, tensor=tensor)
                dispositions.append(_disposition(path, CaptureStatus.CAPTURED, "artifact_written"))
            except (TypeError, ValueError, UnsafeCaptureValue) as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "unsafe_encoding", str(exc))
                )

    def _capture_raw(
        self,
        source: Mapping[str, Any],
        destination: dict[str, Any],
        dispositions: list[CaptureDisposition],
    ) -> None:
        for key, value in source.items():
            path = f"raw.{key}"
            if _looks_secret(key):
                dispositions.append(_disposition(path, CaptureStatus.REJECTED, "secret_field"))
                continue
            if not self._policy.capture_raw_backend:
                dispositions.append(
                    _disposition(path, CaptureStatus.OMITTED, "raw_capture_disabled")
                )
                continue
            if key not in self._policy.raw_backend_allowlist:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "raw_field_not_allowlisted")
                )
                continue
            if not self._selected(path):
                dispositions.append(_disposition(path, CaptureStatus.OMITTED, "policy_omitted"))
                continue
            try:
                safe = _json_safe(value)
                encoded = _canonical_json(safe)
                if len(encoded) > self._policy.max_raw_field_bytes:
                    raise UnsafeCaptureValue("raw field exceeds configured byte limit")
                destination[str(key)] = safe
                dispositions.append(_disposition(path, CaptureStatus.CAPTURED, "inline_json"))
            except SecretCaptureValue as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "secret_field", str(exc))
                )
            except UnsafeCaptureValue as exc:
                dispositions.append(
                    _disposition(path, CaptureStatus.REJECTED, "unsafe_encoding", str(exc))
                )

    def _store_array(self, value: Any, path: str, *, tensor: bool) -> ArrayArtifact:
        torch_value = _as_torch_tensor(value) if tensor else None
        if torch_value is not None:
            cpu = torch_value.detach().cpu().contiguous()
            raw = cpu.view(dtype=_torch_uint8()).numpy().tobytes()
            artifact = self._artifacts.put(
                raw,
                type_="application/x-alphaapollo-tensor",
                created_by="common.generation.capture",
            )
            return ArrayArtifact(
                artifact=self._artifacts.ref(artifact),
                encoding="torch-raw",
                dtype=str(cpu.dtype).removeprefix("torch."),
                shape=list(cpu.shape),
                device=str(torch_value.device),
                byte_order=sys.byteorder,
            )

        array = np.asarray(value)
        if array.ndim == 0:
            raise ValueError(f"{path} must have a batch dimension")
        if tensor and array.dtype.hasobject:
            raise UnsafeCaptureValue(f"{path} object arrays cannot be tensor fields")
        if array.dtype.hasobject:
            safe = _json_safe(array.tolist())
            content = _canonical_json(safe)
            encoding = "json-array"
        else:
            buffer = io.BytesIO()
            np.save(buffer, array, allow_pickle=False)
            content = buffer.getvalue()
            encoding = "numpy-npy"
        artifact = self._artifacts.put(
            content,
            type_="application/x-alphaapollo-array",
            created_by="common.generation.capture",
        )
        return ArrayArtifact(
            artifact=self._artifacts.ref(artifact),
            encoding=encoding,
            dtype=str(array.dtype),
            shape=list(array.shape),
            device=None,
            byte_order=sys.byteorder,
        )


def _semantic_request(value: GenerationRequest | Mapping[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, GenerationRequest):
        return {
            "model": value.model,
            "messages": list(value.messages),
            "sampling": {
                "temperature": value.sampling.temperature,
                "max_tokens": value.sampling.max_tokens,
                "n": value.sampling.n,
            },
            # The tool surface offered to the model is part of what produced the
            # response, so an audit that omitted it could not explain a tool call.
            "tools": [dict(tool) for tool in value.tools],
            "tool_choice": value.tool_choice,
            "provider_options": dict(value.provider_options),
            "context": (
                None
                if value.context is None
                else {
                    "capabilities": list(value.context.capabilities),
                    "priority": value.context.priority,
                    "routing_key": value.context.routing_key,
                    "task_id": value.context.task_id,
                }
            ),
        }
    return dict(value)


def _semantic_response(
    value: GenerationResponse | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, GenerationResponse):
        return {
            "candidates": [
                {
                    "content": candidate.content,
                    "reasoning_content": candidate.reasoning_content,
                    "finish_reason": candidate.finish_reason,
                    "tool_calls": [call.to_openai_tool_call() for call in candidate.tool_calls],
                }
                for candidate in value.candidates
            ],
            "usage": dict(value.usage),
        }
    return dict(value)


def _validate_batch_size(tensors: Mapping[str, Any], non_tensors: Mapping[str, Any]) -> int | None:
    observed: dict[str, int] = {}
    for namespace, values in (("tensor", tensors), ("non_tensor", non_tensors)):
        for key, value in values.items():
            shape = getattr(value, "shape", None)
            if shape is None:
                shape = np.asarray(value).shape
            if not shape:
                raise ValueError(f"{namespace}.{key} must have a batch dimension")
            observed[f"{namespace}.{key}"] = int(shape[0])
    sizes = set(observed.values())
    if len(sizes) > 1:
        detail = ", ".join(f"{key}={size}" for key, size in sorted(observed.items()))
        raise CaptureCompletenessError(f"inconsistent batch sizes: {detail}")
    return next(iter(sizes), None)


def _json_safe(value: Any, path: str = "$") -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsafeCaptureValue(f"{path} contains a non-finite float")
        return value
    if isinstance(value, np.generic):
        return _json_safe(value.item(), path)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), path)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise UnsafeCaptureValue(f"{path} contains a non-string mapping key")
            if _looks_secret(key):
                raise SecretCaptureValue(f"{path}.{key} looks like a secret")
            result[key] = _json_safe(child, f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(child, f"{path}[{index}]") for index, child in enumerate(value)]
    raise UnsafeCaptureValue(f"{path} has unsupported type {type(value).__name__}")


def _json_safe_with_redaction(
    value: Any,
    path: str,
    dispositions: list[CaptureDisposition],
) -> Any:
    """Return exact JSON while redacting only credential-bearing mapping entries."""

    if isinstance(value, np.generic):
        return _json_safe_with_redaction(value.item(), path, dispositions)
    if isinstance(value, np.ndarray):
        return _json_safe_with_redaction(value.tolist(), path, dispositions)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise UnsafeCaptureValue(f"{path} contains a non-string mapping key")
            child_path = f"{path}.{key}"
            if _looks_secret(key):
                result[key] = _REDACTED_SECRET
                dispositions.append(
                    _disposition(child_path, CaptureStatus.REJECTED, "secret_field")
                )
                continue
            result[key] = _json_safe_with_redaction(child, child_path, dispositions)
        return result
    if isinstance(value, (list, tuple)):
        return [
            _json_safe_with_redaction(child, f"{path}[{index}]", dispositions)
            for index, child in enumerate(value)
        ]
    return _json_safe(value, path)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _looks_secret(key: Any) -> bool:
    lowered = re.sub(r"[^a-z0-9]+", "_", str(key).casefold()).strip("_")
    compact = lowered.replace("_", "")
    compact_secrets = {item.replace("_", "") for item in _SECRET_KEYS}
    return (
        lowered in _SECRET_KEYS
        or compact in compact_secrets
        or lowered.endswith("_api_key")
        or lowered.endswith("_password")
    )


def _matches(path: str, patterns: frozenset[str]) -> bool:
    return path in patterns or any(
        pattern.endswith(".*") and path.startswith(pattern[:-1]) for pattern in patterns
    )


def _disposition(
    field: str,
    status: CaptureStatus,
    reason: str,
    detail: str | None = None,
) -> CaptureDisposition:
    return CaptureDisposition(field=field, status=status, reason_code=reason, detail=detail)


def _as_torch_tensor(value: Any) -> Any | None:
    module = type(value).__module__.split(".", 1)[0]
    return value if module == "torch" and hasattr(value, "detach") else None


def _torch_uint8() -> Any:
    import torch

    return torch.uint8


__all__ = [
    "CaptureCompletenessError",
    "CaptureError",
    "InferenceCaptureInput",
    "InferenceRecorder",
    "RolloutAlignmentError",
    "RolloutExecutionError",
    "StoredInferenceCapture",
    "UnsafeCaptureValue",
]
