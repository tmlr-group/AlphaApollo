"""Canonical per-call scientific-tool sandbox for Apollo-Bio.

The binding owns every execution choice. A model-authored :class:`ToolRequest`
can supply only validated operation arguments; it cannot select an image,
entrypoint, path, resource limit, output, or device. The runner stages granted
artifacts, executes one fixed operation in a fresh Podman container, validates
the complete result contract, and publishes a receipt-backed evidence artifact.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal

from alphacore.artifacts.schemas import ArtifactRef, require_json_value
from alphacore.execution.sandbox.podman import PodmanBackend
from alphacore.hashing import file_sha256 as _sha256_file
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from alphaapollo.domains.bio.tools.evidence import (
    BioSandboxReceipt,
    EvidenceArtifact,
    EvidenceEnvelope,
    Provenance,
)
from alphaapollo.domains.bio.tools.sandbox_diagnostics import (
    bounded_diagnostic,
    describe_exception,
)
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.tool_execution.sandbox.base import SandboxProfile
from alphaapollo.tool_execution.sandbox.manager import SandboxManager

_SCHEMA_VERSION = 1
_WORKSPACE = PurePosixPath("/workspace")
_CONTAINER_REQUEST = str(_WORKSPACE / "request.json")
_CONTAINER_RESULT = str(_WORKSPACE / "result.json")
_MAX_RESULT_BYTES = 1024 * 1024
_BIO_SOURCE = "apollo-bio"
_EVIDENCE_TYPE = "application/vnd.alphaapollo.bio.evidence+json"
_DIGEST_PIN = re.compile(r"^.+@sha256:([0-9a-f]{64})$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_STRICT_FROZEN = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


def _validated_relative_path(value: str, *, root: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("staging path must be a non-empty string")
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or ".." in path.parts:
        raise ValueError("staging path must be normalized and relative")
    if len(path.parts) < 2 or path.parts[0] != root:
        raise ValueError(f"staging path must live below {root!r}")
    return value


def _container_path(relative_path: str) -> str:
    return str(_WORKSPACE / relative_path)


@dataclass(frozen=True, slots=True)
class StagedInput:
    """One fixed staged input or output declaration.

    ``relative_path`` is relative to ``/workspace``. Inputs live under
    ``inputs/`` and outputs under ``outputs/``; the binding validates the side.
    """

    logical_name: str
    relative_path: str
    media_type: str
    max_bytes: int

    def __post_init__(self) -> None:
        if not isinstance(self.logical_name, str) or not self.logical_name.strip():
            raise ValueError("StagedInput.logical_name must be non-empty")
        if not isinstance(self.media_type, str) or not self.media_type.strip():
            raise ValueError("StagedInput.media_type must be non-empty")
        if isinstance(self.max_bytes, bool) or not isinstance(self.max_bytes, int):
            raise TypeError("StagedInput.max_bytes must be an int")
        if self.max_bytes <= 0:
            raise ValueError("StagedInput.max_bytes must be positive")


@dataclass(frozen=True, slots=True)
class BioSandboxToolBinding:
    """Immutable composition-provided description of one sandboxed operation."""

    tool_id: str
    image: str
    entrypoint: tuple[str, ...]
    inputs: Mapping[str, StagedInput]
    outputs: Mapping[str, StagedInput]
    profile: SandboxProfile
    result_model: type[BaseModel]
    gpus: tuple[str, ...] = ()
    captured: bool = False
    max_result_bytes: int = _MAX_RESULT_BYTES

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_result_bytes, bool)
            or not isinstance(self.max_result_bytes, int)
            or self.max_result_bytes < 1
        ):
            raise ValueError("max_result_bytes must be a positive integer")
        if not isinstance(self.tool_id, str) or not self.tool_id.strip():
            raise ValueError("BioSandboxToolBinding.tool_id must be non-empty")
        if not isinstance(self.image, str) or _DIGEST_PIN.fullmatch(self.image) is None:
            raise ValueError("BioSandboxToolBinding.image must be an OCI sha256 digest reference")
        if not self.entrypoint or any(
            not isinstance(token, str) or not token for token in self.entrypoint
        ):
            raise ValueError("BioSandboxToolBinding.entrypoint must contain non-empty strings")
        allowed_placeholders = {"{request}", "{result}"}
        for token in self.entrypoint:
            if token.startswith("{") and token.endswith("}") and token not in allowed_placeholders:
                raise ValueError(f"unsupported entrypoint placeholder: {token}")
        if not isinstance(self.result_model, type) or not issubclass(self.result_model, BaseModel):
            raise TypeError("BioSandboxToolBinding.result_model must be a Pydantic model")
        if not isinstance(self.profile, SandboxProfile) or self.profile.kind != "podman":
            raise ValueError("BioSandboxToolBinding.profile must target Podman")
        if self.profile.network or self.profile.allow_host_mounts:
            raise ValueError("Bio sandbox profiles must disable network and host mounts")
        if not (
            self.profile.read_only_root
            and self.profile.drop_all_capabilities
            and self.profile.no_new_privileges
            and self.profile.run_as_user
        ):
            raise ValueError(
                "Bio sandbox profiles must enable the complete container hardening set"
            )
        if not isinstance(self.gpus, tuple) or any(
            not isinstance(gpu, str) or not gpu.strip() for gpu in self.gpus
        ):
            raise ValueError("BioSandboxToolBinding.gpus must be a tuple of device selectors")
        if not isinstance(self.captured, bool):
            raise TypeError("BioSandboxToolBinding.captured must be a bool")

        inputs = self._validated_specs(self.inputs, root="inputs")
        outputs = self._validated_specs(self.outputs, root="outputs")
        overlap = {spec.relative_path for spec in inputs.values()}.intersection(
            spec.relative_path for spec in outputs.values()
        )
        if overlap:
            raise ValueError(f"input and output staging paths overlap: {sorted(overlap)!r}")
        object.__setattr__(self, "inputs", MappingProxyType(inputs))
        object.__setattr__(self, "outputs", MappingProxyType(outputs))

    @staticmethod
    def _validated_specs(specs: Mapping[str, StagedInput], *, root: str) -> dict[str, StagedInput]:
        if not isinstance(specs, Mapping):
            raise TypeError(f"{root} declarations must be a mapping")
        validated: dict[str, StagedInput] = {}
        paths: set[str] = set()
        for name, spec in specs.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(spec, StagedInput):
                raise ValueError(f"{root} declarations must map names to StagedInput values")
            if name != spec.logical_name:
                raise ValueError(f"{root} key {name!r} disagrees with logical_name")
            _validated_relative_path(spec.relative_path, root=root)
            if spec.relative_path in paths:
                raise ValueError(f"duplicate {root} staging path {spec.relative_path!r}")
            paths.add(spec.relative_path)
            validated[name] = spec
        return validated


class BioSandboxArtifact(BaseModel):
    model_config = _STRICT_FROZEN

    logical_name: str = Field(min_length=1)
    relative_path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str = Field(min_length=1)


class BioSandboxOutput(BioSandboxArtifact):
    size_bytes: int = Field(ge=0)


class BioSandboxRequest(BaseModel):
    """Strict request written by the trusted host for the fixed entrypoint."""

    model_config = _STRICT_FROZEN

    schema_version: Literal[1] = _SCHEMA_VERSION
    tool_id: str = Field(min_length=1)
    call_id: str = Field(min_length=1)
    inputs: tuple[BioSandboxArtifact, ...]
    arguments: dict[str, Any]


class BioSandboxResult(BaseModel):
    """Strict result written by the fixed container entrypoint."""

    model_config = _STRICT_FROZEN

    schema_version: Literal[1] = _SCHEMA_VERSION
    tool_id: str = Field(min_length=1)
    call_id: str = Field(min_length=1)
    status: Literal["ok"]
    outputs: tuple[BioSandboxOutput, ...]
    data: dict[str, Any]


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class BioToolSandbox:
    """Verify one binding-fixed Podman operation; STATE may lease a run-owned worker."""

    def __init__(
        self,
        binding: BioSandboxToolBinding,
        *,
        artifact_store: ArtifactStore,
        manager: SandboxManager | None = None,
        state_runtime=None,
    ) -> None:
        self._binding = binding
        self._store = artifact_store
        self._manager = manager or SandboxManager()
        self._state_runtime = state_runtime
        if state_runtime is not None:
            state_runtime.validate_binding(binding)

    @property
    def tool_id(self) -> str:
        return self._binding.tool_id

    def _entrypoint(self) -> list[str]:
        return [
            _CONTAINER_REQUEST
            if token == "{request}"
            else _CONTAINER_RESULT
            if token == "{result}"
            else token
            for token in self._binding.entrypoint
        ]

    def _policy_digest(self, profile: SandboxProfile) -> str:
        binding = self._binding
        serialized_profile = asdict(profile)
        # Adding an opt-in Core transport must not invalidate historical receipts.
        # An explicit mode remains authority-bearing and participates in identity.
        if serialized_profile.get("podman_network_mode") is None:
            serialized_profile.pop("podman_network_mode", None)
        payload = {
            "profile": serialized_profile,
            "image": binding.image,
            "entrypoint": binding.entrypoint,
            "inputs": [asdict(spec) for spec in binding.inputs.values()],
            "outputs": [asdict(spec) for spec in binding.outputs.values()],
            "result_schema": binding.result_model.model_json_schema(),
            "captured": binding.captured,
        }
        if binding.max_result_bytes != _MAX_RESULT_BYTES:
            payload["max_result_bytes"] = binding.max_result_bytes
        if self._state_runtime is not None:
            payload["state_runtime"] = {
                "manifest": self._state_runtime.manifest,
                "entrypoint": [
                    "/opt/arc-state/bin/python",
                    "/opt/alphaapollo-bio/state_worker.py",
                    "run",
                ],
                "lifecycle": "run-owned-container",
                "artifact_transfer": "upload-stdio/download-podman-cp",
                "workspace": "cleared-before-and-after-request",
            }
        return _sha256_bytes(_canonical_json(payload))

    def _container_sha256(self, backend: PodmanBackend, path: str) -> str:
        record = backend.exec_argv(["sha256sum", path])
        digest = record.stdout.split(maxsplit=1)[0] if record.exit_code == 0 else ""
        if _SHA256.fullmatch(digest) is None:
            raise ValueError("sandbox artifact digest verification failed")
        return digest

    def _stage_file(self, backend: PodmanBackend, content: bytes, destination: str) -> None:
        with tempfile.TemporaryDirectory(prefix="apollo-bio-stage-") as directory:
            path = Path(directory) / "artifact"
            path.write_bytes(content)
            backend.copy_in(str(path), destination)

    def _request(
        self, request: ToolRequest, input_artifacts: Mapping[str, ArtifactRef]
    ) -> BioSandboxRequest:
        require_json_value(request.arguments, path="$.arguments")
        inputs = tuple(
            BioSandboxArtifact(
                logical_name=name,
                relative_path=self._binding.inputs[name].relative_path,
                sha256=ref.hash,
                media_type=ref.type,
            )
            for name in self._binding.inputs
            for ref in (input_artifacts[name],)
        )
        return BioSandboxRequest(
            tool_id=request.tool_id,
            call_id=request.call_id,
            inputs=inputs,
            arguments=request.arguments,
        )

    def execute(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
        input_artifacts: Mapping[str, ArtifactRef],
    ) -> ToolResponse:
        """Run one operation and return verified artifacts plus a typed receipt."""
        if self._state_runtime is None:
            return self._execute(request=request, context=context, input_artifacts=input_artifacts)
        timeout = context.effective_timeout_s(self._binding.profile.timeout_seconds)
        try:
            with self._state_runtime.lease(timeout) as backend:
                response = self._execute(
                    request=request,
                    context=context,
                    input_artifacts=input_artifacts,
                    leased_backend=backend,
                )
                if response.exit_code != 0:
                    backend.failed = True
                return response
        except Exception as error:
            return self._error(request, "backend_failure", diagnostic=describe_exception(error))

    def _execute(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
        input_artifacts: Mapping[str, ArtifactRef],
        leased_backend=None,
    ) -> ToolResponse:

        if request.tool_id != self._binding.tool_id:
            return self._error(request, "tool_not_allowed", exit_code=2)
        if set(input_artifacts) != set(self._binding.inputs):
            return self._error(request, "invalid_tool_input", exit_code=2)
        for name, ref in input_artifacts.items():
            if (
                not isinstance(ref, ArtifactRef)
                or ref.type != self._binding.inputs[name].media_type
            ):
                return self._error(request, "invalid_tool_input", exit_code=2)

        try:
            sandbox_request = self._request(request, input_artifacts)
        except (TypeError, ValueError, ValidationError):
            return self._error(request, "invalid_tool_input", exit_code=2)

        started = time.monotonic()
        timeout = context.effective_timeout_s(self._binding.profile.timeout_seconds)
        profile = self._binding.profile.with_overrides(
            image=self._binding.image,
            gpus=self._binding.gpus,
            timeout_seconds=timeout,
        )
        policy_digest = self._policy_digest(profile)
        backend: PodmanBackend | None = None
        response: ToolResponse
        cleanup_failed = False
        cleanup_error: str | None = None
        try:
            backend = leased_backend or self._manager.acquire(kind="podman", profile=profile)
            image_digest = backend.image_digest
            expected_digest = _DIGEST_PIN.fullmatch(self._binding.image).group(1)  # type: ignore[union-attr]
            if image_digest != f"sha256:{expected_digest}":
                raise ValueError("running image digest does not match the binding")

            parents = sorted(
                {
                    str(PurePosixPath(_container_path(spec.relative_path)).parent)
                    for spec in (*self._binding.inputs.values(), *self._binding.outputs.values())
                }
                | {str(PurePosixPath(_CONTAINER_RESULT).parent)}
            )
            mkdir = backend.exec_argv(["mkdir", "-p", *parents])
            if mkdir.exit_code != 0:
                raise RuntimeError("sandbox workspace initialization failed")

            request_bytes = sandbox_request.model_dump_json().encode()
            request_digest = _sha256_bytes(request_bytes)
            self._stage_file(backend, request_bytes, _CONTAINER_REQUEST)
            if self._container_sha256(backend, _CONTAINER_REQUEST) != request_digest:
                raise ValueError("sandbox request changed while staging")

            for name in self._binding.inputs:
                ref = input_artifacts[name]
                spec = self._binding.inputs[name]
                content = self._store.get(ref)
                if len(content) > spec.max_bytes or _sha256_bytes(content) != ref.hash:
                    raise ValueError("input artifact failed size or digest validation")
                destination = _container_path(spec.relative_path)
                self._stage_file(backend, content, destination)
                if self._container_sha256(backend, destination) != ref.hash:
                    raise ValueError("input artifact changed while staging")

            command = (
                self._entrypoint()
                if self._state_runtime is None
                else ["/opt/arc-state/bin/python", "/opt/alphaapollo-bio/state_worker.py", "run"]
            )
            record = backend.exec_argv(command)
            if record.exit_code != 0:
                code = "backend_timeout" if record.exit_code == 124 else "backend_failure"
                response = self._error(
                    request,
                    code,
                    exit_code=record.exit_code or 1,
                    diagnostic=bounded_diagnostic(record.stderr, exec_stream=True),
                )
            else:
                response = self._publish_success(
                    backend=backend,
                    request=request,
                    context=context,
                    input_artifacts=input_artifacts,
                    request_digest=request_digest,
                    policy_digest=policy_digest,
                    image_digest=image_digest,
                    duration_ms=round((time.monotonic() - started) * 1000),
                )
        except (TypeError, ValueError, ValidationError, json.JSONDecodeError):
            response = self._error(request, "invalid_tool_output", exit_code=2)
        except Exception as error:
            response = self._error(request, "backend_failure", diagnostic=describe_exception(error))
        finally:
            if backend is not None:
                try:
                    backend.release()
                except Exception as error:
                    cleanup_failed = True
                    cleanup_error = describe_exception(error)
        if cleanup_failed and response.exit_code == 0:
            return self._error(request, "backend_failure", diagnostic=cleanup_error)
        return response

    def _publish_success(
        self,
        *,
        backend: PodmanBackend,
        request: ToolRequest,
        context: ExecutionContext,
        input_artifacts: Mapping[str, ArtifactRef],
        request_digest: str,
        policy_digest: str,
        image_digest: str,
        duration_ms: int,
    ) -> ToolResponse:
        with tempfile.TemporaryDirectory(prefix="apollo-bio-output-") as directory:
            result_path = Path(directory) / "result.json"
            backend.copy_out(_CONTAINER_RESULT, str(result_path))
            if (
                not result_path.is_file()
                or result_path.is_symlink()
                or result_path.stat().st_size > self._binding.max_result_bytes
            ):
                raise ValueError("sandbox result is missing or oversized")
            result = BioSandboxResult.model_validate_json(result_path.read_bytes())
            if result.tool_id != request.tool_id or result.call_id != request.call_id:
                raise ValueError("sandbox result identity does not match the request")
            require_json_value(result.data, path="$.data")
            # Validate through JSON so strict tuple fields accept JSON arrays while still
            # rejecting Python-side coercions the container could never have encoded.
            data = self._binding.result_model.model_validate_json(
                _canonical_json(result.data)
            ).model_dump(mode="json")

            declared = self._binding.outputs
            output_rows = {row.logical_name: row for row in result.outputs}
            if len(output_rows) != len(result.outputs) or set(output_rows) != set(declared):
                raise ValueError("sandbox result outputs do not match the binding")

            staged: list[tuple[StagedInput, Path, BioSandboxOutput]] = []
            for name, spec in declared.items():
                row = output_rows[name]
                if (
                    row.relative_path != spec.relative_path
                    or row.media_type != spec.media_type
                    or row.size_bytes > spec.max_bytes
                ):
                    raise ValueError("sandbox output declaration does not match the binding")
                container_path = _container_path(spec.relative_path)
                if self._container_sha256(backend, container_path) != row.sha256:
                    raise ValueError("sandbox output digest does not match inside the container")
                host_path = Path(directory) / f"output-{len(staged)}"
                backend.copy_out(container_path, str(host_path))
                if host_path.is_symlink() or not host_path.is_file():
                    raise ValueError("sandbox output is not a regular file")
                if (
                    host_path.stat().st_size != row.size_bytes
                    or _sha256_file(host_path) != row.sha256
                ):
                    raise ValueError("sandbox output changed while copying to the host")
                staged.append((spec, host_path, row))

            artifact_refs: list[ArtifactRef] = []
            evidence_artifacts: list[EvidenceArtifact] = []
            for spec, host_path, _ in staged:
                artifact = self._store.put_file(
                    host_path,
                    type_=spec.media_type,
                    created_by=f"{_BIO_SOURCE}:{request.tool_id}",
                )
                ref = self._store.ref(artifact)
                artifact_refs.append(ref)
                evidence_artifacts.append(
                    EvidenceArtifact(artifact_id=ref.id, kind=spec.logical_name, usable_by=())
                )

        canonical_output = {
            "data": data,
            "outputs": [row.model_dump(mode="json") for row in result.outputs],
        }
        output_digest = _sha256_bytes(_canonical_json(canonical_output))
        receipt = BioSandboxReceipt(
            image_digest=image_digest,
            policy_digest=f"sha256:{policy_digest}",
            request_digest=f"sha256:{request_digest}",
            output_digest=f"sha256:{output_digest}",
            exit_code=0,
            timed_out=False,
            duration_ms=duration_ms,
        )
        envelope = EvidenceEnvelope(
            kind=f"{request.tool_id}_evidence",
            revision="apollo-bio-sandbox-v1",
            provenance=Provenance(
                source=_BIO_SOURCE,
                tool_id=request.tool_id,
                call_id=request.call_id,
                session_id=context.session_id,
                branch_id=context.branch_id,
                input_artifact_ids=tuple(input_artifacts[name].id for name in self._binding.inputs),
                backend_digest=image_digest,
                backend_revision=(
                    self._state_runtime.manifest_digest if self._state_runtime is not None else None
                ),
                captured=self._binding.captured,
            ),
            sandbox_receipt=receipt,
            artifacts=tuple(evidence_artifacts),
            data=data,
        )
        envelope_artifact = self._store.put(
            _canonical_json(envelope.model_dump(mode="json")),
            type_=_EVIDENCE_TYPE,
            created_by=f"{_BIO_SOURCE}:{request.tool_id}",
        )
        envelope_ref = self._store.ref(envelope_artifact)
        stdout = _canonical_json(
            {
                "result": data,
                "artifacts": [row.model_dump(mode="json") for row in evidence_artifacts],
                "sandbox_receipt": receipt.model_dump(mode="json"),
                "evidence_artifact_id": envelope_ref.id,
            }
        ).decode()
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stdout=stdout,
            artifacts=(envelope_ref, *artifact_refs),
        )

    @staticmethod
    def _error(
        request: ToolRequest, code: str, *, exit_code: int = 1, diagnostic: str | None = None
    ) -> ToolResponse:
        """A typed failure; a diagnostic is bounded and redacted before it is attached."""

        error: dict[str, Any] = {"code": code}
        diagnostic = bounded_diagnostic(diagnostic)
        if diagnostic:
            error["details"] = {"diagnostic": diagnostic}
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stderr=json.dumps({"error": error}, separators=(",", ":")),
            exit_code=exit_code,
        )
