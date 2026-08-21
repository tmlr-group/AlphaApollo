"""Canonical per-call scientific-tool sandbox for Apollo-Bio.

One ``BioToolSandbox`` executes exactly one composition-bound operation per
rootless-Podman container call. The model supplies only a validated
``ToolRequest``; trusted composition supplies the image, argv entrypoint, profile,
artifact grants, fixed logical input/output names, and result model.

This generalises the STATE-only ``run_state_sandbox_inference``: the same
digest-checked staging, argv execution, output verification, and receipt
publication, driven by a per-tool ``BioSandboxToolBinding``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest, ToolResponse
from alphaapollo.common.execution.sandbox.base import SandboxProfile
from alphaapollo.common.execution.sandbox.manager import SandboxManager
from alphaapollo.common.execution.sandbox.podman import PodmanBackend
from alphaapollo.common.execution.tools.bio.evidence import (
    BioSandboxReceipt,
    EvidenceEnvelope,
    Provenance,
)

_REQUEST_SCHEMA_VERSION = 1
_CONTAINER_REQUEST = "/workspace/request.json"
_BIO_SOURCE = "apollo-bio"
_EVIDENCE_TYPE = "application/vnd.alphaapollo.bio.evidence+json"


@dataclass(frozen=True, slots=True)
class StagedInput:
    """One declared input or output file staged at a fixed container path."""

    logical_name: str
    relative_path: str
    media_type: str
    max_bytes: int

    def __post_init__(self) -> None:
        if not self.logical_name.strip():
            raise ValueError("StagedInput.logical_name must be non-empty")
        if not self.relative_path.startswith("/") or self.relative_path == "/":
            raise ValueError("StagedInput.relative_path must be an absolute path, not '/'")
        if "/../" in self.relative_path or self.relative_path.endswith("/.."):
            raise ValueError("StagedInput.relative_path must not traverse a parent")
        if not self.media_type.strip():
            raise ValueError("StagedInput.media_type must be non-empty")
        if self.max_bytes <= 0:
            raise ValueError("StagedInput.max_bytes must be positive")


@dataclass(frozen=True, slots=True)
class BioSandboxToolBinding:
    """Immutable composition-provided description of one sandboxed tool."""

    tool_id: str
    image: str
    entrypoint: tuple[str, ...]
    inputs: Mapping[str, StagedInput]
    outputs: Mapping[str, StagedInput]
    profile: SandboxProfile
    gpus: tuple[str, ...] = ()
    result_model: type[BaseModel] | None = None
    entrypoint_files: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tool_id.strip():
            raise ValueError("BioSandboxToolBinding.tool_id must be non-empty")
        if not self.image.strip():
            raise ValueError("BioSandboxToolBinding.image must be non-empty")
        if not self.entrypoint:
            raise ValueError("BioSandboxToolBinding.entrypoint must be non-empty")
        if any(not isinstance(token, str) for token in self.entrypoint):
            raise ValueError("BioSandboxToolBinding.entrypoint must be strings")
        if not self.inputs or not self.outputs:
            raise ValueError("BioSandboxToolBinding requires at least one input and one output")
        if not isinstance(self.gpus, tuple) or any(
            not isinstance(gpu, str) or not gpu.strip() for gpu in self.gpus
        ):
            raise ValueError("BioSandboxToolBinding.gpus must be a tuple of device selectors")
        for container_path, host_src in self.entrypoint_files.items():
            if not container_path.startswith("/") or container_path == "/":
                raise ValueError("entrypoint_files keys must be absolute container paths")
            if not host_src or not Path(host_src).is_file():
                raise ValueError(f"entrypoint_files host source is missing: {host_src}")
        if self.result_model is not None and "result" not in self.outputs:
            raise ValueError("result_model requires a 'result' output")


class BioSandboxRequest(BaseModel):
    """The strict request the host writes for the fixed container entrypoint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = _REQUEST_SCHEMA_VERSION
    tool_id: str
    call_id: str
    inputs: list[dict[str, Any]]
    arguments: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class BioToolSandbox:
    """Run one binding-fixed operation in an isolated per-call Podman container."""

    def __init__(
        self,
        binding: BioSandboxToolBinding,
        *,
        artifact_store: ArtifactStore,
        manager: SandboxManager | None = None,
    ) -> None:
        self._binding = binding
        self._store = artifact_store
        self._manager = manager or SandboxManager()

    def _expand(self, arguments: Mapping[str, Any]) -> list[str]:
        """Expand ``{input.X}``/``{output.Y}``/``{arg.Z}``/``{request}`` placeholders."""

        resolved: list[str] = []
        for token in self._binding.entrypoint:
            if token == "{request}":
                resolved.append(_CONTAINER_REQUEST)
            elif token.startswith("{input.") and token.endswith("}"):
                spec = self._binding.inputs.get(token[len("{input.") : -1])
                if spec is None:
                    raise ValueError(f"entrypoint references unknown input {token!r}")
                resolved.append(spec.relative_path)
            elif token.startswith("{output.") and token.endswith("}"):
                spec = self._binding.outputs.get(token[len("{output.") : -1])
                if spec is None:
                    raise ValueError(f"entrypoint references unknown output {token!r}")
                resolved.append(spec.relative_path)
            elif token.startswith("{arg.") and token.endswith("}"):
                name = token[len("{arg.") : -1]
                if name not in arguments:
                    raise ValueError(f"entrypoint references missing argument {name!r}")
                value = arguments[name]
                if not isinstance(value, (str, int, float, bool)):
                    raise ValueError(f"entrypoint argument {name!r} is not a scalar")
                resolved.append(str(value))
            else:
                resolved.append(token)
        return resolved

    def _container_sha256(self, backend: PodmanBackend, path: str, *, name: str) -> str:
        record = backend.exec_argv(["sha256sum", path])
        digest = record.stdout.split(maxsplit=1)[0] if record.exit_code == 0 else ""
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise RuntimeError(f"sandbox could not verify {name}: {record.stderr[-500:]}")
        return digest

    def _stage_input(self, backend: PodmanBackend, ref: ArtifactRef, spec: StagedInput) -> None:
        content = self._store.get(ref)
        if len(content) > spec.max_bytes:
            raise ValueError(f"input {spec.logical_name!r} exceeds {spec.max_bytes} bytes")
        if _sha256_bytes(content) != ref.hash:
            raise ValueError(f"input {spec.logical_name!r} digest does not match its ArtifactRef")
        staging = Path(tempfile.mkdtemp(prefix="apollo-sandbox-input-"))
        try:
            host_file = staging / Path(spec.relative_path).name
            host_file.write_bytes(content)
            backend.copy_in(str(host_file), spec.relative_path)
            actual = self._container_sha256(backend, spec.relative_path, name=spec.logical_name)
            if actual != ref.hash:
                raise RuntimeError(f"input {spec.logical_name!r} changed while staging")
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def execute(
        self,
        *,
        request: ToolRequest,
        context: ExecutionContext,
        input_artifacts: Mapping[str, ArtifactRef],
    ) -> ToolResponse:
        """Run one sandboxed operation and publish its outputs + receipt."""

        binding = self._binding
        if request.tool_id != binding.tool_id:
            return self._error(request, "tool_not_allowed")

        declared = set(binding.inputs)
        if set(input_artifacts) != declared:
            return self._error(request, "invalid_tool_input")
        for name, ref in input_artifacts.items():
            if ref.type != binding.inputs[name].media_type:
                return self._error(request, "invalid_tool_input")

        started = time.monotonic()
        sandbox_profile = binding.profile.with_overrides(image=binding.image, gpus=binding.gpus)
        policy_digest = _sha256_bytes(
            json.dumps(asdict(sandbox_profile), sort_keys=True, default=str).encode()
        )
        backend = self._manager.acquire(kind="podman", profile=sandbox_profile)
        output_dir = Path(tempfile.mkdtemp(prefix="apollo-sandbox-output-"))
        try:
            image_digest = backend.image_digest

            # Create every declared input/output parent directory.
            parents = sorted(
                {
                    str(Path(spec.relative_path).parent)
                    for spec in (*binding.inputs.values(), *binding.outputs.values())
                }
            )
            mkdir = backend.exec_argv(["mkdir", "-p", *parents])
            if mkdir.exit_code != 0:
                return self._error(request, "backend_failure")

            for container_path, host_src in self._binding.entrypoint_files.items():
                backend.copy_in(host_src, container_path)

            # Write the strict request for the fixed entrypoint.
            sandbox_request = BioSandboxRequest(
                tool_id=request.tool_id,
                call_id=request.call_id,
                inputs=[
                    {
                        "logical_name": spec.logical_name,
                        "relative_path": spec.relative_path,
                        "media_type": spec.media_type,
                    }
                    for spec in binding.inputs.values()
                ],
                arguments=request.arguments,
            )
            request_bytes = sandbox_request.model_dump_json().encode()
            request_digest = _sha256_bytes(request_bytes)
            request_path = Path(tempfile.mkdtemp(prefix="apollo-sandbox-request-")) / "request.json"
            request_path.write_bytes(request_bytes)
            try:
                backend.copy_in(str(request_path), _CONTAINER_REQUEST)
            finally:
                shutil.rmtree(request_path.parent, ignore_errors=True)

            for name, ref in input_artifacts.items():
                self._stage_input(backend, ref, binding.inputs[name])

            record = backend.exec_argv(self._expand(request.arguments))
            if record.exit_code != 0:
                code = "backend_timeout" if record.exit_code == 124 else "backend_failure"
                return self._error(request, code, exit_code=record.exit_code)

            artifact_refs: list[ArtifactRef] = []
            for spec in binding.outputs.values():
                host_out = output_dir / Path(spec.relative_path).name
                backend.copy_out(spec.relative_path, str(host_out))
                if not host_out.is_file():
                    return self._error(request, "invalid_tool_output")
                if host_out.stat().st_size > spec.max_bytes:
                    return self._error(request, "invalid_tool_output")
                artifact = self._store.put_file(
                    host_out,
                    type_=spec.media_type,
                    created_by=f"{_BIO_SOURCE}:{request.tool_id}",
                )
                artifact_refs.append(self._store.ref(artifact))

            result_payload = None
            if binding.result_model is not None:
                result_spec = binding.outputs["result"]
                result_host = output_dir / Path(result_spec.relative_path).name
                with result_host.open(encoding="utf-8") as handle:
                    raw_result = json.load(handle)
                data = (
                    raw_result.get("data", raw_result)
                    if isinstance(raw_result, Mapping)
                    else raw_result
                )
                result_payload = binding.result_model.model_validate(data).model_dump(mode="json")

            output_digest = _sha256_bytes("".join(ref.hash or "" for ref in artifact_refs).encode())
            receipt = BioSandboxReceipt(
                image_digest=image_digest,
                policy_digest=policy_digest,
                request_digest=request_digest,
                output_digest=output_digest,
                exit_code=record.exit_code,
                timed_out=False,
                duration_ms=round((time.monotonic() - started) * 1000),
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
                    input_artifact_ids=tuple(ref.id for ref in input_artifacts.values()),
                    backend_digest=image_digest,
                ),
                sandbox_receipt=receipt,
                artifacts=tuple(ref.id for ref in artifact_refs),
                data={"artifact_ids": [ref.id for ref in artifact_refs]},
            )
            envelope_bytes = json.dumps(
                envelope.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            ).encode()
            envelope_artifact = self._store.put(
                envelope_bytes,
                type_=_EVIDENCE_TYPE,
                created_by=f"{_BIO_SOURCE}:{request.tool_id}",
            )
            envelope_ref = self._store.ref(envelope_artifact)
            stdout_payload = {
                "artifacts": [ref.id for ref in artifact_refs],
                "receipt": receipt.model_dump(mode="json"),
                "evidence_artifact_id": envelope_ref.id,
            }
            if result_payload is not None:
                stdout_payload["result"] = result_payload
            stdout = json.dumps(stdout_payload, sort_keys=True, separators=(",", ":"))
            return ToolResponse(
                call_id=request.call_id,
                tool_id=request.tool_id,
                stdout=stdout,
                artifacts=(envelope_ref, *artifact_refs),
            )
        finally:
            backend.release()
            shutil.rmtree(output_dir, ignore_errors=True)

    @staticmethod
    def _error(request: ToolRequest, code: str, *, exit_code: int = 1) -> ToolResponse:
        return ToolResponse(
            call_id=request.call_id,
            tool_id=request.tool_id,
            stderr=json.dumps({"error": {"code": code}}, separators=(",", ":")),
            exit_code=exit_code,
        )
