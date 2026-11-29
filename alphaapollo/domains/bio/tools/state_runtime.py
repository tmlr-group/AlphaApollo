"""Operator-owned lifecycle for one serialized, digest-pinned resident STATE worker."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from contextlib import contextmanager
from dataclasses import asdict
from typing import Literal

from alphacore.environments.bio.state_model import (
    validate_digest_pinned_image_reference,
    validate_sha256_digest,
)
from pydantic import BaseModel, ConfigDict, Field

from alphaapollo.tool_execution.sandbox.base import SandboxProfile
from alphaapollo.tool_execution.sandbox.manager import SandboxManager

_WORKER = "/opt/alphaapollo-bio/state_worker.py"
_PYTHON = "/opt/arc-state/bin/python"
logger = logging.getLogger(__name__)


class StateExecutionSettings(BaseModel):
    """Execution settings are independent of the frozen scientific recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    mode: Literal["native", "resident", "resident_graph"] = "native"
    gpu_memory_limit_gib: int = Field(default=12, gt=0)
    min_free_gib: int = Field(default=12, gt=0)


class _StateLease:
    """Apply the call deadline without releasing the run-owned container."""

    def __init__(self, backend, timeout):
        self.backend, self.timeout = backend, timeout
        self.failed = False

    @property
    def image_digest(self):
        return self.backend.image_digest

    def exec_argv(self, argv):
        return self.backend.exec_argv_with_timeout(argv, timeout_seconds=self.timeout)

    def copy_in(self, source, destination):
        self.backend.exec_file_argv(
            [_PYTHON, _WORKER, "upload", "--path", destination],
            stdin_path=source,
            timeout_seconds=self.timeout,
        )

    def copy_out(self, source, destination):
        # Podman exec may report exit zero before draining a large stdout stream.
        # Use the existing file-copy transport; BioToolSandbox still verifies bytes.
        self.backend.copy_out(source, destination, timeout_seconds=self.timeout)

    def release(self):
        pass  # ResidentStateRuntime owns teardown, including timeout descendants.


class ResidentStateRuntime:
    """A run owns one GPU/model worker; each call stages fresh, verified artifacts."""

    def __init__(
        self,
        *,
        profile: SandboxProfile,
        checkpoint_sha256: str,
        model_spec_digest: str,
        settings: StateExecutionSettings,
        manager: SandboxManager | None = None,
    ):
        validate_digest_pinned_image_reference(profile.image or "")
        validate_sha256_digest(checkpoint_sha256, field_name="checkpoint_sha256")
        validate_sha256_digest(model_spec_digest, field_name="model_spec_digest")
        if settings.mode == "native":
            raise ValueError("native execution does not need a resident worker")
        if len(profile.gpus) != 1:
            raise ValueError("resident STATE requires one operator-bound GPU")
        if (
            profile.kind != "podman"
            or profile.network
            or profile.allow_host_mounts
            or not profile.read_only_root
            or not profile.drop_all_capabilities
            or not profile.no_new_privileges
            or not profile.run_as_user
        ):
            raise ValueError("resident STATE requires the hardened Bio Podman profile")
        # RLIMIT_CPU is cumulative in a resident process; the per-call wall deadline
        # stays unchanged. This grant is recorded in each sandbox policy digest.
        self.profile = profile.with_overrides(cpu_seconds=86400)
        self.checkpoint_sha256, self.model_spec_digest = checkpoint_sha256, model_spec_digest
        self.settings = settings
        self._manager = manager or SandboxManager()
        self._lock = threading.Lock()
        self._backend = None
        self._manifest = None
        self._closed = False

    @property
    def manifest(self):
        if self._manifest is None:
            raise RuntimeError("resident STATE is not ready")
        return dict(self._manifest)

    def start(self):
        """Verify worker availability and baked identity before paid LLM requests."""
        with self._lock:
            if self._closed:
                raise RuntimeError("resident STATE runtime is closed")
            if self._backend is not None:
                return self
            backend = self._manager.acquire(kind="podman", profile=self.profile)
            self._backend = backend
            try:
                if backend.image_digest != "sha256:" + self.profile.image.rsplit("sha256:", 1)[1]:
                    raise ValueError("resident image digest differs from its binding")
                record = backend.exec_argv(
                    [
                        _PYTHON,
                        _WORKER,
                        "start",
                        "--mode",
                        self.settings.mode,
                        "--gpu-memory-limit-gib",
                        str(self.settings.gpu_memory_limit_gib),
                        "--min-free-gib",
                        str(self.settings.min_free_gib),
                    ]
                )
                if record.exit_code != 0:
                    raise RuntimeError("resident STATE startup failed")
                manifest = json.loads(record.stdout)
                expected = {
                    "version": "state-resident-v1",
                    "mode": self.settings.mode,
                    "checkpoint_sha256": self.checkpoint_sha256,
                    "model_spec_digest": self.model_spec_digest,
                    "tool_contract_version": "1",
                    "dtype": "float32",
                    "tf32": False,
                    "cpu_threads": 1,
                    "gpu_memory_limit_gib": self.settings.gpu_memory_limit_gib,
                    "min_free_gib": self.settings.min_free_gib,
                    "prediction_cache": False,
                    "state_max_inflight": 1,
                }
                if (
                    set(manifest) != set(expected) | {"torch_version"}
                    or any(
                        type(manifest[key]) is not type(value) or manifest[key] != value
                        for key, value in expected.items()
                    )
                    or not isinstance(manifest["torch_version"], str)
                ):
                    raise ValueError("resident STATE readiness manifest differs from the binding")
                self._manifest = manifest
            except BaseException:
                self._release_after_error()
                raise
        return self

    def validate_binding(self, binding):
        if binding.tool_id != "state_predict" or binding.image != self.profile.image:
            raise ValueError("resident STATE can only serve its bound STATE image")
        if binding.gpus != self.profile.gpus or asdict(binding.profile) != asdict(self.profile):
            raise ValueError("resident STATE GPU/profile differs from the tool binding")

    @contextmanager
    def lease(self, timeout):
        with self._lock:
            if self._closed or self._backend is None:
                raise RuntimeError("resident STATE is closed or not ready")
            lease = _StateLease(self._backend, timeout)
            try:
                self._clear_workspace(lease)
                yield lease
                if not lease.failed:
                    self._clear_workspace(lease)
            except BaseException:
                self._release_after_error()
                raise
            if lease.failed:
                self._release()

    def _release_after_error(self):
        try:
            self._release()
        except Exception:
            logger.exception("Could not release the failed resident STATE worker")

    def _release(self):
        self._closed = True
        if self._backend is not None:
            self._backend.release()
            self._backend = None

    @staticmethod
    def _clear_workspace(backend):
        record = backend.exec_argv(
            [
                "rm",
                "-rf",
                "/workspace/inputs",
                "/workspace/outputs",
                "/workspace/request.json",
                "/workspace/result.json",
                "/workspace/result.tmp",
            ]
        )
        if record.exit_code != 0:
            raise RuntimeError("resident STATE request workspace cleanup failed")

    @property
    def manifest_digest(self):
        payload = json.dumps(self.manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return "sha256:" + hashlib.sha256(payload.encode()).hexdigest()

    def close(self):
        with self._lock:
            self._release()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()
