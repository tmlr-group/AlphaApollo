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


"""Validate OpenPI deployment configuration and own managed service processes."""

from __future__ import annotations

import hashlib
import os
import signal
import socket
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.common.execution.process_group import signal_process_group
from alphaapollo.reasoning.robotics.manifests import validate_location_free_identity
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    RunConfig,
    _closed_options,
    _non_empty_string,
    _non_empty_string_value,
    _positive_finite_number,
)

if TYPE_CHECKING:
    from alphaapollo.common.generation.vla.adapters._openpi import (
        OpenPIAdapterFactory,
        OpenPIAdapterIdentity,
    )


_OPENPI_SERVICE_ROOT = Path(__file__).resolve().parents[3] / "examples/robotics/services"
_MANAGED_OPENPI_LAUNCHER = _OPENPI_SERVICE_ROOT / "serve_openpi_server.sh"
_MANAGED_OPENPI_RUNTIME = _OPENPI_SERVICE_ROOT / "_openpi_runtime.sh"
_MANAGED_OPENPI_SERVER = _OPENPI_SERVICE_ROOT / "openpi_policy_server.py"


def _openpi_adapter_for_benchmark(
    benchmark: str,
) -> tuple[OpenPIAdapterIdentity, OpenPIAdapterFactory]:
    """The pinned OpenPI adapter (identity, class) a benchmark evaluates with."""

    from alphaapollo.common.generation.vla import (
        LIBERO_OPENPI_ADAPTER_IDENTITY,
        ROBOCASA_OPENPI_ADAPTER_IDENTITY,
        LiberoOpenPIAdapter,
        RoboCasaOpenPIAdapter,
    )

    if benchmark == "robomme":
        from alphaapollo.common.generation.vla.adapters.robomme import (
            ROBOMME_MME_ADAPTER_IDENTITY,
            RoboMMEAdapter,
        )

        return ROBOMME_MME_ADAPTER_IDENTITY, RoboMMEAdapter
    selected = {
        "libero": (LIBERO_OPENPI_ADAPTER_IDENTITY, LiberoOpenPIAdapter),
        "liberopro": (LIBERO_OPENPI_ADAPTER_IDENTITY, LiberoOpenPIAdapter),
        "robocasa": (ROBOCASA_OPENPI_ADAPTER_IDENTITY, RoboCasaOpenPIAdapter),
    }.get(benchmark)
    if selected is None:
        raise ConfigError(
            f"robotics evaluation has no pinned OpenPI adapter for benchmark {benchmark!r}"
        )
    return selected


@dataclass(frozen=True, slots=True)
class _OpenPIDeploymentSpec:
    lifecycle: str
    host: str
    port: int
    startup_timeout_s: float
    infer_timeout_s: float
    expected: Mapping[str, Any]
    checkpoint: str | None = None
    shutdown_timeout_s: float | None = None
    api_key_env: str | None = None
    shared: bool = False


def _openpi_deployment_spec(
    resource: ResourceConfig, *, adapter_identity: OpenPIAdapterIdentity
) -> _OpenPIDeploymentSpec:
    if resource.type != "openpi":
        raise ConfigError("deployment.type must be 'openpi'")
    raw = _closed_options(
        resource.options,
        allowed={
            "lifecycle",
            "host",
            "port",
            "checkpoint",
            "startup_timeout_s",
            "infer_timeout_s",
            "shutdown_timeout_s",
            "api_key_env",
            "expected",
            "shared",
        },
        required={
            "lifecycle",
            "host",
            "port",
            "startup_timeout_s",
            "infer_timeout_s",
            "expected",
        },
        where="deployment.options",
    )
    lifecycle = raw["lifecycle"]
    if lifecycle not in {"managed", "external"}:
        raise ConfigError("deployment.options.lifecycle must be 'managed' or 'external'")
    shared = raw.get("shared", False)
    if type(shared) is not bool:
        raise ConfigError("deployment.options.shared must be a bool")
    if shared:
        if lifecycle != "external":
            raise ConfigError("shared OpenPI requires an external, persistent model service")
        from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY

        if adapter_identity != LIBERO_OPENPI_ADAPTER_IDENTITY:
            raise ConfigError(
                "shared OpenPI currently supports only the pinned pi05_libero adapter"
            )
    host = _non_empty_string_value(raw["host"], "deployment.options.host")
    if any(character.isspace() for character in host):
        raise ConfigError("deployment.options.host cannot contain whitespace")
    port = raw["port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ConfigError("deployment.options.port must be an integer from 1 to 65535")
    startup = _positive_finite_number(
        raw["startup_timeout_s"], "deployment.options.startup_timeout_s"
    )
    inference = _positive_finite_number(
        raw["infer_timeout_s"], "deployment.options.infer_timeout_s"
    )
    expected = _closed_options(
        raw["expected"],
        allowed={
            "openpi_source_revision",
            "policy_config",
            "checkpoint_identity",
            "model_type",
            "checkpoint_identity_verified",
        },
        required={"openpi_source_revision", "policy_config", "checkpoint_identity"},
        where="deployment.options.expected",
    )
    for key in ("openpi_source_revision", "policy_config", "checkpoint_identity"):
        _non_empty_string(expected[key], f"deployment.options.expected.{key}")
    if (
        "checkpoint_identity_verified" in expected
        and type(expected["checkpoint_identity_verified"]) is not bool
    ):
        raise ConfigError("deployment.options.expected.checkpoint_identity_verified must be a bool")
    try:
        validate_location_free_identity(expected, path="deployment.options.expected")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    required_identity = {
        "openpi_source_revision": adapter_identity.openpi_source_revision,
        "policy_config": adapter_identity.policy_config,
        "model_type": adapter_identity.model_type,
    }
    for key, required in required_identity.items():
        if key in expected and expected[key] != required:
            raise ConfigError(
                f"deployment.options.expected.{key} must match the adapter identity {required!r}"
            )

    api_key_env = raw.get("api_key_env")
    if api_key_env is not None:
        api_key_env = _non_empty_string_value(api_key_env, "deployment.options.api_key_env")
        if "=" in api_key_env or not api_key_env.replace("_", "a").isalnum():
            raise ConfigError("deployment.options.api_key_env must name an environment variable")

    checkpoint = raw.get("checkpoint")
    shutdown: float | None = None
    if lifecycle == "managed":
        from alphaapollo.common.generation.vla import LIBERO_OPENPI_ADAPTER_IDENTITY

        if adapter_identity != LIBERO_OPENPI_ADAPTER_IDENTITY:
            raise ConfigError(
                "managed OpenPI deployment only supports the pinned LIBERO adapter; "
                "use deployment.options.lifecycle='external' for this adapter"
            )
        checkpoint = _non_empty_string_value(checkpoint, "deployment.options.checkpoint")
        shutdown = _positive_finite_number(
            raw.get("shutdown_timeout_s"), "deployment.options.shutdown_timeout_s"
        )
        _validate_checkpoint_locator(checkpoint)
    else:
        forbidden = [key for key in ("checkpoint", "shutdown_timeout_s") if key in raw]
        if forbidden:
            raise ConfigError(
                f"external OpenPI deployment rejects managed-only fields: {forbidden}"
            )
    return _OpenPIDeploymentSpec(
        lifecycle=lifecycle,
        host=host,
        port=port,
        startup_timeout_s=startup,
        infer_timeout_s=inference,
        expected=expected,
        checkpoint=checkpoint,
        shutdown_timeout_s=shutdown,
        api_key_env=api_key_env,
        shared=shared,
    )


def _validate_checkpoint_locator(value: str) -> None:
    if "://" in value:
        authority_and_path = value.split("://", 1)[1]
        authority = authority_and_path.split("/", 1)[0]
        if "@" in authority or "?" in value or "#" in value:
            raise ConfigError(
                "deployment.options.checkpoint remote URI must use ambient credentials "
                "and omit userinfo, query, and fragment"
            )
        return
    if not Path(value).expanduser().is_dir():
        raise ConfigError("deployment.options.checkpoint local path must be an existing directory")


@dataclass(slots=True)
class _ManagedOpenPIProcess:
    process: subprocess.Popen[Any]
    shutdown_timeout_s: float
    code_identity: Mapping[str, str]
    _closed: bool = False

    def raise_if_exited(self) -> None:
        returncode = self.process.poll()
        if returncode is not None:
            raise RuntimeError(
                f"managed OpenPI process exited before readiness (exit code {returncode})"
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.process.poll() is not None:
            return
        signal_process_group(self.process, signal.SIGTERM)
        try:
            self.process.wait(timeout=self.shutdown_timeout_s)
        except subprocess.TimeoutExpired:
            signal_process_group(self.process, signal.SIGKILL)
            try:
                self.process.wait(timeout=self.shutdown_timeout_s)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("owned OpenPI process group did not stop after SIGKILL") from exc


def _deployment_api_key(deployment: _OpenPIDeploymentSpec) -> str | None:
    if deployment.api_key_env is None:
        return None
    value = os.environ.get(deployment.api_key_env)
    if value is None or not value:
        raise ConfigError(
            f"deployment.options.api_key_env references unset environment variable "
            f"{deployment.api_key_env!r}"
        )
    return value


def _start_managed_openpi(
    deployment: _OpenPIDeploymentSpec,
) -> _ManagedOpenPIProcess | None:
    if deployment.lifecycle == "external":
        return None
    code_identity = _managed_openpi_code_identity()
    _require_port_available(deployment.host, deployment.port)
    assert deployment.checkpoint is not None and deployment.shutdown_timeout_s is not None
    process = subprocess.Popen(  # noqa: S603 - fixed repository launcher and argv
        [
            str(_MANAGED_OPENPI_LAUNCHER),
            "--checkpoint",
            deployment.checkpoint,
            "--checkpoint-identity",
            str(deployment.expected["checkpoint_identity"]),
            "--host",
            deployment.host,
            "--port",
            str(deployment.port),
        ],
        start_new_session=True,
    )
    return _ManagedOpenPIProcess(
        process=process,
        shutdown_timeout_s=deployment.shutdown_timeout_s,
        code_identity=code_identity,
    )


def _managed_openpi_code_identity() -> dict[str, str]:
    identity: dict[str, str] = {}
    for label, path in (
        ("launcher_content_sha256", _MANAGED_OPENPI_LAUNCHER),
        ("runtime_content_sha256", _MANAGED_OPENPI_RUNTIME),
        ("server_content_sha256", _MANAGED_OPENPI_SERVER),
    ):
        if not path.is_file():
            raise ConfigError(f"fixed OpenPI service file is missing: {path}")
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise ConfigError(f"could not read fixed OpenPI service file {path}: {exc}") from exc
        identity[label] = hashlib.sha256(content).hexdigest()
    return identity


def _require_port_available(host: str, port: int) -> None:
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ConfigError(f"cannot resolve managed OpenPI host {host!r}: {exc}") from exc
    last_error: OSError | None = None
    for family, socket_type, protocol, _canonical, address in addresses:
        probe = socket.socket(family, socket_type, protocol)
        try:
            probe.bind(address)
            return
        except OSError as exc:
            last_error = exc
        finally:
            probe.close()
    raise ConfigError(
        f"managed OpenPI endpoint {host}:{port} is unavailable or already in use: {last_error}"
    )


def _resolved_openpi_identity(
    policy: object,
    deployment: _OpenPIDeploymentSpec,
    managed: _ManagedOpenPIProcess | None,
) -> tuple[dict[str, Any], bool]:
    provenance = getattr(policy, "provenance", None)
    if not isinstance(provenance, Mapping):
        raise RuntimeError("OpenPI policy did not expose handshake provenance")
    server_reported = provenance.get("server_reported")
    if not isinstance(server_reported, Mapping):
        raise RuntimeError("OpenPI policy provenance omitted server_reported metadata")
    observed = server_reported.get("alphaapollo")
    if not isinstance(observed, Mapping):
        raise RuntimeError("OpenPI server metadata omitted the alphaapollo identity")
    verified = observed.get("checkpoint_identity_verified") is True
    identity = {
        "type": "openpi",
        "lifecycle": deployment.lifecycle,
        "infer_timeout_s": deployment.infer_timeout_s,
        "expected": dict(deployment.expected),
        "observed": dict(observed),
        "client": provenance.get("client"),
    }
    if deployment.shared:
        identity["shared"] = True
    if deployment.lifecycle == "managed":
        if managed is None:
            raise RuntimeError("managed OpenPI deployment did not retain its owned process")
        identity["managed_service_code"] = dict(managed.code_identity)
    return identity, verified


def connect(
    deployment: _OpenPIDeploymentSpec,
    adapter: OpenPIAdapterIdentity,
    *,
    api_key: str | None,
    managed: _ManagedOpenPIProcess | None = None,
) -> Any:
    """One canonical client constructor for a run and shared-service preflight."""
    from alphaapollo.common.generation.vla import OpenPIClientPolicy

    options: dict[str, Any] = {
        "host": deployment.host,
        "port": deployment.port,
        "api_key": api_key,
        "expected": deployment.expected,
        "accepted_source_revisions": (adapter.openpi_source_revision,),
        "startup_timeout_s": deployment.startup_timeout_s,
        "infer_timeout_s": deployment.infer_timeout_s,
    }
    # Omit the default to preserve existing injected clients' constructor API.
    if deployment.shared:
        options["shared"] = True
    if managed is not None:
        options["startup_probe"] = managed.raise_if_exited
    return OpenPIClientPolicy(**options)


def probe(config: RunConfig) -> dict[str, Any]:
    """Verify a shared deployment handshake without creating an evaluator or simulator."""
    if config.deployment is None or config.evaluation_profile is None:
        raise ConfigError("shared service preflight requires a robotics deployment and profile")
    adapter = _openpi_adapter_for_benchmark(config.evaluation_profile.benchmark)[0]
    deployment = _openpi_deployment_spec(config.deployment, adapter_identity=adapter)
    if deployment.lifecycle != "external" or not deployment.shared:
        raise ConfigError("shared service preflight requires an external shared deployment")
    policy = connect(deployment, adapter, api_key=_deployment_api_key(deployment))
    try:
        return _resolved_openpi_identity(policy, deployment, None)[0]
    finally:
        policy.close()
