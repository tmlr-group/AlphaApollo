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
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from alphaapollo.domains.robotics.planning.manifests import validate_location_free_identity
from alphaapollo.workflows.config import (
    ConfigError,
    ResourceConfig,
    _closed_options,
    _non_empty_string,
    _non_empty_string_value,
    _positive_finite_number,
)

if TYPE_CHECKING:
    from alphacore.execution.owned_process import ChildExitObserver

    from alphaapollo.domains.robotics.policy.adapters._openpi import (
        OpenPIAdapterFactory,
        OpenPIAdapterIdentity,
    )


def _openpi_service_root() -> Path:
    # The service is excluded from RoboDojo release cuts; resolve it only when used.
    from alphaapollo.domains.robotics.policy.serving.openpi import SERVICE_ROOT

    return SERVICE_ROOT


def _openpi_adapter_for_benchmark(
    benchmark: str,
    *,
    source_revision: str | None = None,
) -> tuple[OpenPIAdapterIdentity, OpenPIAdapterFactory]:
    """The pinned OpenPI adapter (identity, class) a benchmark evaluates with."""

    if benchmark in {"libero", "liberopro"}:
        from alphaapollo.domains.robotics.policy import (
            LIBERO_OPENPI_ADAPTER_IDENTITY,
            LiberoOpenPIAdapter,
        )

        return LIBERO_OPENPI_ADAPTER_IDENTITY, LiberoOpenPIAdapter

    if benchmark == "robocasa":
        from alphaapollo.domains.robotics.policy import (
            ROBOCASA_OPENPI_ADAPTER_IDENTITY,
            RoboCasaOpenPIAdapter,
        )

        if source_revision is not None:
            from functools import partial

            from alphaapollo.domains.robotics.policy.adapters.robocasa_openpi import (
                robocasa_openpi_identity,
            )

            try:
                identity = robocasa_openpi_identity(source_revision)
            except ValueError as exc:
                raise ConfigError(str(exc)) from exc
            return identity, partial(RoboCasaOpenPIAdapter, source_revision=source_revision)
        return ROBOCASA_OPENPI_ADAPTER_IDENTITY, RoboCasaOpenPIAdapter

    if benchmark == "vlabench":
        from alphaapollo.domains.robotics.policy import (
            VLABENCH_OPENPI_ADAPTER_IDENTITY,
            VLABenchOpenPIAdapter,
        )

        return VLABENCH_OPENPI_ADAPTER_IDENTITY, VLABenchOpenPIAdapter

    raise ConfigError(
        f"robotics evaluation has no pinned OpenPI adapter for benchmark {benchmark!r}"
    )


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
    source_checkout: str = "third_party/openpi"
    benchmark: str = "libero"
    harness_port: int | None = None
    max_batch: int = 1
    window_ms: float = 10
    cuda_visible_devices: str | None = None


_MANAGED_ONLY_DEPLOYMENT_FIELDS = (
    "checkpoint",
    "shutdown_timeout_s",
    "source_checkout",
    "harness_port",
    "max_batch",
    "window_ms",
    "cuda_visible_devices",
)


def _parse_openpi_endpoint_options(
    raw: Mapping[str, Any],
) -> tuple[str, str, int, float, float]:
    lifecycle = raw["lifecycle"]
    if lifecycle not in {"managed", "external"}:
        raise ConfigError("deployment.options.lifecycle must be 'managed' or 'external'")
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
    return lifecycle, host, port, startup, inference


def _parse_expected_openpi_identity(
    raw_expected: Any,
    adapter_identity: OpenPIAdapterIdentity,
) -> dict[str, Any]:
    expected = _closed_options(
        raw_expected,
        allowed={
            "openpi_source_revision",
            "policy_config",
            "checkpoint_identity",
            "model_type",
        },
        required={"openpi_source_revision", "policy_config", "checkpoint_identity"},
        where="deployment.options.expected",
    )
    for key in ("openpi_source_revision", "policy_config", "checkpoint_identity"):
        _non_empty_string(expected[key], f"deployment.options.expected.{key}")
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
    return expected


def _validate_openpi_lifecycle_options(
    raw: Mapping[str, Any],
    *,
    lifecycle: str,
    adapter_identity: OpenPIAdapterIdentity,
    benchmark: str,
) -> tuple[str | None, float | None]:
    if lifecycle != "managed":
        forbidden = [key for key in _MANAGED_ONLY_DEPLOYMENT_FIELDS if key in raw]
        if forbidden:
            raise ConfigError(
                f"external OpenPI deployment rejects managed-only fields: {forbidden}"
            )
        return None, None
    from alphaapollo.domains.robotics.policy import LIBERO_OPENPI_ADAPTER_IDENTITY

    if adapter_identity != LIBERO_OPENPI_ADAPTER_IDENTITY and not (
        benchmark == "robocasa" and raw.get("harness_port") is not None
    ):
        raise ConfigError(
            "managed OpenPI deployment only supports the pinned LIBERO adapter; "
            "use deployment.options.lifecycle='external' for this adapter"
        )
    checkpoint = _non_empty_string_value(raw.get("checkpoint"), "deployment.options.checkpoint")
    shutdown = _positive_finite_number(
        raw.get("shutdown_timeout_s"), "deployment.options.shutdown_timeout_s"
    )
    _validate_checkpoint_locator(checkpoint)
    return checkpoint, shutdown


def _validate_openpi_serving_options(
    raw: Mapping[str, Any],
    *,
    port: int,
    infer_timeout_s: float,
) -> tuple[str | None, int | None, int, float, str]:
    devices = raw.get("cuda_visible_devices")
    if devices is not None and (
        not isinstance(devices, str) or not devices.strip() or any(c.isspace() for c in devices)
    ):
        raise ConfigError("deployment.options.cuda_visible_devices must be a CUDA device selector")
    harness_port = raw.get("harness_port")
    if harness_port is None and any(key in raw for key in ("max_batch", "window_ms")):
        raise ConfigError("managed batching options require harness_port or the Diana native entry")
    if harness_port is not None and (
        type(harness_port) is not int or not 1 <= harness_port <= 65535 or harness_port == port
    ):
        raise ConfigError("deployment.options.harness_port must be a distinct TCP port")
    from alphaapollo.domains.robotics.policy.serving.batching import validate_batch_options

    max_batch = raw.get("max_batch", 1)
    window_ms = raw.get("window_ms", 10)
    try:
        validate_batch_options(max_batch, window_ms, 256, infer_timeout_s)
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    source_checkout = _non_empty_string_value(
        raw.get("source_checkout", "third_party/openpi"),
        "deployment.options.source_checkout",
    )
    return devices, harness_port, max_batch, window_ms, source_checkout


def _openpi_deployment_spec(
    resource: ResourceConfig, *, adapter_identity: OpenPIAdapterIdentity, benchmark: str = "libero"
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
            "source_checkout",
            "harness_port",
            "max_batch",
            "window_ms",
            "cuda_visible_devices",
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
    lifecycle, host, port, startup, inference = _parse_openpi_endpoint_options(raw)
    expected = _parse_expected_openpi_identity(raw["expected"], adapter_identity)

    api_key_env = raw.get("api_key_env")
    if api_key_env is not None:
        api_key_env = _non_empty_string_value(api_key_env, "deployment.options.api_key_env")
        if "=" in api_key_env or not api_key_env.replace("_", "a").isalnum():
            raise ConfigError("deployment.options.api_key_env must name an environment variable")

    checkpoint, shutdown = _validate_openpi_lifecycle_options(
        raw, lifecycle=lifecycle, adapter_identity=adapter_identity, benchmark=benchmark
    )
    devices, harness_port, max_batch, window_ms, source_checkout = _validate_openpi_serving_options(
        raw, port=port, infer_timeout_s=inference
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
        benchmark="libero" if benchmark == "liberopro" else benchmark,
        harness_port=harness_port,
        max_batch=max_batch,
        window_ms=window_ms,
        cuda_visible_devices=devices,
        source_checkout=source_checkout,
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

    _observer: ChildExitObserver | None = field(default=None, repr=False)

    def has_exited(self) -> bool:
        """Observe the leader without releasing its process-group identity."""
        if self.process.returncode is not None:
            return True
        if self._observer is None:
            from alphacore.execution.owned_process import ChildExitObserver

            observer = ChildExitObserver()
            try:
                observer.attach(self.process.pid)
            except BaseException:
                observer.close()
                raise
            self._observer = observer
        try:
            self._observer.wait(0, getattr(self.process, "args", ()))
        except subprocess.TimeoutExpired:
            return False
        return True

    def raise_if_exited(self) -> None:
        if self.has_exited():
            # Read the exit code only after the still-owned group is settled.
            if self.process.returncode is None:
                self.close()
            raise RuntimeError(
                "managed OpenPI process exited before readiness "
                f"(exit code {self.process.returncode})"
            )

    def wait_ready(self, host: str, port: int, timeout_s: float) -> None:
        """Poll the native health endpoint without opening a policy session."""
        from urllib.error import URLError
        from urllib.request import ProxyHandler, build_opener

        host = f"[{host}]" if ":" in host else host
        opener = build_opener(ProxyHandler({}))
        deadline = time.monotonic() + timeout_s
        while True:
            self.raise_if_exited()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("managed OpenPI readiness timed out")
            try:
                with opener.open(
                    f"http://{host}:{port}/healthz", timeout=min(1, remaining)
                ) as response:
                    if response.status == 200:
                        return
            except (URLError, TimeoutError, OSError):
                pass
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))

    def close(self) -> None:
        """Stop the owned session even when only the leader already exited.

        The model forks workers into its own session. Always signal the group
        through the still-unreaped leader so a crashed or cancelled startup
        cannot leave those workers running; resolving is safe when the group is
        already gone.
        """

        if self._closed:
            return
        pgid = self.process.pid  # The launcher uses start_new_session=True.
        observation_error = None
        if self.process.returncode is None:
            try:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                    deadline = time.monotonic() + self.shutdown_timeout_s
                    while not self.has_exited() and time.monotonic() < deadline:
                        time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
                except ProcessLookupError:
                    pass
                except PermissionError:
                    if not self.has_exited():
                        raise
            except BaseException as exc:
                observation_error = exc
            finally:
                # Observation failure must still reach the final owned signal.
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # Darwin can reject a signal to a zombie-only group.
                    # Reaping and the absence probe below establish settlement.
                    pass

        deadline = time.monotonic() + self.shutdown_timeout_s
        try:
            self.process.wait(timeout=self.shutdown_timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("owned OpenPI process group did not stop after SIGKILL") from exc
        if self._observer is not None:
            self._observer.close()
            self._observer = None
        # The PGID can be recycled after wait(). Only probe it from here on.
        while True:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                self._closed = True
                if observation_error is not None:
                    raise RuntimeError(
                        "owned OpenPI exit observation failed during cleanup"
                    ) from observation_error
                return
            except PermissionError:
                # A dying group on Darwin can return EPERM until it disappears.
                pass
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("owned OpenPI process group is still present after shutdown")
            time.sleep(min(0.01, remaining))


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
    *,
    stats_output: Path | None = None,
) -> _ManagedOpenPIProcess | None:
    if deployment.lifecycle == "external":
        return None
    code_identity = _managed_openpi_code_identity()
    _require_port_available(deployment.host, deployment.port)
    assert deployment.checkpoint is not None and deployment.shutdown_timeout_s is not None
    environment = os.environ.copy()
    environment["ALPHAAPOLLO_OPENPI_SOURCE"] = str(
        Path(deployment.source_checkout).expanduser().resolve()
    )
    command = ["bash", str(_openpi_service_root() / "serve_openpi_server.sh")]
    extra = []
    if deployment.cuda_visible_devices is not None:
        environment["CUDA_VISIBLE_DEVICES"] = deployment.cuda_visible_devices
    if deployment.harness_port is not None:
        environment["JAX_PLATFORMS"] = "cuda"
        environment.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        _require_port_available(deployment.host, deployment.harness_port)
        source = Path(deployment.source_checkout).expanduser().resolve()
        runtime = (
            Path(os.environ.get("ALPHAAPOLLO_OPENPI_VENV", str(source / ".venv")))
            .expanduser()
            .resolve()
        )
        command = [
            str(runtime / "bin/python"),
            "-I",
            str(_openpi_service_root() / "openpi_policy_server.py"),
        ]
        extra = [
            "--benchmark",
            deployment.benchmark,
            "--harness-port",
            str(deployment.harness_port),
            "--max-batch",
            str(deployment.max_batch),
            "--window-ms",
            str(deployment.window_ms),
            "--request-timeout-s",
            str(deployment.infer_timeout_s),
        ]
    if stats_output is not None:
        extra += ["--stats-output", str(stats_output)]
    from alphacore.execution.owned_process import ChildExitObserver

    # Prepare the required capability before starting a model process.
    observer = ChildExitObserver()
    try:
        process = subprocess.Popen(  # noqa: S603 - fixed packaged launcher and argv
            [
                *command,
                "--checkpoint",
                deployment.checkpoint,
                "--checkpoint-identity",
                str(deployment.expected["checkpoint_identity"]),
                "--host",
                deployment.host,
                "--port",
                str(deployment.port),
                *extra,
            ],
            start_new_session=True,
            env=environment,
        )
    except BaseException:
        observer.close()
        raise
    owned = _ManagedOpenPIProcess(
        process=process,
        shutdown_timeout_s=deployment.shutdown_timeout_s,
        code_identity=code_identity,
        _observer=observer,
    )
    try:
        observer.attach(process.pid)
    except BaseException:
        owned.close()
        raise
    return owned


def _managed_openpi_code_identity() -> dict[str, str]:
    identity: dict[str, str] = {}
    for label, path in (
        ("launcher_content_sha256", (_openpi_service_root() / "serve_openpi_server.sh")),
        ("runtime_content_sha256", (_openpi_service_root() / "_openpi_runtime.sh")),
        ("server_content_sha256", (_openpi_service_root() / "openpi_policy_server.py")),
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
            if os.name == "posix":
                # Match asyncio's server sockets: a stopped replica may leave
                # TIME_WAIT connections, which do not prevent a new listener.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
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
    if deployment.lifecycle == "managed":
        if managed is None:
            raise RuntimeError("managed OpenPI deployment did not retain its owned process")
        identity["managed_service_code"] = dict(managed.code_identity)
    return identity, verified
