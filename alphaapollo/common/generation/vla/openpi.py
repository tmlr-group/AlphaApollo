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

"""Thin AlphaApollo client for a pinned OpenPI policy server (#294).

The GPU process starts through AlphaApollo's ``serve_openpi_server.sh``
launcher from #321. Its wrapper binds OpenPI commit
``15a9616a00943ada6c20a0f158e3adb39df2ccac``, uses the official policy loader
and WebSocket server, and adds the provenance envelope validated below. This
module speaks only the official WebSocket client protocol from the lightweight
``openpi_client`` package, so the AlphaApollo process never imports the OpenPI
JAX runtime.

The pinned ``WebsocketClientPolicy`` leaves three lifecycle gaps this class
closes. Its constructor waits for the server forever, so startup gets a
reachability deadline. It exposes no ``close()``, so cleanup is explicit and
idempotent here. And ``infer`` accepts no timeout, so each delegated call
runs on a daemon thread with a deadline; a call that misses it is abandoned,
never retried, and the connection is marked unusable.

AlphaApollo's pinned server wrapper adds a versioned ``alphaapollo`` envelope
to the official metadata frame. Construction validates that envelope before
the first inference: the pinned source revision, policy configuration,
operator-supplied checkpoint label, and JAX GPU runtime must all match. The
server must also state that the checkpoint label is not a content attestation.
``provenance`` keeps the complete server frame alongside the experiment's
expected identity.
"""

from __future__ import annotations

import math
import re
import socket
import threading
import time
from collections.abc import Callable, Collection, Mapping
from contextlib import suppress
from typing import Any, TypeVar

__all__ = ["OpenPIClientPolicy"]

_T = TypeVar("_T")
_PROVENANCE_KEY = "alphaapollo"
_PROVENANCE_SCHEMA_VERSION = 1
_OPENPI_SOURCE_REVISION = "15a9616a00943ada6c20a0f158e3adb39df2ccac"
_REVISION_PATTERN = re.compile(r"[0-9a-f]{40}")
_CHECKPOINT_IDENTITY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,255}")
_IDENTITY_KEYS = frozenset({"openpi_source_revision", "policy_config", "checkpoint_identity"})
_MISSING = object()


def _validate_expected_identity(
    expected: Mapping[str, Any], *, accepted_source_revisions: Collection[str] | None = None
) -> dict[str, Any]:
    """Validate the experiment identity before opening a network connection.

    ``accepted_source_revisions`` names the OpenPI fork revisions this
    client's transport may talk to. It defaults to this module's own LIBERO
    pin; benchmark-keyed call sites pass their adapter's pin, because a
    RoboCasa deployment speaks the robocasa-benchmark fork, not the LIBERO
    one (PR #434 review finding: with the single hard-coded pin, every
    RoboCasa composition died at this gate before reaching its adapter).
    """

    accepted = (
        {_OPENPI_SOURCE_REVISION}
        if accepted_source_revisions is None
        else set(accepted_source_revisions)
    )
    if not accepted:
        raise ValueError("accepted OpenPI source revisions must not be empty")
    for accepted_revision in accepted:
        if (
            not isinstance(accepted_revision, str)
            or _REVISION_PATTERN.fullmatch(accepted_revision) is None
        ):
            raise ValueError(
                "accepted OpenPI source revisions must be lowercase 40-character SHAs, "
                f"got {accepted_revision!r}"
            )
    if not isinstance(expected, Mapping):
        raise TypeError("expected OpenPI identity must be a mapping")
    identity = dict(expected)
    missing = sorted(_IDENTITY_KEYS - identity.keys())
    invalid_keys = [repr(key) for key in identity if not isinstance(key, str) or not key]
    if missing or invalid_keys:
        raise ValueError(
            "expected OpenPI identity must contain "
            f"{sorted(_IDENTITY_KEYS)!r}; missing={missing!r}, "
            f"invalid_keys={invalid_keys!r}"
        )

    revision = identity["openpi_source_revision"]
    if not isinstance(revision, str) or _REVISION_PATTERN.fullmatch(revision) is None:
        raise ValueError("expected openpi_source_revision must be a lowercase 40-character SHA")
    if revision not in accepted:
        raise ValueError(
            "expected openpi_source_revision does not match this client's accepted "
            f"OpenPI revisions {sorted(accepted)!r}: {revision!r}"
        )

    policy_config = identity["policy_config"]
    if type(policy_config) is not str or not policy_config.strip():
        raise ValueError("expected policy_config must be a non-empty string")

    checkpoint_identity = identity["checkpoint_identity"]
    if (
        type(checkpoint_identity) is not str
        or _CHECKPOINT_IDENTITY_PATTERN.fullmatch(checkpoint_identity) is None
    ):
        raise ValueError(
            "expected checkpoint_identity must be a non-secret 1-256 character identifier "
            "using letters, digits, '.', '_', ':', '/', '@', '+', or '-'"
        )
    if (
        "checkpoint_identity_verified" in identity
        and type(identity["checkpoint_identity_verified"]) is not bool
    ):
        raise ValueError("expected checkpoint_identity_verified must be bool")
    return identity


def _same_typed_value(actual: Any, expected: Any) -> bool:
    """Keep bool/int and other equal-but-different MessagePack types distinct."""
    return type(actual) is type(expected) and actual == expected


def _validate_server_metadata(
    metadata: Any, expected_identity: Mapping[str, Any], *, shared: bool = False
) -> dict[str, Any]:
    """Validate and copy the metadata frame emitted by the #321 server."""
    if not isinstance(metadata, Mapping):
        raise ValueError("OpenPI server metadata must be a mapping")
    reported = dict(metadata)
    provenance = reported.get(_PROVENANCE_KEY)
    if not isinstance(provenance, Mapping):
        raise ValueError(f"OpenPI server metadata has no {_PROVENANCE_KEY!r} provenance mapping")

    required_runtime = {
        "schema_version": _PROVENANCE_SCHEMA_VERSION,
        "checkpoint_identity_verified": expected_identity.get(
            "checkpoint_identity_verified", False
        ),
        "inference_framework": "jax",
        "jax_backend": "gpu",
        "gpu_required": True,
    }
    required_identity = {key: expected_identity[key] for key in _IDENTITY_KEYS}
    required = {**required_runtime, **required_identity}
    mismatches = []
    for key, expected in required.items():
        actual = provenance.get(key, _MISSING)
        if actual is _MISSING:
            mismatches.append(f"{key}: missing (expected {expected!r})")
        elif not _same_typed_value(actual, expected):
            mismatches.append(
                f"{key}: expected {expected!r} ({type(expected).__name__}), "
                f"got {actual!r} ({type(actual).__name__})"
            )

    jax_version = provenance.get("jax_version")
    if type(jax_version) is not str or not jax_version.strip():
        mismatches.append("jax_version: missing, non-string, or empty")

    devices = provenance.get("jax_devices")
    if not isinstance(devices, list) or not devices:
        mismatches.append("jax_devices: expected a non-empty list containing a GPU device")
    else:
        malformed_devices = [
            index
            for index, device in enumerate(devices)
            if not isinstance(device, Mapping)
            or type(device.get("id")) is not int
            or type(device.get("platform")) is not str
            or not device["platform"]
            or type(device.get("kind")) is not str
            or not device["kind"]
        ]
        if malformed_devices:
            mismatches.append(
                "jax_devices: each device must have integer id and non-empty string "
                f"platform/kind (invalid indexes {malformed_devices!r})"
            )
        elif not any(device["platform"] == "gpu" for device in devices):
            mismatches.append("jax_devices: no GPU device reported")

    if mismatches:
        raise ValueError(f"OpenPI server provenance mismatch: {'; '.join(mismatches)}")
    if shared:
        _serving(provenance.get("serving"))
    return reported


def _serving(value: object) -> None:
    """Require the versioned connection-isolated dynamic batching contract."""
    fixed = {"version": 1, "mode": "batch", "sessions": "connection", "rng": "isolated"}
    if not isinstance(value, Mapping) or set(value) != {*fixed, "max_batch_size", "max_wait_ms"}:
        raise ValueError("shared OpenPI requires versioned session-isolated batch serving metadata")
    if any(not _same_typed_value(value[key], expected) for key, expected in fixed.items()):
        raise ValueError(
            "shared OpenPI requires connection sessions and isolated RNG in batch mode"
        )
    maximum, wait = value["max_batch_size"], value["max_wait_ms"]
    if type(maximum) is not int or maximum < 2:
        raise ValueError("shared OpenPI max_batch_size must be an integer >= 2")
    if type(wait) not in (int, float) or not math.isfinite(wait) or wait < 0:
        raise ValueError("shared OpenPI max_wait_ms must be a finite nonnegative number")


def _call_with_deadline(
    fn: Callable[[], _T],
    timeout_s: float,
    failure: str,
    *,
    progress_probe: Callable[[], None] | None = None,
) -> _T:
    """Run ``fn`` on a daemon thread and raise ``TimeoutError`` past the deadline.

    Daemon on purpose: an abandoned call may stay blocked on the socket
    forever, and it must not keep the process alive at exit.
    """
    outcome: list[_T] = []
    error: list[BaseException] = []

    def run() -> None:
        try:
            outcome.append(fn())
        except BaseException as exc:  # surfaced to the caller below
            error.append(exc)

    worker = threading.Thread(target=run, daemon=True, name="openpi-policy-call")
    worker.start()
    deadline = time.monotonic() + timeout_s
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        worker.join(min(0.1, remaining) if progress_probe is not None else remaining)
        if worker.is_alive() and progress_probe is not None:
            progress_probe()
    if worker.is_alive():
        raise TimeoutError(f"{failure} exceeded {timeout_s}s; call abandoned (no retry)")
    if error:
        raise error[0]
    return outcome[0]


def _close_client(client: Any) -> None:
    """Close a client's underlying socket; the pinned client has no ``close()``."""
    connection = getattr(client, "_ws", None)  # noqa: SLF001 — no public accessor at this pin
    if connection is not None:
        connection.close()


def _positive_finite_timeout(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        normalized = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return normalized


class OpenPIClientPolicy:
    """``VLAPolicy`` implementation delegating to an OpenPI policy server.

    Connects once at construction and reuses the connection for the whole
    run — the server holds the loaded model. Failures are raised to the
    caller, who classifies them (the evaluator's ``SYSTEM_INVALID``); this
    class never retries on its own. Single-consumer by design: ``infer``
    calls are not safe to run concurrently.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int,
        api_key: str | None = None,
        expected: Mapping[str, Any],
        startup_timeout_s: float,
        infer_timeout_s: float,
        startup_probe: Callable[[], None] | None = None,
        accepted_source_revisions: Collection[str] | None = None,
        shared: bool = False,
    ) -> None:
        """Connect only when the server proves the experiment's identity.

        ``expected`` contains fields inside the server's ``alphaapollo``
        metadata envelope, not the outer metadata mapping. Source revision,
        policy config, and public checkpoint identity are required and matched
        type-strictly. Extra experiment-only fields are retained in
        ``provenance`` but are not treated as claims made by the server. A
        managed deployment may provide ``startup_probe`` to fail immediately
        when its owned server process exits during readiness.
        ``accepted_source_revisions`` defaults to this module's LIBERO pin;
        call sites serving another benchmark's fork pass their adapter's pin.
        """
        if type(shared) is not bool:
            raise ValueError("shared must be a bool")
        startup_timeout_s = _positive_finite_timeout(startup_timeout_s, name="startup_timeout_s")
        infer_timeout_s = _positive_finite_timeout(infer_timeout_s, name="infer_timeout_s")
        if startup_probe is not None and not callable(startup_probe):
            raise TypeError("startup_probe must be callable or None")
        expected_identity = _validate_expected_identity(
            expected, accepted_source_revisions=accepted_source_revisions
        )
        # openpi_client stays an optional dependency; importing
        # it lazily keeps module import working without it installed.
        from openpi_client import websocket_client_policy

        self._infer_timeout_s = infer_timeout_s
        self._closed = False
        self._client = None
        self._expected = expected_identity

        # startup_timeout_s is the whole startup bound: it covers every TCP
        # attempt and the metadata handshake together, so each attempt gets
        # only the budget still on the clock, never a fixed slice.
        not_ready = (
            f"OpenPI policy server at {host}:{port} was not ready within {startup_timeout_s}s"
        )
        deadline = time.monotonic() + startup_timeout_s
        while True:
            if startup_probe is not None:
                startup_probe()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(not_ready) from None
            try:
                attempt_timeout = min(0.1 if startup_probe is not None else 5.0, remaining)
                with socket.create_connection((host, port), timeout=attempt_timeout):
                    pass
                break
            except OSError:
                # Poll briefly instead of sleeping away the budget: the server
                # may come up at any moment inside the startup window.
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

        handshake_not_ready = (
            f"OpenPI policy server at {host}:{port} accepted the connection but did not "
            f"complete its metadata handshake within {startup_timeout_s}s"
        )
        # An abandoned handshake may still finish after we gave up; the late
        # client must close itself, or we close it, so no live socket is
        # orphaned by a failed construction.
        gave_up = threading.Event()
        late_clients: list[Any] = []

        def construct() -> Any:
            client = websocket_client_policy.WebsocketClientPolicy(
                host=host, port=port, api_key=api_key
            )
            late_clients.append(client)
            if gave_up.is_set():
                if late_clients and late_clients[-1] is client:
                    late_clients.remove(client)
                    _close_client(client)
                raise TimeoutError(handshake_not_ready)
            return client

        handshake_budget = deadline - time.monotonic()
        if handshake_budget <= 0:
            gave_up.set()
            raise TimeoutError(handshake_not_ready) from None
        try:
            self._client = _call_with_deadline(
                construct,
                handshake_budget,
                "OpenPI policy server handshake",
                progress_probe=startup_probe,
            )
        except BaseException:
            gave_up.set()
            while late_clients:
                _close_client(late_clients.pop())
            raise

        try:
            self._server_metadata = _validate_server_metadata(
                self._client.get_server_metadata(), self._expected, shared=shared
            )
            if startup_probe is not None:
                startup_probe()
        except BaseException:
            # Metadata is part of construction. Any acquisition, conversion,
            # or contract failure rejects the client before inference and
            # releases the socket this incomplete instance already owns.
            self._client, client = None, self._client
            with suppress(Exception):
                _close_client(client)
            raise

    @property
    def provenance(self) -> dict[str, Any]:
        """Identity of what actually serves this policy.

        ``expected`` is what the experiment configuration declared inside the
        ``alphaapollo`` envelope. ``server_reported`` preserves the complete
        metadata frame, including upstream and future additive fields.
        """
        client = self._open_client()
        return {
            "expected": dict(self._expected),
            "server_reported": dict(self._server_metadata),
            "endpoint": client._uri,  # noqa: SLF001 — no public accessor at this pin
            "client": "openpi_client.websocket_client_policy.WebsocketClientPolicy",
        }

    def infer(self, inputs: Mapping[str, Any]) -> Mapping[str, Any]:
        """Delegate one inference to the server, bounded, without retry."""
        client = self._open_client()
        try:
            return _call_with_deadline(
                # Snapshot before crossing to the worker thread, so a caller
                # mutating the mapping mid-call cannot change what is packed.
                lambda: client.infer(dict(inputs)),
                self._infer_timeout_s,
                "OpenPI inference",
            )
        except TimeoutError:
            # The abandoned call may have left a half-read response on the
            # socket, so the connection cannot be trusted again.
            self.close()
            raise

    def close(self) -> None:
        """Close the underlying connection. Idempotent.

        The pinned ``WebsocketClientPolicy`` has no ``close()``; the socket
        it holds is the only cleanup handle. Replace this when a newer pin
        exposes a public one.
        """
        if self._closed:
            return
        self._closed = True
        client, self._client = self._client, None
        if client is not None:
            _close_client(client)

    def _open_client(self) -> Any:
        if self._closed or self._client is None:
            raise RuntimeError("OpenPIClientPolicy is closed")
        return self._client
