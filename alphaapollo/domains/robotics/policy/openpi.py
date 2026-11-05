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
module uses the official MessagePack codec and WebSocket message protocol,
so the AlphaApollo process never imports the OpenPI JAX runtime.

Startup gets a reachability and handshake deadline, and cleanup is explicit
and idempotent. Each inference runs on a daemon thread with a deadline; a call
that misses it is abandoned, never retried, and the connection is marked
unusable. The transport disables heartbeat expiry during cold JAX compilation.

AlphaApollo's pinned server wrapper adds a versioned ``alphaapollo`` envelope
to the official metadata frame. Construction validates that envelope before
the first inference: the pinned source revision, policy configuration,
operator-supplied checkpoint label, and JAX GPU runtime must all match. The
server must also state that the checkpoint label is not a content attestation.
``provenance`` keeps the complete server frame alongside the experiment's
expected identity.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from typing import Any

from alphaapollo._installed_bootstrap import installed_package
from alphaapollo.domains.robotics.policy.openpi_connection import OpenPIConnection

installed_package("alphacore")

from alphacore.generation.vla.openpi import BoundedOpenPIClient  # noqa: E402

__all__ = ["OpenPIClientPolicy"]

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
    return identity


def _same_typed_value(actual: Any, expected: Any) -> bool:
    """Keep bool/int and other equal-but-different MessagePack types distinct."""
    return type(actual) is type(expected) and actual == expected


def _validate_server_metadata(
    metadata: Any, expected_identity: Mapping[str, Any]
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
        "checkpoint_identity_verified": False,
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
    return reported


class OpenPIClientPolicy(BoundedOpenPIClient):
    """Apply Apollo's pinned experiment identity policy to the Core transport."""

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
    ) -> None:
        super().__init__(
            host=host,
            port=port,
            api_key=api_key,
            expected=expected,
            startup_timeout_s=startup_timeout_s,
            infer_timeout_s=infer_timeout_s,
            startup_probe=startup_probe,
            validate_expected=lambda value: _validate_expected_identity(
                value, accepted_source_revisions=accepted_source_revisions
            ),
            validate_metadata=_validate_server_metadata,
            client_identity="alphaapollo.common.generation.vla.openpi_connection.OpenPIConnection",
            client_factory=OpenPIConnection,
        )


def __getattr__(name: str) -> Any:
    if name in {"_call_with_deadline", "_close_client", "_positive_finite_timeout"}:
        from alphacore.generation.vla import openpi as owner

        return getattr(owner, name)
    raise AttributeError(name)
