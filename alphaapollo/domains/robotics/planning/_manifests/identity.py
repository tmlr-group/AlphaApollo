# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Location-free run manifests and episode/plan digest helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.planning._manifests.schema import (
    REQUESTED_SCOPES,
    ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION,
    canonical_json,
)
from alphaapollo.reasoning._immutable import _freeze_json_mapping
from alphaapollo.records._json import _thaw_json

_MANIFEST_SECTIONS = (
    "profile",
    "dataset",
    "evaluator",
    "schedule",
    "adapter",
    "deployment",
    "backend",
    "method",
)
_MANIFEST_FORBIDDEN_KEYS = frozenset(
    {
        "api_key",
        "api_key_env",
        "artifact_root",
        "base_url",
        "checkpoint",
        "checkpoint_locator",
        "credential",
        "credentials",
        "cwd",
        "directory",
        "endpoint",
        "host",
        "hostname",
        "location",
        "output_directory",
        "password",
        "path",
        "port",
        "secret",
        "token",
        "uri",
        "url",
        "workdir",
        "working_directory",
    }
)
_MANIFEST_FORBIDDEN_KEY_SUFFIXES = (
    "_credential",
    "_credentials",
    "_directory",
    "_endpoint",
    "_host",
    "_location",
    "_locator",
    "_password",
    "_path",
    "_port",
    "_secret",
    "_token",
    "_uri",
    "_url",
)


def validate_location_free_identity(value: object, *, path: str) -> None:
    """Reject fields and values that cannot enter a persisted run identity."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized_key = key.strip().lower().replace("-", "_")
            if normalized_key in _MANIFEST_FORBIDDEN_KEYS or normalized_key.endswith(
                _MANIFEST_FORBIDDEN_KEY_SUFFIXES
            ):
                raise ValueError(
                    f"RunManifest must not persist location or credential field {path}.{key}"
                )
            validate_location_free_identity(item, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            validate_location_free_identity(item, path=f"{path}[{index}]")
    elif isinstance(value, str) and (
        value.startswith(("/", "~/", "file://"))
        or "://" in value
        or (len(value) >= 3 and value[1] == ":" and value[2] in {"/", "\\"})
    ):
        raise ValueError(f"RunManifest must not persist location value {path}")


@dataclass(frozen=True, slots=True)
class RoboticsRunManifest:
    """Resolved, location-free identity fixed before the first robot reset."""

    requested_scope: str
    profile: Mapping[str, Any]
    dataset: Mapping[str, Any]
    evaluator: Mapping[str, Any]
    schedule: Mapping[str, Any]
    adapter: Mapping[str, Any]
    deployment: Mapping[str, Any]
    backend: Mapping[str, Any]
    method: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.requested_scope not in REQUESTED_SCOPES:
            raise ValueError("RunManifest requested_scope must be 'diagnostic' or 'formal'")
        for name in _MANIFEST_SECTIONS:
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"RunManifest {name} must be a mapping")
            frozen = _freeze_json_mapping(value, where=f"RunManifest.{name}")
            validate_location_free_identity(frozen, path=f"$.{name}")
            object.__setattr__(self, name, frozen)

    @property
    def method_identity(self) -> str:
        payload = {
            "profile": _thaw_json(self.profile),
            "dataset": _thaw_json(self.dataset),
            "adapter": _thaw_json(self.adapter),
            "deployment": _thaw_json(self.deployment),
            "backend": _thaw_json(self.backend),
            "method": _thaw_json(self.method),
        }
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()

    def to_json(self) -> dict[str, Any]:
        return {
            "run_manifest_schema_version": ROBOTICS_RUN_MANIFEST_SCHEMA_VERSION,
            "requested_scope": self.requested_scope,
            **{name: _thaw_json(getattr(self, name)) for name in _MANIFEST_SECTIONS},
            "method_identity": self.method_identity,
        }

    @property
    def digest(self) -> str:
        return hashlib.sha256(canonical_json(self.to_json()).encode("utf-8")).hexdigest()


def robot_episode_fingerprint(episode: Mapping[str, Any]) -> str | None:
    """Hash a complete private Episode mapping in its historical JSON form."""

    if not isinstance(episode, Mapping):
        return None
    try:
        # Preserve historical ASCII-escaped JSON encoding for episode fingerprints.
        encoded = json.dumps(
            episode,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def robot_episode_plan_digest(episodes: Sequence[Mapping[str, Any]]) -> str:
    """Bind planned inputs before deployment resolves runtime identities."""

    payload = [
        {
            key: value
            for key, value in episode.items()
            if key not in {"run_manifest_digest", "driver_identity", "formal_scope"}
        }
        for episode in episodes
    ]
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
