"""Episode-owned, observation-bound geometry references for explicit act targets.

Only a measurement service issues references. Agents submit opaque ids to the
consumer, never an inline point presented as a server measurement.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Literal

from alphacore.environments.robotics.schemas import PublicRobotObservation


def observation_digest(observation: PublicRobotObservation) -> str:
    """Hash the public snapshot, including timestamp and stored RGB identities.

    Artifact ids are resolver identities, not a claim that this function reads
    or hashes image bytes. No backend metadata or privileged state is inspected.
    """
    if not isinstance(observation, PublicRobotObservation):
        raise TypeError("observation must be PublicRobotObservation")
    public = {
        "schema_version": 1,
        "timestamp": observation.observation_timestamp,
        "views": [
            {
                "name": v.name,
                "role": v.role.value,
                "orientation": None if v.orientation is None else v.orientation.value,
                "artifact_id": v.artifact_ref.id,
                "media_type": v.artifact_ref.type,
            }
            for v in observation.rgb_views
        ],
        "proprioception": None
        if observation.proprioception is None
        else asdict(observation.proprioception),
        "arms": {name: asdict(arm) for name, arm in observation.arms.items()},
    }
    encoded = json.dumps(public, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _finite(value: object, name: str, *, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


@dataclass(frozen=True, slots=True)
class SceneRef:
    """A visible-surface estimate, never an object center or a grasp pose."""

    ref_id: str
    frame: str
    point_m: tuple[float, float, float]
    observation_digest: str
    observation_timestamp: str
    issued_step: int
    uncertainty_m: float
    expires_at_monotonic: float
    cameras: tuple[str, ...]
    method: str
    schema_version: Literal[1] = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SceneRefRegistry:
    """One episode owns this bounded registry; clear it on reset/close.

    The injected clock must be the same monotonic clock used to issue and
    resolve references. Expiry is never evaluated against a client timestamp.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_refs: int = 128) -> None:
        if type(max_refs) is not int or max_refs < 1:
            raise ValueError("max_refs must be positive")
        self._clock = clock
        self._max_refs = max_refs
        self._refs: dict[str, SceneRef] = {}

    def clear(self) -> None:
        self._refs.clear()

    def issue(
        self,
        *,
        observation: PublicRobotObservation,
        frame: str,
        point_m: Sequence[float],
        issued_step: int,
        uncertainty_m: float,
        cameras: Sequence[str],
        method: str,
        ttl_s: float = 5.0,
    ) -> SceneRef:
        if not isinstance(frame, str) or not frame.strip():
            raise ValueError("frame must be declared by the measurement")
        if isinstance(point_m, (str, bytes)) or len(point_m) != 3:
            raise ValueError("point_m must contain three metric coordinates")
        point = tuple(_finite(v, "point_m") for v in point_m)
        if type(issued_step) is not int or issued_step < 0:
            raise ValueError("issued_step must be nonnegative")
        uncertainty = _finite(uncertainty_m, "uncertainty_m", nonnegative=True)
        ttl = _finite(ttl_s, "ttl_s")
        if ttl <= 0:
            raise ValueError("ttl_s must be positive")
        names = tuple(cameras)
        available = {v.name for v in observation.rgb_views}
        if not names or len(set(names)) != len(names) or any(n not in available for n in names):
            raise ValueError("cameras must identify distinct views of this public observation")
        if method not in {"point_depth", "box_surface", "mask_surface", "two_view"}:
            raise ValueError("unsupported SceneRef measurement method")
        if len(names) != (2 if method == "two_view" else 1):
            raise ValueError("measurement method and camera count disagree")
        now = _finite(self._clock(), "monotonic clock")
        digest = observation_digest(observation)
        self._refs = {
            key: ref
            for key, ref in self._refs.items()
            if ref.expires_at_monotonic > now
            and ref.issued_step == issued_step
            and ref.observation_digest == digest
        }
        if len(self._refs) >= self._max_refs:
            raise RuntimeError("SceneRef capacity reached; consume a fresh bounded measurement")
        ref = SceneRef(
            ref_id=secrets.token_urlsafe(24),
            frame=frame,
            point_m=point,
            observation_digest=digest,
            observation_timestamp=observation.observation_timestamp,
            issued_step=issued_step,
            uncertainty_m=uncertainty,
            expires_at_monotonic=now + ttl,
            cameras=names,
            method=method,
        )
        self._refs[ref.ref_id] = ref
        return ref

    def resolve(
        self, ref_id: str, current_public_observation: PublicRobotObservation
    ) -> Mapping[str, Any]:
        if not isinstance(ref_id, str) or ref_id not in self._refs:
            raise ValueError("unknown SceneRef for this episode")
        ref = self._refs[ref_id]
        if _finite(self._clock(), "monotonic clock") >= ref.expires_at_monotonic:
            raise ValueError("SceneRef expired; measure the current observation")
        if observation_digest(current_public_observation) != ref.observation_digest:
            raise ValueError("SceneRef observation changed; measure the current observation")
        return MappingProxyType(ref.to_dict())
