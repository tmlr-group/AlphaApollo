"""Append-only public history with immutable, constant-size prefix snapshots."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from alphaapollo.common.artifacts import ArtifactRef


def _encode(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


class _Store:
    def __init__(self, episode: str, start: int):
        self.episode, self.start = episode, start
        self.frames: list[Mapping[str, Any]] = []
        self.refs: list[bytes] = []
        self.lookup: dict[str, int] = {}
        self.sizes = [0]
        self.digests = [
            hashlib.sha256(_encode({"episode_id": episode, "exec_start_idx": start})).hexdigest()
        ]


@dataclass(frozen=True, slots=True)
class Prefix(Sequence):
    """A bounded, read-only history view; later appends cannot change it."""

    source: History
    public: bool = False

    def __post_init__(self):
        if type(self.source) is not History or type(self.public) is not bool:
            raise TypeError("prefix requires a validated History and a boolean projection")

    @property
    def digest(self) -> str:
        return self.source.digest

    def prefix(self, count: int) -> Prefix:
        return Prefix(self.source.prefix(count), self.public)

    def __len__(self) -> int:
        return self.source.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[item] for item in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        frame = self.source._store.frames[index]
        if not self.public:
            return frame
        from alphaapollo.common.execution.robotics.schemas import (
            PublicRobotObservation,
            PublicRobotProprioception,
            PublicRobotRGBView,
            RobotCameraRole,
            RobotImageOrientation,
        )

        values = frame["state"]
        return PublicRobotObservation(
            rgb_views=tuple(
                PublicRobotRGBView(
                    name=role.value,
                    role=role,
                    artifact_ref=self.source.ref(frame[key]),
                    orientation=RobotImageOrientation.RAW,
                )
                for key, role in (
                    ("front", RobotCameraRole.FIXED),
                    ("wrist", RobotCameraRole.WRIST),
                )
            ),
            proprioception=PublicRobotProprioception(
                joint_positions_rad=values[:7], gripper_joint_positions_m=values[7:]
            ),
        )


@dataclass(frozen=True, slots=True, init=False)
class History(Mapping):
    """Public frame channel backed by validated append-only private storage.

    Artifact records are stored as canonical bytes. Returning fresh models
    prevents mutable ArtifactRef fields from rewriting previously recorded data.
    """

    _store: _Store
    count: int

    def __init__(
        self,
        episode_id: str,
        exec_start_idx: int,
        frames: Sequence[Mapping],
        refs: Sequence[ArtifactRef],
    ):
        if not isinstance(episode_id, str) or not episode_id:
            raise ValueError("history episode_id must be nonempty")
        if type(exec_start_idx) is not int or not 0 <= exec_start_idx < len(frames):
            raise ValueError("history exec_start_idx must identify a reset frame")
        object.__setattr__(self, "_store", _Store(episode_id, exec_start_idx))
        object.__setattr__(self, "count", 0)
        updated = self.append(frames, refs)
        object.__setattr__(self, "count", updated.count)

    @classmethod
    def _snapshot(cls, store: _Store, count: int) -> History:
        value = object.__new__(cls)
        object.__setattr__(value, "_store", store)
        object.__setattr__(value, "count", count)
        return value

    @property
    def episode_id(self) -> str:
        return self._store.episode

    @property
    def exec_start_idx(self) -> int:
        return self._store.start

    @property
    def frames(self) -> Prefix:
        return Prefix(self)

    @property
    def refs(self) -> tuple[ArtifactRef, ...]:
        return tuple(
            ArtifactRef.model_validate_json(value)
            for value in self._store.refs[: self._store.sizes[self.count]]
        )

    @property
    def digest(self) -> str:
        return self._store.digests[self.count]

    def ref(self, identifier: str) -> ArtifactRef:
        position = self._store.lookup.get(identifier)
        if position is None or position >= self._store.sizes[self.count]:
            raise ValueError("history artifact is absent from this prefix")
        return ArtifactRef.model_validate_json(self._store.refs[position])

    def prefix(self, count: int) -> History:
        if type(count) is not int or not 0 <= count <= self.count:
            raise ValueError("history prefix count is outside this snapshot")
        return self._snapshot(self._store, count)

    def append(self, frames: Sequence[Mapping], refs: Sequence[ArtifactRef]) -> History:
        if self.count != len(self._store.frames):
            raise ValueError("cannot append to a stale history prefix")
        encoded = dict()
        for ref in refs:
            record = ArtifactRef.model_validate(
                ref.model_dump(mode="json") if isinstance(ref, ArtifactRef) else ref
            )
            if not (record.type or "").startswith("image/") or not record.hash:
                raise ValueError("history references require hashed image artifacts")
            content = _encode(record.model_dump(mode="json"))
            position = self._store.lookup.get(record.id)
            previous = (
                self._store.refs[position] if position is not None else encoded.get(record.id)
            )
            if previous is not None and previous != content:
                raise ValueError("history artifact identity changed")
            encoded[record.id] = content
        parsed = []
        for frame in frames:
            if not isinstance(frame, Mapping) or set(frame) != {"front", "wrist", "state"}:
                raise ValueError("history frame requires front, wrist and state")
            values = frame["state"]
            if not isinstance(values, (tuple, list)) or len(values) != 8:
                raise ValueError("history state must contain eight finite numbers")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise ValueError("history state must contain eight finite numbers")
            item = {"state": tuple(float(value) for value in values)}
            for camera in ("front", "wrist"):
                identifier = frame[camera]
                if not isinstance(identifier, str) or (
                    identifier not in encoded and identifier not in self._store.lookup
                ):
                    raise ValueError("history image is absent from its artifact records")
                item[camera] = identifier
            parsed.append(MappingProxyType(item))
        if not parsed:
            raise ValueError("history append requires frames")
        # Validate the entire append before publishing any new frame.
        for frame in parsed:
            for camera in ("front", "wrist"):
                identifier = frame[camera]
                if identifier not in self._store.lookup:
                    self._store.lookup[identifier] = len(self._store.refs)
                    self._store.refs.append(encoded[identifier])
            payload = {
                "front": frame["front"],
                "wrist": frame["wrist"],
                "state": list(frame["state"]),
            }
            for camera in ("front", "wrist"):
                content = self._store.refs[self._store.lookup[frame[camera]]]
                payload[f"{camera}_ref"] = hashlib.sha256(content).hexdigest()
            self._store.frames.append(frame)
            digest = hashlib.sha256(
                bytes.fromhex(self._store.digests[-1]) + _encode(payload)
            ).hexdigest()
            self._store.digests.append(digest)
            self._store.sizes.append(len(self._store.refs))
        return self._snapshot(self._store, len(self._store.frames))

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "exec_start_idx": self.exec_start_idx,
            "frames": [
                {"front": frame["front"], "wrist": frame["wrist"], "state": list(frame["state"])}
                for frame in self.frames
            ],
        }

    def __len__(self) -> int:
        return 3

    def __iter__(self) -> Iterator[str]:
        return iter(("episode_id", "exec_start_idx", "frames"))

    def __getitem__(self, key):
        return {
            "episode_id": self.episode_id,
            "exec_start_idx": self.exec_start_idx,
            "frames": self.frames,
        }[key]

    def __deepcopy__(self, memo):
        return self
