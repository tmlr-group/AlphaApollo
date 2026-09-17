# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Official RoboMME MME-VLA history protocol over the existing VLAPolicy transport.

The pinned policy performs its own image resize, normalization, and absolute
action conversion. This adapter preserves native RGB and sends the official
reset, pack_buffer, and inference messages. It never steps an environment.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Any

import numpy as np

from alphaapollo.common.execution.robotics import (
    PublicRobotObservation,
    RobotAction,
    RobotCameraRole,
    RobotEvidenceError,
    RobotImageOrientation,
    RobotProtocolError,
)
from alphaapollo.common.execution.robotics.history import History, Prefix
from alphaapollo.common.generation.vla.adapters._openpi import (
    ArtifactLoader,
    numeric_vector,
    validate_openpi_actions,
    validated_policy_provenance,
)
from alphaapollo.common.generation.vla.base import VLAPolicy
from alphaapollo.common.generation.vla.result import VLAResult

POLICY_REVISION = "ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b"
HISTORY_CONFIG = "perceptual-framesamp-modul"
POLICY_SEED = 7


@dataclass(frozen=True, slots=True)
class RoboMMEAdapterIdentity:
    schema_version: int = 1
    provider: str = "openpi"
    model_type: str = "mme_vla_suite"
    openpi_source_revision: str = POLICY_REVISION
    policy_config: str = "mme_vla_suite"
    native_action_chunk_size: int = 20
    native_action_dim: int = 8
    # Native sensor sizes are preserved; the pinned server owns resizing.
    source_image_size: int = 0
    policy_image_size: int = 224
    adapter_revision: str = "alphaapollo-robomme-mme-v1"
    history_config: str = HISTORY_CONFIG
    policy_seed: int = POLICY_SEED
    image_transform_revision: str = f"mme@{POLICY_REVISION}:native_rgb+server_transforms"
    action_extraction_revision: str = f"mme@{POLICY_REVISION}:absolute_joint_targets_8d"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ROBOMME_MME_ADAPTER_IDENTITY = RoboMMEAdapterIdentity()


class RoboMMEAdapter:
    """One run-scoped adapter; the service leases its policy to this connection.

    Consecutive episode IDs reset policy memory and RNG before adding history.
    History is cumulative and immutable: previously consumed frames must remain
    an identical ordered prefix. Uncertain calls permanently quarantine this
    adapter; its run owner closes the transport, without stopping the service.
    """

    def __init__(self, *, policy: VLAPolicy, load_artifact: ArtifactLoader) -> None:
        if not isinstance(policy, VLAPolicy) or not callable(load_artifact):
            raise TypeError("RoboMMEAdapter requires a VLAPolicy and artifact loader")
        self._provenance = validated_policy_provenance(
            getattr(policy, "provenance", None),
            source_revision=POLICY_REVISION,
            policy_config="mme_vla_suite",
            model_type="mme_vla_suite",
            error_type=ValueError,
            benchmark_name="RoboMME",
        )
        reported = self._provenance["server_reported"]["alphaapollo"]
        required = {
            "policy_seed": POLICY_SEED,
            "history_config": HISTORY_CONFIG,
            "exclusive_session": True,
            "reset_ack": True,
        }
        for key, expected in required.items():
            if type(reported.get(key)) is not type(expected) or reported.get(key) != expected:
                raise ValueError(f"RoboMME server capability {key} must equal {expected!r}")
        self._policy = policy
        self._load = load_artifact
        self._lock = threading.Lock()
        self._fatal: BaseException | None = None
        self._episode: str | None = None
        self._seen: set[str] = set()
        self._count = 0
        self._digest: str | None = None
        self._start: int | None = None

    def infer(self, *, observation: PublicRobotObservation, prompt: str) -> VLAResult:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("MME-VLA permits one inference at a time")
        try:
            if self._fatal is not None:
                raise RuntimeError("MME-VLA adapter is quarantined; no retry") from self._fatal
            return self._infer(observation, prompt)
        except Exception as exc:
            self._fatal = self._fatal or exc
            raise
        finally:
            self._lock.release()

    def _infer(self, observation: PublicRobotObservation, prompt: str) -> VLAResult:
        if not isinstance(observation, PublicRobotObservation):
            raise TypeError("observation must be PublicRobotObservation")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RobotProtocolError("prompt must be nonempty")
        history = observation.history
        if not history or not observation.episode_id or observation.exec_start_idx is None:
            raise RobotProtocolError(
                "RoboMME requires complete public history and episode identity"
            )
        channel = self._history(observation)
        new_episode = observation.episode_id != self._episode
        if new_episode:
            if observation.episode_id in self._seen:
                raise RobotProtocolError("Cannot resume an earlier RoboMME episode")
            consumed = 0
        else:
            consumed = self._count
            if (
                observation.exec_start_idx != self._start
                or len(history) < consumed
                or channel.prefix(consumed).digest != self._digest
            ):
                raise RobotProtocolError("RoboMME history was truncated, reordered, or rewritten")
        # Decode and validate all inputs before mutating the remote policy.
        frames = [self._encode(frame) for frame in history[consumed:]]
        current = frames[-1] if frames else self._encode(observation)
        buffer = None
        if frames:
            buffer = {
                "images": np.stack([frame[0] for frame in frames])[:, None],
                "state": np.stack([frame[2] for frame in frames]).astype(np.float32),
                "add_buffer": True,
                "exec_start_idx": observation.exec_start_idx if new_episode else 0,
            }
        if new_episode:
            self._ack({"reset": True}, "reset_finished")
            self._episode = observation.episode_id
            self._seen.add(observation.episode_id)
            self._start = observation.exec_start_idx
        if buffer is not None:
            self._ack(buffer, "add_buffer_finished")
        self._count = len(history)
        self._digest = channel.digest
        output = self._policy.infer(
            {
                "observation/image": current[0],
                "observation/wrist_image": current[1],
                "observation/state": current[2],
                "prompt": prompt,
            }
        )
        actions, output_evidence = validate_openpi_actions(
            output,
            action_dim=8,
            chunk_size=20,
            error_type=RobotProtocolError,
        )
        evidence = {
            "schema_version": 1,
            "adapter": ROBOMME_MME_ADAPTER_IDENTITY.to_dict(),
            "policy": self._provenance,
            "input": {
                "episode_id": observation.episode_id,
                "history_frames": len(history),
                "buffer_frames": len(frames),
                "exec_start_idx": observation.exec_start_idx,
                "reset_acknowledged": new_episode,
                "history_sha256": channel.digest,
            },
            "output": output_evidence,
        }
        return VLAResult(
            actions=tuple(
                RobotAction(
                    kind="continuous",
                    arguments={"values": row.tolist()},
                    provenance={
                        "provider": "openpi",
                        "model": "mme_vla_suite",
                        "chunk_index": index,
                        "inference": evidence,
                    },
                )
                for index, row in enumerate(actions)
            ),
            provider="openpi",
            model="mme_vla_suite",
            metadata=evidence,
        )

    def _ack(self, inputs: Mapping[str, Any], key: str) -> None:
        response = self._policy.infer(inputs)
        if not isinstance(response, Mapping) or response.get(key) is not True:
            raise RobotProtocolError(f"MME-VLA did not acknowledge {key}; no retry")

    def _history(self, observation: PublicRobotObservation) -> Any:
        history = observation.history
        if type(history) is Prefix and history.public:
            if history.digest != observation.history_digest:
                raise RobotProtocolError("RoboMME public history digest mismatch")
            return history
        # Manually constructed public DTOs remain supported. Production backend
        # projections carry the shared, validated prefix and take the O(1) path.
        frames = []
        refs = {}
        for frame in history:
            front, wrist = self._views(frame)
            self._state(frame)
            state = frame.proprioception
            frames.append(
                {
                    "front": front.artifact_ref.id,
                    "wrist": wrist.artifact_ref.id,
                    "state": [*state.joint_positions_rad, state.gripper_joint_positions_m[0]],
                }
            )
            for view in (front, wrist):
                refs[view.artifact_ref.id] = view.artifact_ref
        return History(
            observation.episode_id, observation.exec_start_idx, frames, tuple(refs.values())
        )

    def _views(self, observation: PublicRobotObservation) -> tuple[Any, Any]:
        selected = []
        for role in (RobotCameraRole.FIXED, RobotCameraRole.WRIST):
            views = [view for view in observation.rgb_views if view.role == role]
            if len(views) != 1:
                raise RobotProtocolError(f"RoboMME requires one {role.value} view")
            view = views[0]
            if view.artifact_ref.id != view.artifact_ref.hash:
                raise RobotEvidenceError("RoboMME image identity must equal its content hash")
            if view.orientation not in (RobotImageOrientation.RAW, RobotImageOrientation.UPRIGHT):
                raise RobotProtocolError("RoboMME images must preserve native orientation")
            selected.append(view)
        return tuple(selected)

    def _state(self, observation: PublicRobotObservation) -> np.ndarray:
        state = observation.proprioception
        if state is None or state.gripper_joint_positions_m is None:
            raise RobotProtocolError("RoboMME requires joint and gripper proprioception")
        joints = numeric_vector(
            state.joint_positions_rad, shape=(7,), path="joints", error_type=RobotProtocolError
        )
        values = np.asarray([*joints, state.gripper_joint_positions_m[0]], dtype=np.float32)
        if not np.isfinite(values).all():
            raise RobotProtocolError("RoboMME state must remain finite in float32")
        return values

    def _encode(
        self, observation: PublicRobotObservation
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        front, wrist = self._views(observation)
        return self._image(front), self._image(wrist), self._state(observation)

    def _image(self, view: Any) -> np.ndarray:
        from PIL import Image

        ref = view.artifact_ref
        content = self._load(ref)
        if not isinstance(content, bytes):
            raise RobotEvidenceError("RoboMME image loader must return bytes")
        digest = hashlib.sha256(content).hexdigest()
        if ref.hash != digest or ref.id != digest:
            raise RobotEvidenceError("RoboMME RGB content hash mismatch")
        try:
            with Image.open(BytesIO(content)) as image:
                if image.format != "PNG" or image.mode != "RGB":
                    raise RobotEvidenceError("RoboMME requires RGB PNG artifacts")
                return np.array(image, copy=True)
        except RobotEvidenceError:
            raise
        except Exception as exc:
            raise RobotEvidenceError("RoboMME RGB cannot be decoded") from exc
