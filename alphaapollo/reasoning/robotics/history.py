# Copyright 2026 TMLR Group
# Licensed under the Apache License, Version 2.0.

"""Schema-v6 conditioning history tables and constant-size observation references.

The runtime History owns frame validation and the incremental digest. Evidence
stores its final table once, then validates each observed prefix without
materializing all cumulative histories. This module never handles v5 traces.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from alphaapollo.common.execution.robotics.history import History
from alphaapollo.common.execution.robotics.schemas import (
    RobotObservation,
    RobotResetResult,
    RobotTransition,
    to_public_robot_observation,
)
from alphaapollo.reasoning._immutable import _thaw_json


def reference(history: History) -> dict[str, Any]:
    return {
        "episode_id": history.episode_id,
        "exec_start_idx": history.exec_start_idx,
        "count": history.count,
        "digest": history.digest,
    }


def observation(value: RobotObservation) -> dict[str, Any]:
    state = value.state
    if not isinstance(state, Mapping) or "public_history" not in state:
        return value.to_dict()
    history = state["public_history"]
    if not isinstance(history, History):
        raise TypeError("RoboMME evidence requires a validated History")
    return {
        "state": {
            **{key: _thaw_json(item) for key, item in state.items() if key != "public_history"},
            "public_history": reference(history),
        },
        "artifact_refs": [ref.model_dump(mode="json") for ref in value.artifact_refs],
        "timestamp": value.timestamp,
        "backend_metadata": _thaw_json(value.backend_metadata),
    }


def transition(value: RobotResetResult | RobotTransition | None) -> dict[str, Any] | None:
    if value is None:
        return None
    payload = {"observation": observation(value.observation), "info": _thaw_json(value.info)}
    if isinstance(value, RobotTransition):
        payload.update(
            steps_used=value.steps_used,
            terminated=value.terminated,
            truncated=value.truncated,
            success=value.success,
            termination_reason=value.termination_reason,
        )
    return payload


def table(result: Any) -> dict[str, Any] | None:
    latest = None
    records = [result.reset]
    records.extend(action.transition for action in result.actions)
    records.extend(attempt.transition for attempt in result.action_attempts)
    for record in records:
        if record is None or not isinstance(record.observation.state, Mapping):
            continue
        history = record.observation.state.get("public_history")
        if not isinstance(history, History):
            continue
        if latest is None or history.count > latest.count:
            latest = history
    if latest is None:
        return None
    return {
        **reference(latest),
        "frames": [_thaw_json(frame) for frame in latest.frames],
        "artifacts": [ref.model_dump(mode="json") for ref in latest.refs],
    }


def projection(value: Mapping[str, Any]) -> dict[str, Any] | None:
    """Project just the current sensors; retain the already checked prefix reference."""
    if set(value) != {"state", "artifact_refs", "timestamp", "backend_metadata"}:
        return None
    state = value.get("state")
    if not isinstance(state, Mapping):
        return None
    prefix = state.get("public_history")
    if not isinstance(prefix, Mapping) or set(prefix) != {
        "episode_id",
        "exec_start_idx",
        "count",
        "digest",
    }:
        return None
    try:
        raw = RobotObservation(
            state={key: item for key, item in state.items() if key != "public_history"},
            artifact_refs=value["artifact_refs"],
            timestamp=value["timestamp"],
            backend_metadata=value["backend_metadata"],
        )
        public = to_public_robot_observation(raw)
        # Import locally to avoid a serializer/validator module cycle.
        from alphaapollo.reasoning.robotics.manifests import _public_observation_payload

        payload = _public_observation_payload(public)
        payload.update(
            history=dict(prefix),
            episode_id=prefix["episode_id"],
            exec_start_idx=prefix["exec_start_idx"],
        )
        return payload
    except (KeyError, TypeError, ValueError):
        return None


def validate(evidence: Mapping[str, Any]) -> bool:
    """Validate every recorded prefix and its current frame in linear space."""
    stored = evidence.get("history")
    reset = evidence.get("reset")
    records = []
    if isinstance(reset, Mapping):
        records.append((reset.get("observation"), 0))
    for key in ("actions", "action_attempts"):
        for action in evidence[key]:
            if not isinstance(action, Mapping):
                return False
            item = action.get("transition")
            if isinstance(item, Mapping):
                records.append((item.get("observation"), item.get("steps_used")))
    if stored is None:
        return (
            not records
            and not evidence["driver_attempts"]
            and evidence["result"]["validity"] != "VALID"
        )
    if not isinstance(stored, Mapping) or set(stored) != {
        "episode_id",
        "exec_start_idx",
        "count",
        "digest",
        "frames",
        "artifacts",
    }:
        return False
    try:
        history = History(
            stored["episode_id"], stored["exec_start_idx"], stored["frames"], stored["artifacts"]
        )
        if not _matches({key: stored[key] for key in reference(history)}, reference(history)):
            return False
        if history.episode_id != evidence["episode"]["episode_id"]:
            return False
        artifacts = {ref["id"]: ref for ref in stored["artifacts"]}
        if len(artifacts) != len(stored["artifacts"]):
            return False
        maximum = 0
        for raw, steps in records:
            if not isinstance(raw, Mapping) or type(steps) is not int or steps < 0:
                return False
            public = projection(raw)
            if public is None:
                return False
            count = history.exec_start_idx + 1 + steps
            if count > history.count:
                return False
            expected = reference(history.prefix(count))
            if not _matches(public["history"], expected):
                return False
            refs = raw["artifact_refs"]
            if len(refs) != 2 or any(
                not isinstance(ref, Mapping) or artifacts.get(ref.get("id")) != ref for ref in refs
            ):
                return False
            frame = history.frames[count - 1]
            sensors = public["proprioception"]
            if not isinstance(sensors, Mapping):
                return False
            if sensors.get("joint_positions_rad") != list(frame["state"][:7]) or sensors.get(
                "gripper_joint_positions_m"
            ) != list(frame["state"][7:]):
                return False
            views = public["rgb_views"]
            if len(views) != 2 or {
                view["role"]: view["image_handle"]["artifact_id"] for view in views
            } != {"fixed_camera": frame["front"], "wrist_camera": frame["wrist"]}:
                return False
            maximum = max(maximum, count)
        for key in ("actions", "action_attempts"):
            for action in evidence[key]:
                if not _inference(action.get("action"), history):
                    return False
        for attempt in evidence["driver_attempts"]:
            if not isinstance(attempt, Mapping):
                return False
            decision = attempt.get("decision")
            if decision is None:
                continue
            request = attempt.get("request")
            if not isinstance(decision, Mapping) or not isinstance(request, Mapping):
                return False
            current = request.get("observation")
            prefix = current.get("history") if isinstance(current, Mapping) else None
            if not isinstance(prefix, Mapping) or not isinstance(decision.get("actions"), list):
                return False
            for action in decision["actions"]:
                if not _inference(action, history, count=prefix.get("count")):
                    return False
        return maximum == history.count
    except (KeyError, TypeError, ValueError, IndexError):
        return False


def _matches(value: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    return set(value) == set(expected) and all(
        type(value[key]) is type(item) and value[key] == item for key, item in expected.items()
    )


def _inference(action: object, history: History, *, count: int | None = None) -> bool:
    if not isinstance(action, Mapping):
        return False
    provenance = action.get("provenance")
    if not isinstance(provenance, Mapping) or provenance.get("model") != "mme_vla_suite":
        return True
    inference = provenance.get("inference")
    inputs = inference.get("input") if isinstance(inference, Mapping) else None
    if not isinstance(inputs, Mapping):
        return False
    frames = inputs.get("history_frames")
    if type(frames) is not int or not history.exec_start_idx < frames <= history.count:
        return False
    if count is not None and (type(count) is not int or count != frames):
        return False
    expected = reference(history.prefix(frames))
    return _matches(
        {
            "episode_id": inputs.get("episode_id"),
            "exec_start_idx": inputs.get("exec_start_idx"),
            "count": frames,
            "digest": inputs.get("history_sha256"),
        },
        expected,
    )
