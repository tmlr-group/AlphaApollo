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

"""Environment audit events and governed full-content capture."""

from __future__ import annotations

import copy
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.environment.session import EnvironmentSession
from alphaapollo.common.trajectory import TrajectoryQuery
from alphaapollo.schema import (
    ArtifactRef,
    ProvenanceRef,
    TrajectoryEvent,
    TrajectoryEventType,
)
from alphaapollo.schema.json_value import require_json_value

_CAPTURE_VERSION = 1
_CAPTURE_MEDIA_TYPE = "application/vnd.alphaapollo.environment-capture+json"
_CAPTURE_PROVENANCE = ProvenanceRef(
    id="common.environment.trajectory_capture",
    version=str(_CAPTURE_VERSION),
)
_REDACTED = "[REDACTED]"
_GROUND_TRUTH_KEYS = frozenset(
    {
        "gold",
        "groundtruth",
        "expectedanswer",
        "referenceanswer",
        "answerkey",
        "evaluatoronlyanswer",
        "evaluatoranswer",
    }
)
_SECRET_KEYS = frozenset(
    {
        "apikey",
        "authorization",
        "authtoken",
        "accesstoken",
        "bearertoken",
        "clientsecret",
        "credential",
        "password",
        "privatekey",
        "refreshtoken",
        "secret",
        "sessionkey",
        "token",
        "awssecretaccesskey",
    }
)
_GROUND_TRUTH_TEXT = re.compile(
    r"(?i)\b(?:ground[_ -]?truth[\w-]*|expected[_ -]?answer|reference[_ -]?answer|"
    r"answer[_ -]?key|evaluator[_ -]?(?:only[_ -]?)?answer|gold)\s*[:=]"
)
_SECRET_TEXT = re.compile(
    r"(?i)\b(?:api[_ -]?key|authorization|auth[_ -]?token|access[_ -]?token|"
    r"bearer[_ -]?token|client[_ -]?secret|credential|password|private[_ -]?key|"
    r"refresh[_ -]?token|session[_ -]?key|aws[_ -]?secret[_ -]?access[_ -]?key)"
    r"\s*[:=]\s*\S+"
)


class EnvironmentEventKind(str, Enum):
    INITIALIZED = "environment_initialized"
    ACTION_RECEIVED = "agent_action_received"
    TOOL_REQUESTED = "tool_request_normalized"
    PREFLIGHT_FAILED = "preflight_failed"
    EXECUTION_ATTEMPTED = "tool_execution_attempted"
    EXECUTION_COMPLETED = "tool_execution_completed"
    OBSERVATION_EMITTED = "observation_emitted"
    TERMINATED = "environment_terminated"
    FAILED = "environment_failed"
    CLOSED = "environment_closed"


class EnvironmentCaptureKind(str, Enum):
    MODEL_INPUT = "model_input"
    MODEL_OUTPUT = "model_output"
    TOOL_REQUEST = "tool_request"
    TOOL_RESPONSE = "tool_response"
    TOOL_ERROR = "tool_error"
    ENVIRONMENT_OBSERVATION = "environment_observation"
    FINAL_OUTPUT = "final_output"


class SensitiveEnvironmentInputError(ValueError):
    """Raised when evaluator-only or credential material reaches Environment input."""


@dataclass(frozen=True, slots=True)
class EnvironmentCapture:
    """Full interaction content to offload into a governed artifact."""

    kind: EnvironmentCaptureKind
    content: Any
    artifact_refs: tuple[ArtifactRef, ...] = ()
    contamination_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        copied = copy.deepcopy(self.content)
        require_json_value(copied, path="$.capture.content")
        object.__setattr__(self, "content", copied)
        if any(not isinstance(ref, ArtifactRef) for ref in self.artifact_refs):
            raise TypeError("capture artifact_refs must contain ArtifactRef values")
        object.__setattr__(self, "artifact_refs", tuple(self.artifact_refs))
        if any(
            not isinstance(flag, str) or not flag.strip()
            for flag in self.contamination_flags
        ):
            raise ValueError("capture contamination_flags must be non-empty strings")
        object.__setattr__(
            self,
            "contamination_flags",
            tuple(sorted(set(self.contamination_flags))),
        )


@runtime_checkable
class EnvironmentEventSink(Protocol):
    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
        capture: EnvironmentCapture | None = None,
    ) -> None: ...


@runtime_checkable
class TrajectoryCaptureReader(Protocol):
    def get_blob(self, ref: ArtifactRef) -> bytes: ...

    def read_events(
        self,
        query: TrajectoryQuery | None = None,
    ) -> list[TrajectoryEvent]: ...


@runtime_checkable
class TrajectoryCaptureStore(TrajectoryCaptureReader, Protocol):
    def append(self, event: TrajectoryEvent) -> TrajectoryEvent: ...

    def put_blob(
        self,
        content: bytes,
        *,
        type_: str,
        created_by: str,
        provenance: ProvenanceRef | None = None,
        contamination_flags: list[str] | None = None,
    ) -> ArtifactRef: ...


class NullEnvironmentEventSink:
    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        return None


@dataclass(frozen=True, slots=True)
class RecordedEnvironmentEvent:
    kind: EnvironmentEventKind
    session: dict[str, Any]
    payload: dict[str, Any]
    capture: dict[str, Any] | None = None


class RecordingEnvironmentEventSink:
    """In-memory sink that applies the same redaction policy as persistence."""

    def __init__(self) -> None:
        self.events: list[RecordedEnvironmentEvent] = []

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        copied, _, _ = sanitize_capture_value(payload or {})
        if not isinstance(copied, dict):
            raise TypeError("environment event payload must remain an object")
        envelope = None
        if capture is not None:
            envelope, _ = build_capture_envelope(session, capture)
        self.events.append(
            RecordedEnvironmentEvent(
                kind=kind,
                session=session.snapshot(),
                payload=copied,
                capture=envelope,
            )
        )


class TrajectoryEnvironmentEventSink:
    """Persist ordered audit metadata plus hash-bound full interaction artifacts."""

    def __init__(self, store: TrajectoryCaptureStore) -> None:
        if not isinstance(store, TrajectoryCaptureStore):
            raise TypeError(
                "TrajectoryEnvironmentEventSink requires append/put_blob/get_blob"
            )
        self._store = store

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        sanitized_payload, payload_flags, payload_redactions = sanitize_capture_value(
            payload or {}
        )
        if not isinstance(sanitized_payload, dict):
            raise TypeError("environment event payload must remain an object")
        body = sanitized_payload
        body["environment_event"] = kind.value
        body["actor"] = session.actor
        body["round_index"] = session.round_index
        body["step_index"] = session.step_index

        event_flags = set(payload_flags)
        if payload_redactions:
            body["payload_redactions"] = list(payload_redactions)
        artifact_refs: list[ArtifactRef] = []
        if capture is not None:
            envelope, flags = build_capture_envelope(session, capture)
            content = _canonical_json(envelope)
            ref = self._store.put_blob(
                content,
                type_=_CAPTURE_MEDIA_TYPE,
                created_by="common.environment.trajectory_capture",
                provenance=_CAPTURE_PROVENANCE,
                contamination_flags=list(flags),
            )
            artifact_refs.append(ref)
            known_refs = {(ref.id, ref.hash)}
            artifact_refs.extend(
                candidate
                for candidate in capture.artifact_refs
                if (candidate.id, candidate.hash) not in known_refs
            )
            body["capture_kind"] = capture.kind.value
            body["capture_ref"] = ref.model_dump(mode="json")
            body["capture_status"] = "redacted" if flags else "captured"
            if flags:
                body["capture_contamination_flags"] = list(flags)
                event_flags.update(flags)
        if event_flags:
            body["contamination_flags"] = sorted(event_flags)

        event_type = TrajectoryEventType.EVIDENCE_ADDED
        if kind is EnvironmentEventKind.EXECUTION_COMPLETED:
            event_type = (
                TrajectoryEventType.TOOL_CALLED
                if body.get("ok") is True
                else TrajectoryEventType.TOOL_FAILED
            )
        elif kind is EnvironmentEventKind.PREFLIGHT_FAILED:
            event_type = TrajectoryEventType.TOOL_FAILED
        self._store.append(
            TrajectoryEvent(
                type=event_type,
                event_id=uuid.uuid4().hex,
                session_id=session.session_id,
                branch_id=session.branch_id,
                timestamp=datetime.now(timezone.utc),
                payload=body,
                provenance=ProvenanceRef(
                    id="common.environment.agent_environment",
                    version="1",
                ),
                artifact_refs=artifact_refs,
            )
        )


def build_capture_envelope(
    session: EnvironmentSession,
    capture: EnvironmentCapture,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    sanitized, detected_flags, redactions = sanitize_capture_value(capture.content)
    flags = tuple(
        sorted(set(detected_flags).union(capture.contamination_flags))
    )
    envelope = {
        "capture_version": _CAPTURE_VERSION,
        "kind": capture.kind.value,
        "session_id": session.session_id,
        "branch_id": session.branch_id,
        "actor": session.actor,
        "round_index": session.round_index,
        "step_index": session.step_index,
        "content": sanitized,
        "redactions": list(redactions),
        "source_contamination_flags": list(capture.contamination_flags),
    }
    require_json_value(envelope, path="$.capture")
    return envelope, flags


def sanitize_capture_value(
    value: Any,
) -> tuple[Any, tuple[str, ...], tuple[str, ...]]:
    """Recursively redact evaluator-only and credential-shaped values."""

    flags: set[str] = set()
    redactions: list[str] = []

    def visit(item: Any, path: str) -> Any:
        if isinstance(item, Mapping):
            sanitized: dict[str, Any] = {}
            for raw_key, raw_value in item.items():
                if not isinstance(raw_key, str):
                    flags.add("unsafe_non_string_key")
                    redactions.append(path)
                    continue
                normalized = _normalize_key(raw_key)
                if normalized in _GROUND_TRUTH_KEYS:
                    flags.add("ground_truth")
                    redactions.append(f"{path}.{raw_key}")
                    sanitized[raw_key] = _REDACTED
                elif normalized in _SECRET_KEYS:
                    flags.add("credential")
                    redactions.append(f"{path}.{raw_key}")
                    sanitized[raw_key] = _REDACTED
                else:
                    sanitized[raw_key] = visit(raw_value, f"{path}.{raw_key}")
            return sanitized
        if isinstance(item, (list, tuple)):
            return [visit(child, f"{path}[{index}]") for index, child in enumerate(item)]
        if isinstance(item, str):
            matched_flags: list[str] = []
            if _GROUND_TRUTH_TEXT.search(item):
                matched_flags.append("ground_truth")
            if _SECRET_TEXT.search(item):
                matched_flags.append("credential")
            if matched_flags:
                flags.update(matched_flags)
                redactions.append(path)
                return _REDACTED
        return copy.deepcopy(item)

    result = visit(value, "$.content")
    require_json_value(result, path="$.capture.content")
    return result, tuple(sorted(flags)), tuple(sorted(set(redactions)))


def ensure_safe_environment_input(value: Any) -> None:
    """Fail closed before evaluator-only material can enter the model loop."""

    _, flags, redactions = sanitize_capture_value(value)
    if flags:
        raise SensitiveEnvironmentInputError(
            "environment input contains protected material at "
            + ", ".join(redactions)
        )


def _normalize_key(key: str) -> str:
    return "".join(character for character in key.lower() if character.isalnum())


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


__all__ = [
    "EnvironmentCapture",
    "EnvironmentCaptureKind",
    "EnvironmentEventKind",
    "EnvironmentEventSink",
    "NullEnvironmentEventSink",
    "RecordedEnvironmentEvent",
    "RecordingEnvironmentEventSink",
    "SensitiveEnvironmentInputError",
    "TrajectoryCaptureReader",
    "TrajectoryCaptureStore",
    "TrajectoryEnvironmentEventSink",
    "build_capture_envelope",
    "ensure_safe_environment_input",
    "sanitize_capture_value",
]
