# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Environment episode recording, capture, sanitization, and read-back.

Public contracts appear in lifecycle order: in-memory episode assembly,
Environment event/capture records, persistence sinks, bounded sanitization, and
typed capture read-back.
"""

from __future__ import annotations

import copy
import json
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from alphaapollo.common.artifacts.schemas import ArtifactRef, ProvenanceRef, require_json_value
from alphaapollo.common.trajectory.episode import EpisodeResult, EpisodeTurn, TrajectoryQuery
from alphaapollo.common.trajectory.schemas import TrajectoryEvent, TrajectoryEventType

if TYPE_CHECKING:
    from alphaapollo.common.environment.base import EnvironmentSession, EnvironmentTransition


_CAPTURE_VERSION = 1
_CAPTURE_MEDIA_TYPE = "application/vnd.alphaapollo.environment-capture+json"
_CAPTURE_PROVENANCE = ProvenanceRef(
    id="common.environment.trajectory_capture",
    version=str(_CAPTURE_VERSION),
)
_REDACTED = "[REDACTED]"
_CAPTURE_CYCLE = "[TRUNCATED: cyclic reference]"
_CAPTURE_DEPTH_LIMIT = "[TRUNCATED: maximum depth exceeded]"
_CAPTURE_NODE_LIMIT = "[TRUNCATED: maximum node count exceeded]"
_MAX_CAPTURE_DEPTH = 64
_MAX_CAPTURE_NODES = 10_000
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


# Episode assembly -----------------------------------------------------------
class EpisodeRecorder:
    """Assemble one ordered episode without owning its loop or stop policy."""

    def __init__(self, episode_id: str) -> None:
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        self._episode_id = episode_id
        self._turns: list[EpisodeTurn] = []
        self._result: EpisodeResult | None = None

    @property
    def turns(self) -> tuple[EpisodeTurn, ...]:
        return tuple(self._turns)

    def record_turn(
        self,
        generation_request: object,
        generation_response: object,
        environment_transition: EnvironmentTransition,
    ) -> EpisodeTurn:
        if self._result is not None:
            raise RuntimeError("episode is already finished")
        if self._turns and self._turns[-1].environment_transition.done:
            raise RuntimeError("cannot record a turn after a terminal transition")
        turn = EpisodeTurn(
            index=len(self._turns),
            generation_request=generation_request,
            generation_response=generation_response,
            environment_transition=environment_transition,
        )
        self._turns.append(turn)
        return turn

    def finish(self, *, final_text: str, termination_reason: str) -> EpisodeResult:
        if self._result is not None:
            raise RuntimeError("episode is already finished")
        self._result = EpisodeResult(
            episode_id=self._episode_id,
            final_text=final_text,
            turns=tuple(self._turns),
            termination_reason=termination_reason,
        )
        return self._result


# Environment capture contracts and sinks -----------------------------------
class EnvironmentEventKind(str, Enum):
    INITIALIZED = "environment_initialized"
    ACTION_RECEIVED = "agent_action_received"
    TOOL_REQUESTED = "tool_request_normalized"
    TOOL_REFUSED = "tool_refused"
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
        copied, traversal_flags = _bounded_capture_copy(self.content)
        object.__setattr__(self, "content", copied)
        if any(not isinstance(ref, ArtifactRef) for ref in self.artifact_refs):
            raise TypeError("capture artifact_refs must contain ArtifactRef values")
        object.__setattr__(self, "artifact_refs", tuple(self.artifact_refs))
        if any(not isinstance(flag, str) or not flag.strip() for flag in self.contamination_flags):
            raise ValueError("capture contamination_flags must be non-empty strings")
        object.__setattr__(
            self,
            "contamination_flags",
            tuple(sorted(set(self.contamination_flags).union(traversal_flags))),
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
            raise TypeError("TrajectoryEnvironmentEventSink requires append/put_blob/get_blob")
        self._store = store

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
        capture: EnvironmentCapture | None = None,
    ) -> None:
        sanitized_payload, payload_flags, payload_redactions = sanitize_capture_value(payload or {})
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
                    id="common.environment.default_environment",
                    version="1",
                ),
                artifact_refs=artifact_refs,
            )
        )


# Capture sanitization -------------------------------------------------------
def build_capture_envelope(
    session: EnvironmentSession,
    capture: EnvironmentCapture,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    sanitized, detected_flags, redactions = sanitize_capture_value(capture.content)
    flags = tuple(sorted(set(detected_flags).union(capture.contamination_flags)))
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
    visited_nodes = 0

    def truncate(flag: str, path: str, sentinel: str) -> str:
        flags.add(flag)
        redactions.append(path)
        return sentinel

    def visit(item: Any, path: str, depth: int, ancestors: frozenset[int]) -> Any:
        nonlocal visited_nodes
        visited_nodes += 1
        if visited_nodes > _MAX_CAPTURE_NODES:
            return truncate("capture_node_limit", path, _CAPTURE_NODE_LIMIT)
        if depth > _MAX_CAPTURE_DEPTH:
            return truncate("capture_depth_limit", path, _CAPTURE_DEPTH_LIMIT)
        if isinstance(item, Mapping):
            identity = id(item)
            if identity in ancestors:
                return truncate("capture_cycle", path, _CAPTURE_CYCLE)
            child_ancestors = ancestors.union((identity,))
            sanitized: dict[str, Any] = {}
            for raw_key, raw_value in item.items():
                if visited_nodes >= _MAX_CAPTURE_NODES:
                    flags.add("capture_node_limit")
                    redactions.append(path)
                    break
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
                    sanitized[raw_key] = visit(
                        raw_value,
                        f"{path}.{raw_key}",
                        depth + 1,
                        child_ancestors,
                    )
            return sanitized
        if isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in ancestors:
                return truncate("capture_cycle", path, _CAPTURE_CYCLE)
            child_ancestors = ancestors.union((identity,))
            sanitized_items: list[Any] = []
            for index, child in enumerate(item):
                if visited_nodes >= _MAX_CAPTURE_NODES:
                    sanitized_items.append(
                        truncate("capture_node_limit", path, _CAPTURE_NODE_LIMIT)
                    )
                    break
                sanitized_items.append(visit(child, f"{path}[{index}]", depth + 1, child_ancestors))
            return sanitized_items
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

    result = visit(value, "$.content", 0, frozenset())
    require_json_value(result, path="$.capture.content")
    return result, tuple(sorted(flags)), tuple(sorted(set(redactions)))


def ensure_safe_environment_input(value: Any) -> None:
    """Fail closed before evaluator-only material can enter the model loop."""

    protected_paths = _protected_environment_input_paths(value)
    if protected_paths:
        raise SensitiveEnvironmentInputError(
            "environment input contains protected material at " + ", ".join(protected_paths)
        )


def _bounded_capture_copy(value: Any) -> tuple[Any, tuple[str, ...]]:
    """Copy capture content without allowing hostile graphs to break persistence."""

    flags: set[str] = set()
    visited_nodes = 0

    def visit(item: Any, depth: int, ancestors: frozenset[int]) -> Any:
        nonlocal visited_nodes
        visited_nodes += 1
        if visited_nodes > _MAX_CAPTURE_NODES:
            flags.add("capture_node_limit")
            return _CAPTURE_NODE_LIMIT
        if depth > _MAX_CAPTURE_DEPTH:
            flags.add("capture_depth_limit")
            return _CAPTURE_DEPTH_LIMIT
        if isinstance(item, Mapping):
            identity = id(item)
            if identity in ancestors:
                flags.add("capture_cycle")
                return _CAPTURE_CYCLE
            child_ancestors = ancestors.union((identity,))
            copied: dict[Any, Any] = {}
            for raw_key, raw_value in item.items():
                if visited_nodes >= _MAX_CAPTURE_NODES:
                    flags.add("capture_node_limit")
                    break
                copied[copy.deepcopy(raw_key)] = visit(raw_value, depth + 1, child_ancestors)
            return copied
        if isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in ancestors:
                flags.add("capture_cycle")
                return _CAPTURE_CYCLE
            child_ancestors = ancestors.union((identity,))
            copied_items: list[Any] = []
            for child in item:
                if visited_nodes >= _MAX_CAPTURE_NODES:
                    flags.add("capture_node_limit")
                    copied_items.append(_CAPTURE_NODE_LIMIT)
                    break
                copied_items.append(visit(child, depth + 1, child_ancestors))
            return copied_items
        return copy.deepcopy(item)

    copied = visit(value, 0, frozenset())
    require_json_value(copied, path="$.capture.content")
    return copied, tuple(sorted(flags))


def _protected_environment_input_paths(value: Any) -> tuple[str, ...]:
    """Find structural secrets while allowing ordinary free-form problem text."""

    protected: set[str] = set()

    def visit(item: Any, path: str, depth: int, ancestors: frozenset[int]) -> None:
        if depth > _MAX_CAPTURE_DEPTH:
            protected.add(path)
            return
        if isinstance(item, Mapping):
            identity = id(item)
            if identity in ancestors:
                protected.add(path)
                return
            child_ancestors = ancestors.union((identity,))
            for raw_key, raw_value in item.items():
                if not isinstance(raw_key, str):
                    protected.add(path)
                    continue
                child_path = f"{path}.{raw_key}"
                normalized = _normalize_key(raw_key)
                if normalized in _GROUND_TRUTH_KEYS or normalized in _SECRET_KEYS:
                    protected.add(child_path)
                    continue
                # Problem statements are untrusted free-form text. Heuristic phrases
                # in that field are redacted from durable capture, not treated as
                # proof that evaluator-only data crossed the structural boundary.
                if path == "$.model_input" and normalized == "content":
                    continue
                visit(raw_value, child_path, depth + 1, child_ancestors)
            return
        if isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in ancestors:
                protected.add(path)
                return
            child_ancestors = ancestors.union((identity,))
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]", depth + 1, child_ancestors)
            return
        if isinstance(item, str) and (_GROUND_TRUTH_TEXT.search(item) or _SECRET_TEXT.search(item)):
            protected.add(path)

    visit(value, "$", 0, frozenset())
    return tuple(sorted(protected))


def _normalize_key(key: str) -> str:
    return "".join(character for character in key.lower() if character.isalnum())


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


# Typed capture read-back ----------------------------------------------------
class EnvironmentTrajectoryError(ValueError):
    """Raised when an Environment capture cannot be safely replayed."""


@dataclass(frozen=True, slots=True)
class EnvironmentCaptureRecord:
    kind: EnvironmentCaptureKind
    session_id: str
    branch_id: str
    actor: str
    round_index: int
    step_index: int
    content: Any
    redactions: tuple[str, ...]
    contamination_flags: tuple[str, ...]
    event_id: str
    sequence: int
    artifact_ref: ArtifactRef

    def __post_init__(self) -> None:
        content = copy.deepcopy(self.content)
        require_json_value(content, path="$.content")
        object.__setattr__(self, "content", content)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "session_id": self.session_id,
            "branch_id": self.branch_id,
            "actor": self.actor,
            "round_index": self.round_index,
            "step_index": self.step_index,
            "content": copy.deepcopy(self.content),
            "redactions": list(self.redactions),
            "contamination_flags": list(self.contamination_flags),
            "event_id": self.event_id,
            "sequence": self.sequence,
            "artifact_ref": self.artifact_ref.model_dump(mode="json"),
        }


@dataclass(frozen=True, slots=True)
class EnvironmentReplayStep:
    round_index: int
    step_index: int
    model_outputs: tuple[EnvironmentCaptureRecord, ...]
    tool_requests: tuple[EnvironmentCaptureRecord, ...]
    tool_results: tuple[EnvironmentCaptureRecord, ...]
    observations: tuple[EnvironmentCaptureRecord, ...]
    final_outputs: tuple[EnvironmentCaptureRecord, ...]


@dataclass(frozen=True, slots=True)
class EnvironmentTrajectoryView:
    session_id: str
    branch_id: str | None
    records: tuple[EnvironmentCaptureRecord, ...]

    def records_of(
        self,
        kind: EnvironmentCaptureKind,
    ) -> tuple[EnvironmentCaptureRecord, ...]:
        return tuple(record for record in self.records if record.kind is kind)

    def export_json(self) -> list[dict[str, Any]]:
        """Return a detached JSON-compatible view for Learning or inspection."""
        return [record.to_dict() for record in self.records]

    def replay_steps(self) -> tuple[EnvironmentReplayStep, ...]:
        by_step: dict[tuple[int, int], list[EnvironmentCaptureRecord]] = {}
        for record in self.records:
            if record.kind is EnvironmentCaptureKind.MODEL_INPUT:
                continue
            by_step.setdefault(
                (record.round_index, record.step_index),
                [],
            ).append(record)
        steps: list[EnvironmentReplayStep] = []
        for round_index, step_index in sorted(by_step):
            records = by_step[(round_index, step_index)]
            steps.append(
                EnvironmentReplayStep(
                    round_index=round_index,
                    step_index=step_index,
                    model_outputs=_select(records, EnvironmentCaptureKind.MODEL_OUTPUT),
                    tool_requests=_select(records, EnvironmentCaptureKind.TOOL_REQUEST),
                    tool_results=tuple(
                        record
                        for record in records
                        if record.kind
                        in {
                            EnvironmentCaptureKind.TOOL_RESPONSE,
                            EnvironmentCaptureKind.TOOL_ERROR,
                        }
                    ),
                    observations=_select(
                        records,
                        EnvironmentCaptureKind.ENVIRONMENT_OBSERVATION,
                    ),
                    final_outputs=_select(
                        records,
                        EnvironmentCaptureKind.FINAL_OUTPUT,
                    ),
                )
            )
        return tuple(steps)


class EnvironmentTrajectoryReader:
    """Resolve and validate Environment capture artifacts from Common records."""

    def __init__(self, store: TrajectoryCaptureReader) -> None:
        if not isinstance(store, TrajectoryCaptureReader):
            raise TypeError("EnvironmentTrajectoryReader requires read_events/get_blob")
        self._store = store

    def read_session(
        self,
        session_id: str,
        *,
        branch_id: str | None = None,
        actor: str | None = None,
        exclude_contaminated: bool = False,
    ) -> EnvironmentTrajectoryView:
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")
        events = self._store.read_events(
            TrajectoryQuery(
                session_id=session_id,
                branch_id=branch_id,
                exclude_contaminated=exclude_contaminated,
            )
        )
        records: list[EnvironmentCaptureRecord] = []
        for event in events:
            capture_ref_value = event.payload.get("capture_ref")
            if capture_ref_value is None:
                continue
            try:
                ref = ArtifactRef.model_validate(capture_ref_value)
            except Exception as exc:
                raise EnvironmentTrajectoryError(
                    f"event {event.event_id} has invalid capture_ref"
                ) from exc
            if not any(
                candidate.id == ref.id and candidate.hash == ref.hash
                for candidate in event.artifact_refs
            ):
                raise EnvironmentTrajectoryError(
                    f"event {event.event_id} capture_ref is not attached to the event"
                )
            try:
                envelope = json.loads(self._store.get_blob(ref).decode("utf-8"))
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise EnvironmentTrajectoryError(
                    f"event {event.event_id} capture artifact is unreadable"
                ) from exc
            record = _record_from_envelope(event, ref, envelope)
            if actor is None or record.actor == actor:
                records.append(record)
        records.sort(key=lambda record: record.sequence)
        return EnvironmentTrajectoryView(
            session_id=session_id,
            branch_id=branch_id,
            records=tuple(records),
        )


def _record_from_envelope(
    event: Any,
    ref: ArtifactRef,
    envelope: Any,
) -> EnvironmentCaptureRecord:
    if not isinstance(envelope, dict) or envelope.get("capture_version") != 1:
        raise EnvironmentTrajectoryError(
            f"event {event.event_id} uses an unsupported capture envelope"
        )
    try:
        kind = EnvironmentCaptureKind(envelope["kind"])
        session_id = envelope["session_id"]
        branch_id = envelope["branch_id"]
        actor = envelope["actor"]
        round_index = envelope["round_index"]
        step_index = envelope["step_index"]
        content = envelope["content"]
        redactions = tuple(envelope.get("redactions", ()))
        source_flags = tuple(envelope.get("source_contamination_flags", ()))
    except (KeyError, TypeError, ValueError) as exc:
        raise EnvironmentTrajectoryError(
            f"event {event.event_id} has a malformed capture envelope"
        ) from exc
    if (
        session_id != event.session_id
        or branch_id != event.branch_id
        or actor != event.payload.get("actor")
        or round_index != event.payload.get("round_index")
        or step_index != event.payload.get("step_index")
        or kind.value != event.payload.get("capture_kind")
    ):
        raise EnvironmentTrajectoryError(
            f"event {event.event_id} capture metadata does not match its envelope"
        )
    expected_flags = tuple(sorted(ref.contamination_flags))
    payload_flags = tuple(sorted(event.payload.get("capture_contamination_flags", ())))
    expected_status = "redacted" if expected_flags else "captured"
    if (
        payload_flags != expected_flags
        or event.payload.get("capture_status") != expected_status
        or (expected_flags and not redactions and not source_flags)
    ):
        raise EnvironmentTrajectoryError(
            f"event {event.event_id} capture redaction metadata is inconsistent"
        )
    if event.sequence is None:
        raise EnvironmentTrajectoryError(f"event {event.event_id} has no replay sequence")
    if (
        not isinstance(session_id, str)
        or not isinstance(branch_id, str)
        or not isinstance(actor, str)
        or isinstance(round_index, bool)
        or not isinstance(round_index, int)
        or round_index < 0
        or isinstance(step_index, bool)
        or not isinstance(step_index, int)
        or any(not isinstance(path, str) for path in redactions)
        or any(not isinstance(flag, str) for flag in source_flags)
    ):
        raise EnvironmentTrajectoryError(f"event {event.event_id} has invalid capture field types")
    return EnvironmentCaptureRecord(
        kind=kind,
        session_id=session_id,
        branch_id=branch_id,
        actor=actor,
        round_index=round_index,
        step_index=step_index,
        content=content,
        redactions=redactions,
        contamination_flags=tuple(ref.contamination_flags),
        event_id=event.event_id,
        sequence=event.sequence,
        artifact_ref=ref,
    )


def _select(
    records: list[EnvironmentCaptureRecord],
    kind: EnvironmentCaptureKind,
) -> tuple[EnvironmentCaptureRecord, ...]:
    return tuple(record for record in records if record.kind is kind)
