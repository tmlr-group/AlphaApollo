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

"""Environment event sinks backed by the shared trajectory contract."""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from alphaapollo.common.environment.session import EnvironmentSession
from alphaapollo.common.trajectory import TrajectorySink
from alphaapollo.schema import ProvenanceRef, TrajectoryEvent, TrajectoryEventType
from alphaapollo.schema.json_value import require_json_value


class EnvironmentEventKind(str, Enum):
    INITIALIZED = "environment_initialized"
    ACTION_RECEIVED = "agent_action_received"
    TOOL_REQUESTED = "tool_request_normalized"
    PREFLIGHT_FAILED = "preflight_failed"
    EXECUTION_COMPLETED = "tool_execution_completed"
    OBSERVATION_EMITTED = "observation_emitted"
    TERMINATED = "environment_terminated"
    FAILED = "environment_failed"
    CLOSED = "environment_closed"


@runtime_checkable
class EnvironmentEventSink(Protocol):
    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
    ) -> None: ...


class NullEnvironmentEventSink:
    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
    ) -> None:
        return None


@dataclass(frozen=True, slots=True)
class RecordedEnvironmentEvent:
    kind: EnvironmentEventKind
    session: dict[str, Any]
    payload: dict[str, Any]


class RecordingEnvironmentEventSink:
    def __init__(self) -> None:
        self.events: list[RecordedEnvironmentEvent] = []

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
    ) -> None:
        copied = copy.deepcopy(payload or {})
        require_json_value(copied, path="$.payload")
        self.events.append(
            RecordedEnvironmentEvent(
                kind=kind,
                session=session.snapshot(),
                payload=copied,
            )
        )


class TrajectoryEnvironmentEventSink:
    """Map environment events onto the existing 16-value event vocabulary."""

    def __init__(self, sink: TrajectorySink) -> None:
        self._sink = sink

    def emit(
        self,
        kind: EnvironmentEventKind,
        session: EnvironmentSession,
        payload: dict[str, Any] | None = None,
    ) -> None:
        body = copy.deepcopy(payload or {})
        require_json_value(body, path="$.payload")
        body["environment_event"] = kind.value
        body["actor"] = session.actor
        body["step_index"] = session.step_index
        event_type = TrajectoryEventType.EVIDENCE_ADDED
        if kind is EnvironmentEventKind.EXECUTION_COMPLETED:
            event_type = (
                TrajectoryEventType.TOOL_CALLED
                if body.get("ok") is True
                else TrajectoryEventType.TOOL_FAILED
            )
        elif kind is EnvironmentEventKind.PREFLIGHT_FAILED:
            event_type = TrajectoryEventType.TOOL_FAILED
        self._sink.append(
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
            )
        )


__all__ = [
    "EnvironmentEventKind",
    "EnvironmentEventSink",
    "NullEnvironmentEventSink",
    "RecordedEnvironmentEvent",
    "RecordingEnvironmentEventSink",
    "TrajectoryEnvironmentEventSink",
]
