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

"""Shared durable events for completed agent-runtime turns.

Successful workflows and exceptional partial runs must write the same event shape.
Keeping the serializer here prevents the typed-error path from becoming a second,
weaker trajectory protocol.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.runtimes.agent_runtime import AgentResult
from alphaapollo.schema import ProvenanceRef, TrajectoryEvent, TrajectoryEventType

__all__ = ["emit_model_turns", "emit_tool_events"]


def emit_model_turns(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    role: str,
    result: AgentResult,
    round_index: int,
    *,
    producer: str,
) -> None:
    """Persist every completed model response in ``result``."""

    provenance = ProvenanceRef(id=producer, version="1")
    for turn in result.turns:
        interaction = {
            "role": role,
            "round": round_index,
            "turn": turn.index,
            "model_input": [dict(message) for message in turn.model_input],
            "model_output": turn.model_output,
            "finish_reason": turn.finish_reason,
            "usage": {
                "prompt_tokens": turn.usage.prompt_tokens,
                "completion_tokens": turn.usage.completion_tokens,
            },
            "tool": (
                None
                if turn.tool is None
                else {
                    "request": dict(turn.tool.request),
                    "response": dict(turn.tool.response) if turn.tool.response else None,
                    "ok": turn.tool.ok,
                    "error": turn.tool.error,
                }
            ),
        }
        blob = store.put_blob(
            json.dumps(interaction, ensure_ascii=False).encode("utf-8"),
            type_="application/vnd.alphaapollo.model-interaction+json",
            created_by=producer,
            provenance=provenance,
        )
        store.append(
            TrajectoryEvent(
                type=TrajectoryEventType.EVIDENCE_ADDED,
                event_id=str(uuid.uuid4()),
                session_id=session_id,
                branch_id=branch_id,
                timestamp=datetime.now(timezone.utc),
                payload=TrajectoryStore.stamp_payload(
                    {
                        "role": role,
                        "round": round_index,
                        "turn": turn.index,
                        "capture_kind": "model_interaction",
                        "finish_reason": turn.finish_reason,
                        "prompt_tokens": turn.usage.prompt_tokens,
                        "completion_tokens": turn.usage.completion_tokens,
                        "has_tool_call": turn.tool is not None,
                        "interaction_ref": blob.model_dump(mode="json"),
                    },
                    source_flags=[],
                ),
                provenance=provenance,
                artifact_refs=[blob],
            )
        )


def emit_tool_events(
    store: TrajectoryStore,
    session_id: str,
    branch_id: str,
    role: str,
    result: AgentResult,
    round_index: int,
    *,
    producer: str,
) -> None:
    """Persist offline tool exchanges when no Environment sink owns them."""

    provenance = ProvenanceRef(id=producer, version="1")
    for turn in result.turns:
        if turn.tool is None:
            continue
        store.append(
            TrajectoryEvent(
                type=(
                    TrajectoryEventType.TOOL_CALLED
                    if turn.tool.ok
                    else TrajectoryEventType.TOOL_FAILED
                ),
                event_id=str(uuid.uuid4()),
                session_id=session_id,
                branch_id=branch_id,
                timestamp=datetime.now(timezone.utc),
                payload=TrajectoryStore.stamp_payload(
                    {
                        "role": role,
                        "round": round_index,
                        "turn": turn.index,
                        "request": dict(turn.tool.request),
                        "response": (dict(turn.tool.response) if turn.tool.response else None),
                        "error": turn.tool.error,
                    },
                    source_flags=[],
                ),
                provenance=provenance,
            )
        )
