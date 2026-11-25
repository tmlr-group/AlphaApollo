"""Versioned plural tool-turn results and faithful continuation assembly."""

from __future__ import annotations

from dataclasses import dataclass

from alphaapollo.tool_execution.environments.default.bridge import ToolBridgeResult


class ToolTurnExecutionError(RuntimeError):
    """Infrastructure/protocol failure: no continuation is safe."""


@dataclass(frozen=True, slots=True)
class ToolTurnResult(ToolBridgeResult):
    invocations: tuple[ToolBridgeResult, ...] = ()
    requested_calls: int = 0
    charged_calls: int = 0
    stream_limit: int = 1024
    observation_limit: int = 65536

    def __post_init__(self):
        ToolBridgeResult.__post_init__(self)
        if any(
            getattr(self, name) is not None
            for name in ("model_output", "request", "response", "error", "record", "refusal_code")
        ):
            raise ValueError("a plural turn cannot contain singular result fields")
        if (
            not isinstance(self.invocations, tuple)
            or not self.invocations
            or not all(
                isinstance(item, ToolBridgeResult)
                and not isinstance(item, ToolTurnResult)
                and item.is_tool_call
                for item in self.invocations
            )
        ):
            raise TypeError("a turn requires nonempty singular invocation results")
        if (
            type(self.requested_calls) is not int
            or self.requested_calls != len(self.invocations)
            or type(self.charged_calls) is not int
            or self.charged_calls not in (0, self.requested_calls)
            or type(self.stream_limit) is not int
            or self.stream_limit < 1
            or type(self.observation_limit) is not int
            or self.observation_limit < 1024
        ):
            raise ValueError("invalid tool turn budget or observation limit")

    @property
    def is_tool_call(self):
        return True

    @property
    def attempted(self):
        return any(item.attempted for item in self.invocations)

    def observation_payload(self, *, feedback_mode="differentiated", max_stream_bytes=1024):
        max_stream_bytes = (
            self.stream_limit
            if max_stream_bytes is None
            else min(max_stream_bytes, self.stream_limit)
        )
        return {
            "tool_invocations_schema_version": 2,
            "tool_invocations": [
                item.observation_payload(
                    feedback_mode=feedback_mode, max_stream_bytes=max_stream_bytes
                )
                for item in self.invocations
            ],
        }


def turn_continuation(assistant, transition):
    rows = transition.metadata["tool_invocations"]
    calls = assistant.get("tool_calls", [])
    if [c.get("id") for c in calls] != [r["call_id"] for r in rows]:
        raise ToolTurnExecutionError("tool continuation identity mismatch")
    return (
        assistant,
        *(
            {
                "role": "tool",
                "tool_call_id": row["call_id"],
                "content": ToolBridgeResult.format_observation(row["observation"]),
            }
            for row in rows
        ),
    )
