# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.


"""Opt-in harness handoff from an idle Agent to the VLA for the rest of an Episode."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from alphaapollo.domains.robotics.environment.projection import format_observation
from alphaapollo.tool_execution.environments import (
    BaseEnvironment,
    EnvironmentContext,
    EnvironmentInitResult,
    EnvironmentTransition,
)

__all__ = ["IdleFallbackEnvironment", "IdleFallbackPolicy"]


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


@dataclass(frozen=True, slots=True)
class IdleFallbackPolicy:
    """Hand off to the VLA after ``max_idle_turns`` consecutive idle Agent turns.

    A turn is idle when it advanced the native Environment by fewer than
    ``min_steps_per_turn`` steps. Only public step accounting is used.
    """

    max_idle_turns: int
    min_steps_per_turn: int

    def __post_init__(self) -> None:
        _positive_int(self.max_idle_turns, name="max_idle_turns")
        _positive_int(self.min_steps_per_turn, name="min_steps_per_turn")


def _turn_steps(transition: EnvironmentTransition) -> tuple[int | None, int | None]:
    execution = transition.metadata.get("robotics_execution")
    turn = execution.get("turn") if isinstance(execution, Mapping) else None
    if not isinstance(turn, Mapping):
        return None, None
    before, after = turn.get("episode_steps_before"), turn.get("episode_steps_after")
    return (
        before if type(before) is int else None,
        after if type(after) is int else None,
    )


def steps_advanced(transition: EnvironmentTransition) -> int:
    """Native steps one Environment turn advanced; unknown counts as zero."""

    before, after = _turn_steps(transition)
    if before is None or after is None:
        return 0
    return max(0, after - before)


class IdleFallbackEnvironment(BaseEnvironment[str, Any]):
    """Count idle Agent turns and let the harness run the VLA to the Episode end.

    After the threshold, consecutive ``vla_act`` chunks with the original
    instruction go through the same Environment path an Agent call takes, until
    the Episode terminates (native terminal or step limit), the deadline has
    passed, or a chunk makes no progress. The Agent's triggering turn is then
    returned as terminal, so no further Agent turn is taken.

    The same handoff runs from :meth:`agent_exited` when the Agent's run ends
    while the Episode is still live, for example after a final turn with no
    tool call, so that early exit does not leave the native Episode unfinished.
    """

    def __init__(
        self,
        environment: BaseEnvironment[str, Any],
        *,
        policy: IdleFallbackPolicy,
        instruction: str,
        max_actions: int,
        deadline_monotonic: float | None,
        session: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not isinstance(policy, IdleFallbackPolicy):
            raise TypeError("policy must be IdleFallbackPolicy")
        self._environment = environment
        self._policy = policy
        self._instruction = instruction
        self._max_actions = _positive_int(max_actions, name="max_actions")
        self._deadline = deadline_monotonic
        self._session = session
        self._clock = clock
        self._agent_turns = 0
        self._idle_turns = 0
        self._done = False
        self._audit: dict[str, Any] = {"taken": False}

    @property
    def audit(self) -> dict[str, Any]:
        return deepcopy(self._audit)

    def tool_specs(self) -> tuple[Any, ...]:
        return self._environment.tool_specs()

    def init(self, context: EnvironmentContext) -> EnvironmentInitResult:
        return self._environment.init(context)

    def step(self, action: Any) -> EnvironmentTransition:
        return self._agent_turn(self._environment.step(action))

    def reject_tool_call(self, action: Any) -> EnvironmentTransition:
        return self._agent_turn(self._environment.reject_tool_call(action))

    def _agent_turn(self, transition: EnvironmentTransition) -> EnvironmentTransition:
        self._agent_turns += 1
        self._done = self._done or transition.done
        if self._done:
            return transition
        if steps_advanced(transition) < self._policy.min_steps_per_turn:
            self._idle_turns += 1
        else:
            self._idle_turns = 0
        if self._idle_turns < self._policy.max_idle_turns:
            return transition
        return self._hand_off(transition)

    def agent_exited(self, reason: str) -> EnvironmentTransition | None:
        """Run the handoff when the Agent's run ends before the Episode does.

        A cancelled or failed process disables handoff, including on a partial
        final turn that the Runtime may still project into the trajectory.
        """

        if reason not in {"final", "truncated"}:
            self._done = True
        if self._done:
            return None
        trigger = {"trigger": "agent_exit", "agent_exit_reason": reason}
        if self._deadline is not None and self._clock() >= self._deadline:
            self._audit = {"taken": False, **trigger, "skipped": "deadline"}
            return None
        audit: dict[str, Any] = {
            "taken": True,
            **trigger,
            "agent_turn": self._agent_turns,
            "idle_turns": self._idle_turns,
            "episode_steps_at_handoff": None,
            "chunks": 0,
            "chunk_max_actions": self._max_actions,
        }
        self._audit = audit
        last, reason_end = self._drive(audit)
        audit["termination_reason"] = reason_end
        return last

    def _chunk_action(self, index: int) -> dict[str, Any]:
        arguments = {"instruction": self._instruction, "max_actions": self._max_actions}
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": f"idle-fallback-{index}",
                    "type": "function",
                    "function": {"name": "vla_act", "arguments": json.dumps(arguments)},
                }
            ],
        }

    def _hand_off(self, transition: EnvironmentTransition) -> EnvironmentTransition:
        _, handoff_steps = _turn_steps(transition)
        audit: dict[str, Any] = {
            "taken": True,
            "trigger": "idle_turns",
            "agent_turn": self._agent_turns,
            "idle_turns": self._idle_turns,
            "episode_steps_at_handoff": handoff_steps,
            "chunks": 0,
            "chunk_max_actions": self._max_actions,
        }
        self._audit = audit
        last, reason = self._drive(audit, transition)
        audit["termination_reason"] = reason
        return self._terminal(transition, last, audit, reason)

    def _drive(
        self,
        audit: dict[str, Any],
        start: EnvironmentTransition | None = None,
    ) -> tuple[EnvironmentTransition | None, str | None]:
        """Step VLA chunks until the Episode ends; end it if a chunk cannot."""

        last = start
        stop = "episode_end"
        while last is None or not last.done:
            if self._deadline is not None and self._clock() >= self._deadline:
                stop = "deadline"
                break
            if audit["chunks"] and steps_advanced(last) == 0:
                stop = "no_progress"
                break
            audit["chunks"] += 1
            last = self._environment.step(self._chunk_action(audit["chunks"]))
            if audit["episode_steps_at_handoff"] is None:
                audit["episode_steps_at_handoff"] = _turn_steps(last)[0]
        audit["episode_steps_end"] = None if last is None else _turn_steps(last)[1]
        audit["stop"] = stop
        done = last is not None and last.done
        reason = last.termination_reason if done else f"idle_fallback_{stop}"
        if not done:
            self._environment.terminate(reason)
        self._done = True
        return last, reason

    def _terminal(
        self,
        transition: EnvironmentTransition,
        last: EnvironmentTransition,
        audit: Mapping[str, Any],
        reason: str | None,
    ) -> EnvironmentTransition:
        """Close the Agent's own turn with the Episode's final public state."""

        payload = deepcopy(last.metadata["observation"])
        # Attribute the reply to the Agent's call while publishing the final state.
        triggering_payload = transition.metadata["observation"]
        for key in ("tool", "planner_text", "agent_claim", "error"):
            if key in triggering_payload:
                payload[key] = deepcopy(triggering_payload[key])
            else:
                payload.pop(key, None)
        # As at every terminal turn, the task verdict stays out of the payload.
        payload.update(
            environment_terminated=True,
            environment_success=None,
            next_action_required=False,
            idle_fallback={
                "taken": True,
                "chunks": audit["chunks"],
                "episode_steps_used": audit["episode_steps_end"],
            },
        )
        metadata = deepcopy(dict(transition.metadata))
        for key in ("episode_steps_used", "turns_used"):
            if key in last.metadata:
                metadata[key] = last.metadata[key]
        metadata.update(
            observation=payload,
            termination_reason=reason,
            idle_fallback=deepcopy(dict(audit)),
        )
        if self._session is not None:
            session = self._session()
            if session is not None:
                metadata["session"] = session.snapshot()
        return EnvironmentTransition(
            observation=format_observation(payload),
            reward=last.reward if last.done else transition.reward,
            done=True,
            success=last.success if last.done else False,
            response_format_valid=transition.response_format_valid,
            env_action_valid=transition.env_action_valid,
            termination_reason=reason,
            metadata=metadata,
        )

    @property
    def records_compaction_summary(self) -> bool:
        return self._environment.records_compaction_summary

    @property
    def compaction_guide(self) -> str | None:
        return getattr(self._environment, "compaction_guide", None)

    def record_compaction_summary(self, summary: str) -> bool:
        return self._environment.record_compaction_summary(summary)

    def project_termination_reason(self, reason: str) -> str:
        return self._environment.project_termination_reason(reason)

    def project_response(self, response: object) -> Any:
        return self._environment.project_response(response)

    def continuation_messages(
        self,
        response: object,
        transition: object,
    ) -> tuple[Mapping[str, Any], ...]:
        return self._environment.continuation_messages(response, transition)

    def terminate(self, reason: str) -> None:
        self._environment.terminate(reason)

    def close(self) -> None:
        self._environment.close()
