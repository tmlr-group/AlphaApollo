"""Model-free replay of a recorded per-step action sequence through one Episode.

Replay feeds recorded native actions to the controller-owned interaction in
order, with no model in the loop. Physics is deterministic for a fixed action
sequence, so replaying one sequence through two launch paths (Apollo's own
launcher and Diana's entry) and comparing the native worker records checks that
a path changes neither the scene, the step accounting nor the native verdict.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alphaapollo.domains.robotics.runtime import RobotAction

__all__ = ["ReplayActions", "ReplayEvaluationMethod", "ReplayRunOutcome", "load_replay_actions"]

# A RoboDojo worker writes one ``actions.jsonl`` row per native step; a scripted
# file holds one ``{"kind", "arguments"}`` action per line.
NATIVE_TRACE = "native_trace"
SCRIPTED = "scripted"


@dataclass(frozen=True, slots=True)
class ReplayActions:
    source_format: str
    sha256: str
    actions: tuple[RobotAction, ...]

    def identity(self) -> dict[str, Any]:
        return {
            "source_format": self.source_format,
            "actions_sha256": self.sha256,
            "action_count": len(self.actions),
        }


@dataclass(frozen=True, slots=True)
class ReplayRunOutcome:
    termination_reason: str
    usage: Mapping[str, int] = field(default_factory=dict)
    evidence: Mapping[str, Any] = field(default_factory=dict)


def _finite_vector(value: object, *, where: str) -> list[float]:
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
        or not value
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
        or not all(math.isfinite(v) for v in value)
    ):
        raise ValueError(f"{where} must be a nonempty list of finite numbers")
    return [float(v) for v in value]


def _native_trace_actions(rows: list[dict[str, Any]]) -> tuple[RobotAction, ...]:
    actions = []
    for index, row in enumerate(rows):
        where = f"actions.jsonl line {index + 1}"
        if row.get("step_id") != index + 1:
            raise ValueError(f"{where}: step_id must be {index + 1}; the trace must be complete")
        if row.get("valid") is not True:
            raise ValueError(f"{where}: only valid executed steps can be replayed")
        values = _finite_vector(row.get("executed_action"), where=f"{where} executed_action")
        actions.append(
            RobotAction(
                kind="joint_position",
                arguments={"values": values},
                provenance={"provider": "replay", "replay_step": index + 1},
            )
        )
    return tuple(actions)


def _scripted_actions(rows: list[dict[str, Any]]) -> tuple[RobotAction, ...]:
    actions = []
    for index, row in enumerate(rows):
        arguments = row.get("arguments", {})
        if not isinstance(row.get("kind"), str) or not isinstance(arguments, Mapping):
            raise ValueError(f"replay line {index + 1} needs a string kind and mapping arguments")
        actions.append(
            RobotAction(
                kind=row["kind"],
                arguments=arguments,
                provenance={"provider": "replay", "replay_step": index + 1},
            )
        )
    return tuple(actions)


def load_replay_actions(path: str | Path, *, expected_sha256: str) -> ReplayActions:
    """Read and verify one replay file; any defect fails before a simulator starts."""

    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"replay file sha256 is {digest}, expected {expected_sha256}")
    rows = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"replay line {number} must be a JSON object")
        rows.append(row)
    if not rows:
        raise ValueError("replay file contains no actions")
    if all("executed_action" in row for row in rows):
        return ReplayActions(NATIVE_TRACE, digest, _native_trace_actions(rows))
    if all("kind" in row and set(row) <= {"kind", "arguments"} for row in rows):
        return ReplayActions(SCRIPTED, digest, _scripted_actions(rows))
    raise ValueError(
        "replay rows must all be RoboDojo worker actions.jsonl rows or all "
        "{kind, arguments} actions"
    )


class ReplayEvaluationMethod:
    """Execute the recorded actions in order until they run out or the Episode ends.

    The Backend oracle still decides the verdict. A native trace is replayed from
    the first native step, so it requires an Episode without controller settling.
    """

    def __init__(self, replay: ReplayActions) -> None:
        if not isinstance(replay, ReplayActions):
            raise TypeError("replay must be ReplayActions")
        self._replay = replay

    def run_episode(self, interaction: Any) -> ReplayRunOutcome:
        if self._replay.source_format == NATIVE_TRACE and interaction.raw_step_origin != 0:
            raise RuntimeError("a native trace replay requires settling_steps=0")
        executed = 0
        for action in self._replay.actions:
            if interaction.terminal or interaction.horizon_exhausted:
                break
            interaction.execute_policy(action)
            executed += 1
        return ReplayRunOutcome(
            termination_reason="completed",
            evidence={
                "replay": {
                    **self._replay.identity(),
                    "executed_actions": executed,
                    "ended_before_trace_end": executed < len(self._replay.actions),
                }
            },
        )

    def close(self) -> None:
        return None
