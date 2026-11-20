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
from alphaapollo.records.values import _thaw_json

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
    # A native trace keeps the case it was recorded for: the prepared case and the
    # worker's verified ``evaluation_case`` from its ``reset.json``.
    recording: Mapping[str, Any] | None = None

    def identity(self) -> dict[str, Any]:
        identity = {
            "source_format": self.source_format,
            "actions_sha256": self.sha256,
            "action_count": len(self.actions),
        }
        if self.recording is not None:
            identity["case_id"] = self.recording["case"].get("case_id")
            identity["recording_sha256"] = hashlib.sha256(
                json.dumps(self.recording, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
        return identity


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


def _recording(trace: Path) -> dict[str, Any]:
    """Find the recording's case.json and reset.json beside the trace or its worker dir.

    ``replay_compare freeze`` writes all three into one directory; a worker
    episode keeps ``case.json`` one level above ``worker/``.
    """

    def find(name: str, *places: Path) -> dict[str, Any]:
        for place in places:
            if (place / name).is_file():
                value = json.loads((place / name).read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    return value
        raise ValueError(f"a native trace needs its recording's {name} beside it")

    folder = trace.resolve().parent
    case = find("case.json", folder, folder.parent).get("case")
    evaluation_case = find("reset.json", folder).get("metadata", {}).get("evaluation_case")
    if not isinstance(case, dict) or not isinstance(evaluation_case, dict):
        raise ValueError("the recording's case.json/reset.json lack the case identity")
    if evaluation_case.get("case_id") != case.get("case_id"):
        raise ValueError("the recording's case.json and reset.json name different cases")
    return {"case": case, "evaluation_case": evaluation_case}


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
        return ReplayActions(
            NATIVE_TRACE, digest, _native_trace_actions(rows), _recording(Path(path))
        )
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
        if self._replay.source_format == NATIVE_TRACE:
            if interaction.raw_step_origin != 0:
                raise RuntimeError("a native trace replay requires settling_steps=0")
            native = _thaw_json(interaction.reset.info).get("native_reset") or {}
            live = (native.get("metadata") or {}).get("evaluation_case")
            if live != self._replay.recording["evaluation_case"]:
                raise RuntimeError(
                    "the replay trace was recorded for a different case: "
                    f"{self._replay.recording['case'].get('case_id')!r}"
                )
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
