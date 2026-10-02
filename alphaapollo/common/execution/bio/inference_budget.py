"""Reserve and settle the candidate-cell budget of one STATE episode."""

from __future__ import annotations

import fcntl
import json
import math
import os
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from alphaapollo.common.execution.tools.bio.tool_executor import StateBudgetExceeded


@dataclass(frozen=True, slots=True)
class AdaptiveVCBudget:
    """Coordinator-owned limits for one adaptive STATE episode."""

    total_candidate_cells: int
    max_state_calls: int
    max_cells_per_candidate: int
    seed_schedule: tuple[int, ...]
    call_policy: Literal["exact", "up_to"] = "exact"

    def __post_init__(self) -> None:
        if self.call_policy not in ("exact", "up_to"):
            raise ValueError("call_policy must be exact or up_to")
        for name, value in (
            ("total_candidate_cells", self.total_candidate_cells),
            ("max_state_calls", self.max_state_calls),
            ("max_cells_per_candidate", self.max_cells_per_candidate),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            len(self.seed_schedule) != self.max_state_calls
            or any(
                isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
                for seed in self.seed_schedule
            )
            or len(set(self.seed_schedule)) != len(self.seed_schedule)
        ):
            raise ValueError(
                "seed_schedule must contain one unique non-negative seed per STATE call"
            )

    def validate_episode(
        self,
        *,
        candidates: Sequence[str],
        cells_per_candidate: int,
        state_rounds: int,
    ) -> None:
        if self.max_state_calls != state_rounds:
            raise ValueError("max_state_calls must equal the total STATE rounds, including scout")
        scout_cost = len(candidates) * cells_per_candidate
        required_followups = state_rounds - 1 if self.call_policy == "exact" else 0
        minimum_episode_cost = scout_cost + required_followups * cells_per_candidate
        if minimum_episode_cost > self.total_candidate_cells:
            raise ValueError("total_candidate_cells cannot cover scout plus one batch per round")
        if cells_per_candidate > self.max_cells_per_candidate:
            raise ValueError("max_cells_per_candidate cannot cover one inference quantum")
        remaining_capacity = (
            len(candidates)
            * ((self.max_cells_per_candidate - cells_per_candidate) // cells_per_candidate)
            * cells_per_candidate
        )
        if remaining_capacity < required_followups * cells_per_candidate:
            raise ValueError("per-candidate caps cannot cover one batch per Agent round")


class AdaptiveVCBudgetLedger:
    """Persist reservations so separate MCP processes share one inference budget."""

    def __init__(
        self,
        path: Path,
        *,
        budget: AdaptiveVCBudget,
        candidates: Sequence[str],
        cells_per_candidate: int,
    ) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(f"{self.path.suffix}.lock")
        self._budget = budget
        self._candidates = tuple(candidates)
        self._candidate_set = frozenset(self._candidates)
        self._quantum = cells_per_candidate
        if (
            not self._candidates
            or len(self._candidate_set) != len(self._candidates)
            or any(not isinstance(item, str) or not item.strip() for item in self._candidates)
        ):
            raise ValueError("candidates must be unique non-empty strings")
        if (
            isinstance(cells_per_candidate, bool)
            or not isinstance(cells_per_candidate, int)
            or cells_per_candidate < 1
        ):
            raise ValueError("cells_per_candidate must be a positive integer")

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path.touch(mode=0o600, exist_ok=True)
        with self._locked():
            if self.path.exists():
                raise FileExistsError(f"adaptive VC budget ledger already exists: {self.path}")
            self._write(
                {
                    "schema_version": 1,
                    "budget": self._budget_mapping(),
                    "candidates": list(self._candidates),
                    "cells_per_candidate": self._quantum,
                    "calls": [],
                }
            )

    def reserve(self, call_id: str, candidate_ids: Sequence[str]) -> dict[str, Any]:
        selected = tuple(candidate_ids)
        if (
            not selected
            or len(set(selected)) != len(selected)
            or not set(selected).issubset(self._candidate_set)
        ):
            raise ValueError("allocation must contain unique frozen candidates")
        with self._locked():
            state = self._read()
            self._validate_state(state)
            calls = state["calls"]
            if any(call["call_id"] == call_id for call in calls):
                raise ValueError("STATE call_id has already consumed budget")
            index = len(calls)
            if index >= self._budget.max_state_calls:
                raise StateBudgetExceeded("STATE call budget is exhausted")
            cost = len(selected) * self._quantum
            if self._used_cells(calls) + cost > self._budget.total_candidate_cells:
                raise StateBudgetExceeded("STATE candidate-cell budget is exhausted")
            per_candidate = self._candidate_cells(calls)
            if any(
                per_candidate[candidate] + self._quantum > self._budget.max_cells_per_candidate
                for candidate in selected
            ):
                raise StateBudgetExceeded("STATE per-candidate cell budget is exhausted")
            record = {
                "call_index": index,
                "call_id": call_id,
                "candidate_ids": list(selected),
                "cells_per_candidate": self._quantum,
                "candidate_cells": cost,
                "seed": self._budget.seed_schedule[index],
                "status": "reserved",
            }
            calls.append(record)
            self._write(state)
            return dict(record)

    def complete(
        self,
        call_id: str,
        *,
        effects: Mapping[str, float],
        predicted_cells_artifact_id: str,
        evidence_artifact_id: str,
        elapsed_ms: int | None,
    ) -> dict[str, Any]:
        with self._locked():
            state = self._read()
            record = self._reserved_call(state, call_id)
            if set(effects) != set(record["candidate_ids"]) or any(
                not math.isfinite(float(value)) for value in effects.values()
            ):
                raise ValueError("completed STATE effects must cover the reservation")
            record.update(
                status="completed",
                effects={
                    candidate: float(effects[candidate]) for candidate in record["candidate_ids"]
                },
                predicted_cells_artifact_id=predicted_cells_artifact_id,
                evidence_artifact_id=evidence_artifact_id,
                elapsed_ms=elapsed_ms,
            )
            self._write(state)
            return self._snapshot(state)

    def fail(self, call_id: str) -> None:
        with self._locked():
            state = self._read()
            record = self._reserved_call(state, call_id)
            record["status"] = "failed"
            self._write(state)

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            state = self._read()
            self._validate_state(state)
            return self._snapshot(state)

    @property
    def call_policy(self) -> str:
        return self._budget.call_policy

    def validate_completion(self) -> dict[str, Any]:
        """Never grade an unfinished/failed inference, even when early stopping is allowed."""
        snapshot = self.snapshot()
        calls = snapshot["calls"]
        if (
            not calls
            or any(call["status"] != "completed" for call in calls)
            or (self.call_policy == "exact" and len(calls) != self._budget.max_state_calls)
        ):
            raise RuntimeError("STATE forward rounds did not complete; no evaluation is released")
        return snapshot

    def _snapshot(self, state: Mapping[str, Any]) -> dict[str, Any]:
        calls = state["calls"]
        completed = [call for call in calls if call["status"] == "completed"]
        evidence: dict[str, dict[str, Any]] = {}
        for candidate in self._candidates:
            values = [
                call["effects"][candidate] for call in completed if candidate in call["effects"]
            ]
            if values:
                evidence[candidate] = {
                    "effect_mean": statistics.fmean(values),
                    "effect_std": statistics.pstdev(values),
                    "observations": len(values),
                    "sampled_cells": len(values) * self._quantum,
                }
        used = self._used_cells(calls)
        remaining_cells = self._budget.total_candidate_cells - used
        remaining_calls = self._budget.max_state_calls - len(calls)
        charged = self._candidate_cells(calls)
        capacity = {
            candidate: self._budget.max_cells_per_candidate - charged[candidate]
            for candidate in self._candidates
        }
        eligible = [candidate for candidate, cells in capacity.items() if cells >= self._quantum]
        return {
            "schema_version": 1,
            "evidence": evidence,
            "calls": [dict(call) for call in calls],
            "budget": {
                "cells_per_candidate_per_call": self._quantum,
                "used_candidate_cells": used,
                "remaining_candidate_cells": remaining_cells,
                "used_state_calls": len(calls),
                "remaining_state_calls": remaining_calls,
                "max_cells_per_candidate": self._budget.max_cells_per_candidate,
                "remaining_cells_by_candidate": capacity,
                "eligible_candidate_ids": eligible,
                "max_candidates_next_call": min(len(eligible), remaining_cells // self._quantum)
                if remaining_calls > 0
                else 0,
            },
        }

    def _validate_state(self, state: Mapping[str, Any]) -> None:
        expected = {
            "schema_version": 1,
            "budget": self._budget_mapping(),
            "candidates": list(self._candidates),
            "cells_per_candidate": self._quantum,
        }
        if any(state.get(key) != value for key, value in expected.items()) or not isinstance(
            state.get("calls"), list
        ):
            raise RuntimeError("adaptive VC budget ledger does not match this run")

    def _budget_mapping(self) -> dict[str, Any]:
        return {
            "total_candidate_cells": self._budget.total_candidate_cells,
            "max_state_calls": self._budget.max_state_calls,
            "call_policy": self._budget.call_policy,
            "max_cells_per_candidate": self._budget.max_cells_per_candidate,
            "seed_schedule": list(self._budget.seed_schedule),
        }

    @staticmethod
    def _used_cells(calls: Sequence[Mapping[str, Any]]) -> int:
        return sum(int(call["candidate_cells"]) for call in calls)

    def _candidate_cells(self, calls: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        counts = dict.fromkeys(self._candidates, 0)
        for call in calls:
            for candidate in call["candidate_ids"]:
                counts[candidate] += self._quantum
        return counts

    @staticmethod
    def _reserved_call(state: Mapping[str, Any], call_id: str) -> dict[str, Any]:
        matches = [call for call in state["calls"] if call["call_id"] == call_id]
        if len(matches) != 1 or matches[0]["status"] != "reserved":
            raise RuntimeError("STATE reservation is missing or no longer pending")
        return matches[0]

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            raise FileNotFoundError(f"adaptive VC budget ledger is missing: {self.path}")
        value = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise RuntimeError("adaptive VC budget ledger must contain a JSON object")
        return value

    def _write(self, state: Mapping[str, Any]) -> None:
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(state, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)

    def _locked(self):
        return _LedgerLock(self._lock_path)


class _LedgerLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle = None

    def __enter__(self) -> None:
        self._handle = self._path.open("a+")
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)

    def __exit__(self, *_: object) -> None:
        assert self._handle is not None
        fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        self._handle.close()
