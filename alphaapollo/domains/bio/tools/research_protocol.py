"""Locked, round-bound tool plans and exact claims for hypothesis_loop_v1.

The inference ledger owns charging; this journal owns scientific ordering only.
Private bindings never enter the public notebook.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import tempfile
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from alphaapollo.records.artifacts.schemas import ArtifactRef

RESEARCH_TOOL_IDS = ("record_experiment_plan", "record_experiment_interpretation")
_STRICT = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class ResearchProtocolConfig(BaseModel):
    model_config = _STRICT

    name: Literal["hypothesis_loop_v1"] = "hypothesis_loop_v1"
    max_tool_calls_per_inference: int = Field(default=20, ge=3, le=1000)


class ExperimentPlan(BaseModel):
    model_config = _STRICT

    hypothesis: str = Field(min_length=1, max_length=2000)
    candidate_ids: list[str] = Field(min_length=1)
    predicted_observation: str = Field(min_length=1, max_length=2000)
    falsification_condition: str = Field(min_length=1, max_length=2000)

    @field_validator("candidate_ids")
    @classmethod
    def unique_candidates(cls, values: list[str]) -> list[str]:
        if len(set(values)) != len(values) or any(not value.strip() for value in values):
            raise ValueError("plan candidates must be unique non-empty strings")
        return values


class ObservationClaim(BaseModel):
    model_config = _STRICT

    candidate_id: str = Field(min_length=1)
    response_artifact_id: str = Field(min_length=1)
    value: float | int

    @field_validator("value", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("claim value must be a JSON number")
        if not math.isfinite(value):
            raise ValueError("claim value must be finite")
        return value


class ExperimentInterpretation(BaseModel):
    model_config = _STRICT

    interpretation: str = Field(min_length=1, max_length=2000)
    claims: list[ObservationClaim] = Field(min_length=1, max_length=20)


@dataclass(frozen=True, slots=True)
class RoundBinding:
    run_id: str
    round_id: int
    nonce: str


class ResearchJournal:
    """One private journal and one lock shared by coordinator and tool processes."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_suffix(".lock")

    def initialize(self, run_id: str) -> None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._locked():
            if self.path.exists():
                raise FileExistsError("research journal already exists")
            self._write({"schema_version": 1, "run_id": run_id, "rounds": []})

    def open_round(self, run_id: str, *, max_tool_calls: int) -> RoundBinding:
        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int):
            raise ValueError("max_tool_calls must be an integer")
        if not 3 <= max_tool_calls <= 1000:
            raise ValueError("max_tool_calls must be between 3 and 1000")
        with self._locked():
            state = self._read()
            if state["run_id"] != run_id:
                raise ValueError("wrong research run")
            if state["rounds"] and state["rounds"][-1]["phase"] != "closed":
                raise ValueError("previous research round is incomplete")
            binding = RoundBinding(run_id, len(state["rounds"]) + 1, uuid.uuid4().hex)
            state["rounds"].append(
                {
                    "round_id": binding.round_id,
                    "nonce": binding.nonce,
                    "phase": "awaiting_plan",
                    "tool_attempts": 0,
                    "max_tool_calls": max_tool_calls,
                }
            )
            self._write(state)
            return binding

    def count_attempt(self, binding: RoundBinding) -> None:
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            if record["phase"] in {"closed", "failed", "incomplete"}:
                raise ValueError("research round is terminal")
            if record["tool_attempts"] >= record["max_tool_calls"]:
                raise ValueError("research tool attempt budget is exhausted")
            record["tool_attempts"] += 1
            self._write(state)

    def plan(
        self, binding: RoundBinding, plan: ExperimentPlan, *, candidates: Sequence[str]
    ) -> dict[str, Any]:
        if not set(plan.candidate_ids).issubset(candidates):
            raise ValueError("plan candidates must belong to the frozen task")
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            self._phase(record, "awaiting_plan")
            record.update(phase="planned", plan=plan.model_dump(mode="json"))
            self._write(state)
            return self._public(record)

    def claim(self, binding: RoundBinding, call_id: str, candidates: Sequence[str]) -> None:
        if not isinstance(call_id, str) or not call_id.strip() or len(call_id) > 256:
            raise ValueError("invalid STATE call identity")
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            self._phase(record, "planned")
            if list(candidates) != record["plan"]["candidate_ids"]:
                raise ValueError("STATE allocation must match the ordered plan exactly")
            record.update(phase="executing", state_call_id=call_id)
            self._write(state)

    def observe(
        self,
        binding: RoundBinding,
        call_id: str,
        *,
        artifact_id: str,
        effects: Mapping[str, Any],
        evidence_refs: Sequence[str],
        artifacts: Sequence[ArtifactRef] = (),
    ) -> None:
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            self._phase(record, "executing")
            if record["state_call_id"] != call_id:
                raise ValueError("STATE call identity does not match the claim")
            candidates = record["plan"]["candidate_ids"]
            if set(effects) != set(candidates) or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in effects.values()
            ):
                raise ValueError("STATE effects must cover the allocation with finite numbers")
            record.update(
                phase="observed",
                response_artifact_id=artifact_id,
                effects=dict(effects),
                evidence_refs=list(evidence_refs),
                granted_artifacts=[ref.model_dump(mode="json") for ref in artifacts],
            )
            self._write(state)

    def interpret(
        self, binding: RoundBinding, interpretation: ExperimentInterpretation
    ) -> dict[str, Any]:
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            self._phase(record, "observed")
            claims = interpretation.claims
            if len({claim.candidate_id for claim in claims}) != len(claims):
                raise ValueError("observation claims must name distinct candidates")
            for claim in claims:
                if (
                    claim.response_artifact_id != record["response_artifact_id"]
                    or claim.candidate_id not in record["effects"]
                    or claim.value != record["effects"][claim.candidate_id]
                ):
                    raise ValueError("claim must match the current STATE artifact and exact value")
            record.update(
                phase="interpreted", interpretation=interpretation.model_dump(mode="json")
            )
            self._write(state)
            return self._public(record)

    def close_round(self, binding: RoundBinding) -> None:
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            self._phase(record, "interpreted")
            record["phase"] = "closed"
            self._write(state)

    def incomplete(
        self, binding: RoundBinding, code: Literal["execution_failed", "round_incomplete"]
    ):
        with self._locked():
            state = self._read()
            record = self._bound(state, binding)
            if record["phase"] == "closed":
                return
            record["phase"] = "incomplete"
            record.setdefault("failure_code", code)
            self._write(state)

    def public_records(self) -> list[dict[str, Any]]:
        with self._locked():
            return [self._public(record) for record in self._read()["rounds"]]

    def granted_artifacts(self) -> list[dict[str, Any]]:
        """Coordinator-only STATE grants for subsequent fresh sessions."""
        with self._locked():
            return [
                ref
                for record in self._read()["rounds"]
                if record["phase"] == "closed"
                for ref in record.get("granted_artifacts", [])
            ]

    @staticmethod
    def _public(record: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in record.items()
            if key not in {"nonce", "state_call_id", "granted_artifacts"}
        }

    @staticmethod
    def _bound(state: Mapping[str, Any], binding: RoundBinding) -> dict[str, Any]:
        if not state["rounds"]:
            raise ValueError("no active research round")
        record = state["rounds"][-1]
        if (
            state["run_id"] != binding.run_id
            or record["round_id"] != binding.round_id
            or record["nonce"] != binding.nonce
        ):
            raise ValueError("stale or invalid research binding")
        return record

    @staticmethod
    def _phase(record: Mapping[str, Any], phase: str) -> None:
        if record["phase"] != phase:
            raise ValueError(f"research round requires phase {phase}")

    def _read(self) -> dict[str, Any]:
        return json.loads(self.path.read_bytes())

    def _write(self, state: Mapping[str, Any]) -> None:
        encoded = json.dumps(state, ensure_ascii=False, allow_nan=False).encode()
        if len(encoded) > 128 * 1024 or any(
            len(json.dumps(record, ensure_ascii=False, allow_nan=False).encode()) > 16 * 1024
            for record in state["rounds"]
        ):
            raise ValueError("research notebook exceeds its byte limit")
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                temporary.unlink(missing_ok=True)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock_path.open("a+b") as handle:
            os.chmod(self._lock_path, 0o600)
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)
