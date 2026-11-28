"""Budgeted STATE evidence acquisition for the Gene Discovery harness."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import statistics
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from alphacore.artifacts.schemas import ArtifactRef
from alphacore.environments.bio.state_model import load_state_model_binding
from alphadiana.data_preprocess.bio import PERTURBHD_REVISION

from alphaapollo.domains.bio.tools import (
    BioScientificToolExecutor,
    PathwayEnrichmentProfile,
    StateBudgetExhausted,
    StatePrediction,
    create_analysis_sandbox_suite,
    create_response_matrix_sandbox,
)
from alphaapollo.domains.bio.tools.database_retrieval import (
    DatabaseRetrievalConfig,
    DatabaseRetriever,
)
from alphaapollo.domains.bio.tools.research_protocol import ResearchJournal, RoundBinding
from alphaapollo.domains.bio.tools.sandbox_diagnostics import BioSandboxFailure
from alphaapollo.domains.bio.tools.vc import SandboxedVCPredictor
from alphaapollo.tool_execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.tool_execution.sandbox.base import VC_SANDBOX_PROFILE

from .tool_config import AnalysisToolConfig, validate_adaptive_tools


@dataclass(frozen=True, slots=True)
class AdaptiveVCBudget:
    """Coordinator-owned limits for one adaptive STATE episode."""

    total_candidate_cells: int
    max_state_calls: int
    max_cells_per_candidate: int
    seed_schedule: tuple[int, ...]

    def __post_init__(self) -> None:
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
        minimum_episode_cost = scout_cost + (state_rounds - 1) * cells_per_candidate
        if minimum_episode_cost > self.total_candidate_cells:
            raise ValueError("total_candidate_cells cannot cover scout plus one batch per round")
        if cells_per_candidate > self.max_cells_per_candidate:
            raise ValueError("max_cells_per_candidate cannot cover one inference quantum")
        remaining_capacity = len(candidates) * (self.max_cells_per_candidate - cells_per_candidate)
        if remaining_capacity < (state_rounds - 1) * cells_per_candidate:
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
                raise StateBudgetExhausted("STATE call budget is exhausted")
            cost = len(selected) * self._quantum
            if self._used_cells(calls) + cost > self._budget.total_candidate_cells:
                raise StateBudgetExhausted("STATE candidate-cell budget is exhausted")
            per_candidate = self._candidate_cells(calls)
            if any(
                per_candidate[candidate] + self._quantum > self._budget.max_cells_per_candidate
                for candidate in selected
            ):
                raise StateBudgetExhausted("STATE per-candidate cell budget is exhausted")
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

    def fail(self, call_id: str, *, error: Mapping[str, str] | None = None) -> None:
        """Mark a reservation failed; ``error`` is an already bounded sandbox diagnostic."""
        with self._locked():
            state = self._read()
            record = self._reserved_call(state, call_id)
            record["status"] = "failed"
            if error:
                record["error"] = dict(error)
            self._write(state)

    def snapshot(self) -> dict[str, Any]:
        with self._locked():
            state = self._read()
            self._validate_state(state)
            return self._snapshot(state)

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
        return {
            "schema_version": 1,
            "evidence": evidence,
            "calls": [dict(call) for call in calls],
            "budget": {
                "cells_per_candidate_per_call": self._quantum,
                "used_candidate_cells": used,
                "remaining_candidate_cells": self._budget.total_candidate_cells - used,
                "used_state_calls": len(calls),
                "remaining_state_calls": self._budget.max_state_calls - len(calls),
                "max_cells_per_candidate": self._budget.max_cells_per_candidate,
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

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._lock_path.open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class AdaptiveVCPredictor:
    """Charge one fixed quantum, then execute one sandboxed STATE batch."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        basal_path: Path,
        candidate_tsv: Path,
        gpu: str,
        binding_path: Path,
        ledger: AdaptiveVCBudgetLedger,
        target_mapping: Mapping[str, Any] | None = None,
        state_runtime=None,
    ) -> None:
        self._store = artifact_store
        self._basal_path = Path(basal_path)
        self._candidate_tsv = Path(candidate_tsv)
        self._gpu = gpu
        self._binding = load_state_model_binding(binding_path)
        self._ledger = ledger
        self._target_mapping = target_mapping
        self._state_runtime = state_runtime
        if target_mapping is not None:
            payload = {key: value for key, value in target_mapping.items() if key != "digest"}
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            if digest != target_mapping.get("digest"):
                raise ValueError("frozen target mapping digest mismatch")
            if target_mapping.get("checkpoint_sha256") != self._binding.checkpoint_sha256:
                raise ValueError("target mapping checkpoint mismatch")
        self._profile = (
            state_runtime.profile
            if state_runtime is not None
            else VC_SANDBOX_PROFILE.with_overrides(image=self._binding.image_reference)
        )
        self._basal_artifact = self._predictor(self._binding.seed).basal_artifact

    @property
    def basal_artifact(self):
        return self._basal_artifact

    def _predictor(self, seed: int) -> SandboxedVCPredictor:
        binding = self._binding
        return SandboxedVCPredictor(
            artifact_store=self._store,
            basal_path=self._basal_path,
            candidate_tsv=self._candidate_tsv,
            pert_col="gene",
            control_perturbation="non-targeting",
            gpus=(self._gpu,),
            expected_checkpoint_sha256=binding.checkpoint_sha256,
            expected_model_spec_digest=binding.model_spec_digest,
            tool_contract_version=binding.runtime_binding.tool_contract_version,
            gpu_count=binding.gpu_count,
            seed=seed,
            profile=self._profile,
            state_runtime=self._state_runtime,
        )

    def __call__(
        self,
        *,
        candidate_ids: tuple[str, ...],
        request: ToolRequest,
        context: ExecutionContext,
        **_: Any,
    ) -> StatePrediction:
        reservation_id = f"{context.session_id}:{request.call_id}"
        reservation = self._ledger.reserve(reservation_id, candidate_ids)
        try:
            prediction = self._predictor(reservation["seed"])(
                basal_artifact=self._basal_artifact,
                candidate_ids=candidate_ids,
                request=request,
                context=context,
            )
            evidence = prediction.sandbox_evidence_artifact
            if evidence is None:
                raise RuntimeError("sandboxed STATE omitted its evidence artifact")
            receipt = prediction.sandbox_receipt or {}
            data = dict(prediction.data)
            if self._target_mapping is not None:
                from alphadiana.data_preprocess.bio.target_scoring import score_matrix

                matrix_ref = prediction.predicted_cells
                if matrix_ref.location is None:
                    raise ValueError("STATE matrix has no stored location")
                data["global_abs_effects"] = dict(data["effects"])
                data["effects"] = score_matrix(
                    self._store.root / matrix_ref.location,
                    dict(self._target_mapping),
                    candidate_ids,
                    control="non-targeting",
                )
                data["effect_semantics"] = (
                    "TRAIN-only predicted signed " + self._target_mapping["phenotype"]
                )
                data["score_direction"] = "higher_is_better"
                data["target_mapping_digest"] = self._target_mapping["digest"]
            snapshot = self._ledger.complete(
                reservation_id,
                effects=data["effects"],
                predicted_cells_artifact_id=prediction.predicted_cells.id,
                evidence_artifact_id=evidence.id,
                elapsed_ms=receipt.get("duration_ms"),
            )
        except Exception as error:
            self._ledger.fail(
                reservation_id,
                error=error.details if isinstance(error, BioSandboxFailure) else None,
            )
            raise
        data["cumulative_evidence"] = snapshot["evidence"]
        data["allocation"] = {
            "call_index": reservation["call_index"],
            "seed": reservation["seed"],
            "cells_per_candidate": reservation["cells_per_candidate"],
            "candidate_cells": reservation["candidate_cells"],
        }
        data["remaining_budget"] = snapshot["budget"]
        return StatePrediction(
            data=data,
            predicted_cells=prediction.predicted_cells,
            sandbox_receipt=prediction.sandbox_receipt,
            sandbox_evidence_artifact=evidence,
        )


def create_adaptive_state_executor(config: Mapping[str, Any]) -> BioScientificToolExecutor:
    """Build the host-side Agent tool from a private, coordinator-written config."""

    allowed = tuple(config.get("allowed_tool_ids", ("state_predict",)))
    analysis = (
        AnalysisToolConfig.model_validate(config["analysis"])
        if config.get("analysis") is not None
        else None
    )
    retrieval = (
        DatabaseRetrievalConfig.model_validate(config["retrieval"])
        if config.get("retrieval") is not None
        else None
    )
    validate_adaptive_tools(allowed, analysis, retrieval)
    candidates = tuple(str(value) for value in config["candidates"])
    budget = AdaptiveVCBudget(
        total_candidate_cells=int(config["budget"]["total_candidate_cells"]),
        max_state_calls=int(config["budget"]["max_state_calls"]),
        max_cells_per_candidate=int(config["budget"]["max_cells_per_candidate"]),
        seed_schedule=tuple(int(seed) for seed in config["budget"]["seed_schedule"]),
    )
    ledger = AdaptiveVCBudgetLedger(
        Path(str(config["budget_ledger"])),
        budget=budget,
        candidates=candidates,
        cells_per_candidate=int(config["cells_per_candidate"]),
    )
    store = ArtifactStore(Path(str(config["artifact_store"])))
    predictor = AdaptiveVCPredictor(
        artifact_store=store,
        basal_path=Path(str(config["basal_path"])),
        candidate_tsv=Path(str(config["candidate_tsv"])),
        gpu=str(config["gpu"]),
        binding_path=Path(str(config["binding_path"])),
        ledger=ledger,
        target_mapping=config.get("target_mapping"),
    )
    binding = load_state_model_binding(Path(str(config["binding_path"])))

    def blocked_validator(**_: Any) -> Mapping[str, Any]:
        raise RuntimeError("benchmark evaluation is not an Agent-visible tool")

    suite = None
    matrix_sandbox = None
    if analysis is not None:
        if set(allowed) & {
            "feature_lookup",
            "anndata_qc",
            "differential_expression",
            "pathway_enrich",
        }:
            suite = create_analysis_sandbox_suite(
                image=analysis.image,
                artifact_store=store,
                pathway_profile=PathwayEnrichmentProfile(**analysis.pathway_profile),
                candidate_column=analysis.candidate_column,
                cell_context_column=analysis.cell_context_column,
                control_label=analysis.control_label,
                max_result_bytes=analysis.max_result_bytes,
            )
        if "response_matrix_inspect" in allowed:
            matrix_sandbox = create_response_matrix_sandbox(
                image=analysis.image, artifact_store=store
            )
    return BioScientificToolExecutor(
        artifact_store=store,
        state_predictor=predictor,
        benchmark_validator=blocked_validator,
        state_revision=binding.checkpoint_sha256,
        benchmark_revision=PERTURBHD_REVISION,
        frozen_candidate_ids=candidates,
        state_basal_artifact=predictor.basal_artifact,
        allowed_tool_ids=allowed,
        granted_artifacts=tuple(
            ArtifactRef.model_validate(ref) for ref in config.get("granted_artifacts", ())
        ),
        analysis_sandbox_suite=suite,
        response_matrix_sandbox=matrix_sandbox,
        database_retriever=DatabaseRetriever(retrieval, config["active_database_sources"])
        if retrieval
        else None,
        research_journal=ResearchJournal(Path(config["research_round"]["journal"]))
        if config.get("research_round")
        else None,
        research_binding=RoundBinding(**config["research_round"]["binding"])
        if config.get("research_round")
        else None,
    )


__all__ = [
    "AdaptiveVCBudget",
    "AdaptiveVCBudgetLedger",
    "AdaptiveVCPredictor",
    "create_adaptive_state_executor",
]
