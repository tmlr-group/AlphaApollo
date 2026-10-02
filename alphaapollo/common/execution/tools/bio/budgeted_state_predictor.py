"""Execute STATE candidate batches, apply the frozen readout, and settle budget."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.execution import ArtifactStore, ExecutionContext, ToolRequest
from alphaapollo.common.execution.bio.inference_budget import AdaptiveVCBudgetLedger
from alphaapollo.common.execution.bio.state_binding import (
    STATE_CONTROL_PERTURBATION as CONTROL,
)
from alphaapollo.common.execution.bio.state_binding import (
    load_state_model_binding,
    load_state_public_mapping,
)
from alphaapollo.common.execution.bio.target_scoring import validate_mapping
from alphaapollo.common.execution.sandbox.base import VC_SANDBOX_PROFILE
from alphaapollo.common.execution.tools.bio import (
    StatePrediction,
)
from alphaapollo.common.execution.tools.bio.vc import SandboxedVCPredictor


class BudgetedStatePredictor:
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
    ) -> None:
        self._store = artifact_store
        self._basal_path = Path(basal_path)
        self._candidate_tsv = Path(candidate_tsv)
        self._gpu = gpu
        self._binding = load_state_model_binding(binding_path)
        self._ledger = ledger
        if target_mapping is not None:
            target_mapping = json.loads(json.dumps(target_mapping, allow_nan=False))
        self._target_mapping = target_mapping
        if target_mapping is not None:
            validate_mapping(target_mapping)
            payload = {key: value for key, value in target_mapping.items() if key != "digest"}
            digest = hashlib.sha256(
                json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            ).hexdigest()
            if digest != target_mapping.get("digest"):
                raise ValueError("frozen target mapping digest mismatch")
            if target_mapping.get("checkpoint_sha256") != self._binding.checkpoint_sha256:
                raise ValueError("target mapping checkpoint mismatch")
            from alphaapollo.common.execution.tools.bio.state_image_identity import (
                state_expression_contract,
            )

            identity = target_mapping.get("expression_identity")
            if identity is not None and identity != state_expression_contract(
                self._binding.model_spec.model_dump(mode="json"), control=CONTROL
            ):
                raise ValueError(
                    "target mapping expression contract does not match the STATE binding"
                )
            expected_axis = load_state_public_mapping(self._binding.model_spec).gene_axis
            if tuple(target_mapping["feature_ids"]) != expected_axis:
                raise ValueError("target mapping gene axis does not match the STATE binding")
        self._profile = VC_SANDBOX_PROFILE.with_overrides(image=self._binding.image_reference)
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
            control_perturbation=CONTROL,
            gpus=(self._gpu,),
            expected_checkpoint_sha256=binding.checkpoint_sha256,
            expected_model_spec_digest=binding.model_spec_digest,
            tool_contract_version=binding.runtime_binding.tool_contract_version,
            gpu_count=binding.gpu_count,
            seed=seed,
            profile=self._profile,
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
                from alphaapollo.common.execution.bio.target_scoring import score_matrix

                matrix_ref = prediction.predicted_cells
                if matrix_ref.location is None:
                    raise ValueError("STATE matrix has no stored location")
                data["global_abs_effects"] = dict(data["effects"])
                data["effects"] = score_matrix(
                    self._store.root / matrix_ref.location,
                    dict(self._target_mapping),
                    candidate_ids,
                    control=CONTROL,
                )
                data["effect_semantics"] = (
                    "TRAIN-only predicted signed " + self._target_mapping["phenotype"]
                )
                data["score_direction"] = "higher_is_better"
                data["target_mapping_digest"] = self._target_mapping["digest"]
                data["calibration"] = {
                    "score_type": "predicted_mean_diff_not_hit_probability",
                    "validation": self._target_mapping.get("validation"),
                    "uncertainty": (
                        "no calibrated interval; repeated STATE samples "
                        "are not biological replicates"
                    ),
                }
            snapshot = self._ledger.complete(
                reservation_id,
                effects=data["effects"],
                predicted_cells_artifact_id=prediction.predicted_cells.id,
                evidence_artifact_id=evidence.id,
                elapsed_ms=receipt.get("duration_ms"),
            )
        except Exception:
            self._ledger.fail(reservation_id)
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


AdaptiveVCPredictor = BudgetedStatePredictor

__all__ = ["BudgetedStatePredictor", "AdaptiveVCPredictor"]
