"""Compose the task's budgeted STATE tool; execution lives in common."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from alphaapollo.common.artifacts.schemas import ArtifactRef
from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.execution.bio.inference_budget import AdaptiveVCBudget as AdaptiveVCBudget
from alphaapollo.common.execution.bio.inference_budget import (
    AdaptiveVCBudgetLedger as AdaptiveVCBudgetLedger,
)
from alphaapollo.common.execution.bio.state_binding import load_state_model_binding
from alphaapollo.common.execution.tools.bio import (
    BioScientificToolExecutor,
    PathwayEnrichmentProfile,
    create_analysis_sandbox_suite,
    create_response_matrix_sandbox,
)
from alphaapollo.common.execution.tools.bio.budgeted_state_predictor import (
    BudgetedStatePredictor,
)
from alphaapollo.data_preprocess.bio import PERTURBHD_REVISION

from .tool_config import AnalysisToolConfig, validate_adaptive_tools

AdaptiveVCPredictor = BudgetedStatePredictor


def create_adaptive_state_executor(config: Mapping[str, Any]) -> BioScientificToolExecutor:
    """Build the host-side Agent tool from a private, coordinator-written config."""

    allowed = tuple(config.get("allowed_tool_ids", ("state_predict",)))
    analysis = (
        AnalysisToolConfig.model_validate(config["analysis"])
        if config.get("analysis") is not None
        else None
    )
    validate_adaptive_tools(allowed, analysis)
    candidates = tuple(str(value) for value in config["candidates"])
    budget = AdaptiveVCBudget(
        total_candidate_cells=int(config["budget"]["total_candidate_cells"]),
        max_state_calls=int(config["budget"]["max_state_calls"]),
        max_cells_per_candidate=int(config["budget"]["max_cells_per_candidate"]),
        seed_schedule=tuple(int(seed) for seed in config["budget"]["seed_schedule"]),
        call_policy=config["budget"].get("call_policy", "exact"),
    )
    ledger = AdaptiveVCBudgetLedger(
        Path(str(config["budget_ledger"])),
        budget=budget,
        candidates=candidates,
        cells_per_candidate=int(config["cells_per_candidate"]),
    )
    store = ArtifactStore(Path(str(config["artifact_store"])))
    predictor = BudgetedStatePredictor(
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
    )
