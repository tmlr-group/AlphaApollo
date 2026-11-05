"""Lazy Bio execution facade; selected services load their own optional providers."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from alphaapollo.domains.bio.runtime.evolution import (
        AggregateObservation,
        EvolutionResult,
        EvolutionRunState,
        ProposalContext,
        RankingStrategy,
        RevisionEvaluation,
        StateEvolutionRunner,
        run_state_evolution,
    )
    from alphaapollo.domains.bio.runtime.schemas import CandidateKey
    from alphaapollo.domains.bio.runtime.state import (
        STATE_CHECKPOINT_SHA256,
        STATE_INFERENCE_SEED,
        StateInferenceReceipt,
        load_state_inference_receipt,
        run_state_inference,
        run_state_sandbox_inference,
        state_inference_output_is_reusable,
        state_inference_receipt_path,
    )
    from alphaapollo.domains.bio.runtime.state_eligibility import (
        ResolvedStateModelSpec,
        StateEligibilityModelReview,
        StateEligibilityReport,
        StateEligibilityReviewInventory,
        StateEligibilityRow,
        StateLicenseReview,
        assess_state_eligibility,
        build_state_eligibility_report,
        load_reviewed_state_models,
        load_state_eligibility_report,
        write_state_eligibility_report,
    )
    from alphaapollo.domains.bio.runtime.state_model import (
        StateModelBinding,
        StateModelSpec,
        StatePublicMapping,
        StateRuntimeBinding,
        load_state_model_binding,
        load_state_public_mapping,
    )
    from alphaapollo.domains.bio.runtime.strategy_evaluation import (
        ScientificToolExecutionError,
        StateScientificToolClient,
    )
    from alphaapollo.domains.bio.runtime.vc_baseline import (
        VC_BASELINE_REVISION,
        VCBaselineRanking,
        rank_vc_effects,
    )

_EXPORT_MODULES = {
    "AggregateObservation": "evolution",
    "EvolutionResult": "evolution",
    "EvolutionRunState": "evolution",
    "ProposalContext": "evolution",
    "RankingStrategy": "evolution",
    "RevisionEvaluation": "evolution",
    "StateEvolutionRunner": "evolution",
    "run_state_evolution": "evolution",
    "CandidateKey": "schemas",
    "STATE_CHECKPOINT_SHA256": "state",
    "STATE_INFERENCE_SEED": "state",
    "StateInferenceReceipt": "state",
    "load_state_inference_receipt": "state",
    "run_state_inference": "state",
    "run_state_sandbox_inference": "state",
    "state_inference_output_is_reusable": "state",
    "state_inference_receipt_path": "state",
    "ResolvedStateModelSpec": "state_eligibility",
    "StateEligibilityModelReview": "state_eligibility",
    "StateEligibilityReport": "state_eligibility",
    "StateEligibilityReviewInventory": "state_eligibility",
    "StateEligibilityRow": "state_eligibility",
    "StateLicenseReview": "state_eligibility",
    "assess_state_eligibility": "state_eligibility",
    "build_state_eligibility_report": "state_eligibility",
    "load_reviewed_state_models": "state_eligibility",
    "load_state_eligibility_report": "state_eligibility",
    "write_state_eligibility_report": "state_eligibility",
    "StateModelBinding": "state_model",
    "StateModelSpec": "state_model",
    "StatePublicMapping": "state_model",
    "StateRuntimeBinding": "state_model",
    "load_state_model_binding": "state_model",
    "load_state_public_mapping": "state_model",
    "ScientificToolExecutionError": "strategy_evaluation",
    "StateScientificToolClient": "strategy_evaluation",
    "VC_BASELINE_REVISION": "vc_baseline",
    "VCBaselineRanking": "vc_baseline",
    "rank_vc_effects": "vc_baseline",
}


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f"{__name__}.{module}"), name)


__all__ = [
    "AggregateObservation",
    "CandidateKey",
    "EvolutionResult",
    "EvolutionRunState",
    "ProposalContext",
    "RankingStrategy",
    "ResolvedStateModelSpec",
    "RevisionEvaluation",
    "ScientificToolExecutionError",
    "STATE_CHECKPOINT_SHA256",
    "STATE_INFERENCE_SEED",
    "StateInferenceReceipt",
    "StateModelBinding",
    "StateModelSpec",
    "StatePublicMapping",
    "StateRuntimeBinding",
    "StateEvolutionRunner",
    "StateEligibilityReport",
    "StateEligibilityModelReview",
    "StateEligibilityReviewInventory",
    "StateEligibilityRow",
    "StateLicenseReview",
    "StateScientificToolClient",
    "VC_BASELINE_REVISION",
    "VCBaselineRanking",
    "assess_state_eligibility",
    "build_state_eligibility_report",
    "load_reviewed_state_models",
    "load_state_eligibility_report",
    "rank_vc_effects",
    "load_state_inference_receipt",
    "load_state_model_binding",
    "load_state_public_mapping",
    "run_state_evolution",
    "run_state_inference",
    "run_state_sandbox_inference",
    "state_inference_output_is_reusable",
    "state_inference_receipt_path",
    "write_state_eligibility_report",
]
