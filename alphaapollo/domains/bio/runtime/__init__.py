"""Lazy Bio execution facade; selected services load their own optional providers."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from alphacore.environments.bio.state_model import (
        StateModelBinding,
        StateModelSpec,
        StateRuntimeBinding,
        load_state_model_binding,
    )
    from alphadiana.data_preprocess.bio.state_mapping import (
        StatePublicMapping,
        load_state_public_mapping,
    )
    from alphadiana.scorer.bio.models import CandidateKey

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
    "AggregateObservation": "alphaapollo.domains.bio.runtime.evolution",
    "EvolutionResult": "alphaapollo.domains.bio.runtime.evolution",
    "EvolutionRunState": "alphaapollo.domains.bio.runtime.evolution",
    "ProposalContext": "alphaapollo.domains.bio.runtime.evolution",
    "RankingStrategy": "alphaapollo.domains.bio.runtime.evolution",
    "RevisionEvaluation": "alphaapollo.domains.bio.runtime.evolution",
    "StateEvolutionRunner": "alphaapollo.domains.bio.runtime.evolution",
    "run_state_evolution": "alphaapollo.domains.bio.runtime.evolution",
    "CandidateKey": "alphadiana.scorer.bio.models",
    "STATE_CHECKPOINT_SHA256": "alphaapollo.domains.bio.runtime.state",
    "STATE_INFERENCE_SEED": "alphaapollo.domains.bio.runtime.state",
    "StateInferenceReceipt": "alphaapollo.domains.bio.runtime.state",
    "load_state_inference_receipt": "alphaapollo.domains.bio.runtime.state",
    "run_state_inference": "alphaapollo.domains.bio.runtime.state",
    "run_state_sandbox_inference": "alphaapollo.domains.bio.runtime.state",
    "state_inference_output_is_reusable": "alphaapollo.domains.bio.runtime.state",
    "state_inference_receipt_path": "alphaapollo.domains.bio.runtime.state",
    "ResolvedStateModelSpec": "alphaapollo.domains.bio.runtime.state_eligibility",
    "StateEligibilityModelReview": "alphaapollo.domains.bio.runtime.state_eligibility",
    "StateEligibilityReport": "alphaapollo.domains.bio.runtime.state_eligibility",
    "StateEligibilityReviewInventory": "alphaapollo.domains.bio.runtime.state_eligibility",
    "StateEligibilityRow": "alphaapollo.domains.bio.runtime.state_eligibility",
    "StateLicenseReview": "alphaapollo.domains.bio.runtime.state_eligibility",
    "assess_state_eligibility": "alphaapollo.domains.bio.runtime.state_eligibility",
    "build_state_eligibility_report": "alphaapollo.domains.bio.runtime.state_eligibility",
    "load_reviewed_state_models": "alphaapollo.domains.bio.runtime.state_eligibility",
    "load_state_eligibility_report": "alphaapollo.domains.bio.runtime.state_eligibility",
    "write_state_eligibility_report": "alphaapollo.domains.bio.runtime.state_eligibility",
    "StateModelBinding": "alphacore.environments.bio.state_model",
    "StateModelSpec": "alphacore.environments.bio.state_model",
    "StatePublicMapping": "alphadiana.data_preprocess.bio.state_mapping",
    "StateRuntimeBinding": "alphacore.environments.bio.state_model",
    "load_state_model_binding": "alphacore.environments.bio.state_model",
    "load_state_public_mapping": "alphadiana.data_preprocess.bio.state_mapping",
    "ScientificToolExecutionError": "alphaapollo.domains.bio.runtime.strategy_evaluation",
    "StateScientificToolClient": "alphaapollo.domains.bio.runtime.strategy_evaluation",
    "VC_BASELINE_REVISION": "alphaapollo.domains.bio.runtime.vc_baseline",
    "VCBaselineRanking": "alphaapollo.domains.bio.runtime.vc_baseline",
    "rank_vc_effects": "alphaapollo.domains.bio.runtime.vc_baseline",
}


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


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
