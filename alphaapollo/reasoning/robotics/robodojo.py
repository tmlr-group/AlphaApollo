"""Reconcile native RoboDojo evidence with the controller's episode result."""

from dataclasses import replace

from .controller import EpisodeFailureStage, EpisodeOutcome, EpisodeValidity


def finalize_robodojo(result, evidence):
    native_outcome = evidence["native_outcome"]
    errors = evidence["cleanup_errors"]
    changes = {"execution_evidence": {**dict(result.execution_evidence), "robodojo": evidence}}
    if native_outcome and native_outcome.get("status") == "invalid_native_layout":
        # Upstream uses this status for both reset failures and scripted support
        # arm failures discovered after actions. Preserve its exclusion rule,
        # but do not report an executed episode as a reset failure.
        during_execution = result.policy_steps > 0
        changes.update(
            validity=EpisodeValidity.PROTOCOL_INVALID,
            outcome=None,
            terminal_reason="native_episode_unstable"
            if during_execution
            else "invalid_native_layout",
            failure_stage=EpisodeFailureStage.FINALIZATION
            if during_execution
            else EpisodeFailureStage.RESET,
            error=result.error
            or "Native RoboDojo marked the episode unstable; excluded from native success rate",
        )
    if changes.get("validity", result.validity) is EpisodeValidity.VALID:
        if errors or native_outcome is None:
            changes.update(
                validity=EpisodeValidity.EVIDENCE_INVALID,
                outcome=None,
                terminal_reason="native_evidence_invalid",
                failure_stage=EpisodeFailureStage.FINALIZATION,
                error="; ".join(errors) or "Native outcome is absent",
            )
        elif native_outcome.get("valid_for_success_rate") is not True:
            changes.update(
                validity=EpisodeValidity.EVIDENCE_INVALID,
                outcome=None,
                terminal_reason=native_outcome.get("status", "native_evidence_invalid"),
                failure_stage=EpisodeFailureStage.FINALIZATION,
                error="Native episode is incomplete or invalid; excluded from success rate",
            )
        elif (
            native_outcome.get("complete") is not True
            or native_outcome.get("status") != "native_completed"
            or native_outcome.get("native_control_steps") != result.policy_steps
            or native_outcome.get("native_step_limit")
            != result.spec.task.backend_metadata["max_episode_steps"]
            or native_outcome.get("native_success")
            is not (result.outcome is EpisodeOutcome.SUCCESS)
        ):
            changes.update(
                validity=EpisodeValidity.PROTOCOL_INVALID,
                outcome=None,
                terminal_reason="native_outcome_mismatch",
                failure_stage=EpisodeFailureStage.FINALIZATION,
                error="Shared and native task success disagree",
            )
    return replace(result, **changes)
