"""Reconcile native RoboDojo evidence with the controller's episode result."""

from dataclasses import replace

from alphaapollo.domains.robotics.planning.controller import (
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeValidity,
)


def _stopped_before_native_terminal(result, native_outcome):
    return (
        native_outcome.get("status") == "incomplete"
        and native_outcome.get("state_uncertain") is False
        and native_outcome.get("native_success") is False
        and result.outcome is EpisodeOutcome.FAILURE
        and native_outcome.get("native_control_steps") == result.policy_steps
    )


def finalize_robodojo(result, evidence):
    native_outcome = evidence["native_outcome"]
    errors = evidence["cleanup_errors"]
    changes = {"execution_evidence": {**dict(result.execution_evidence), "robodojo": evidence}}
    if result.validity is EpisodeValidity.VALID:
        if errors or native_outcome is None:
            changes.update(
                validity=EpisodeValidity.EVIDENCE_INVALID,
                outcome=None,
                terminal_reason="native_evidence_invalid",
                failure_stage=EpisodeFailureStage.FINALIZATION,
                error="; ".join(errors) or "Native outcome is absent",
            )
        elif _stopped_before_native_terminal(result, native_outcome):
            # The Agent or an Episode budget ended a confirmed, unsolved episode
            # before the native horizon. Budget exhaustion is a benchmark
            # failure; the controller's own terminal reason is retained.
            pass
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
