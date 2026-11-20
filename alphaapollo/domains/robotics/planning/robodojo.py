"""Reconcile native RoboDojo evidence with the controller's episode result."""

from dataclasses import replace

from alphaapollo.domains.robotics.planning.controller import (
    EpisodeFailureStage,
    EpisodeOutcome,
    EpisodeValidity,
)

# Stops the evaluation protocol itself defines, before native termination: the
# agent's accepted finish (finish_environment), its own turn budget, and the
# episode wall clock. Each ends the attempt, so the native state read at that
# step is the measured outcome, as for Apollo agent methods and outside agents
# alike. A policy horizon shorter than the native limit is not one of them: it
# censors the episode and stays excluded.
PROTOCOL_STOPS = frozenset(
    {
        "driver_stop:completed",
        "driver_stop:method_budget_exhausted",
        "episode_wall_time_exhausted",
    }
)


def _scored_stop(result, native_outcome) -> bool:
    return (
        native_outcome.get("status") == "native_stopped"
        and native_outcome.get("complete") is False
        and result.terminal_reason in PROTOCOL_STOPS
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
        elif _scored_stop(result, native_outcome):
            limit = result.spec.task.backend_metadata["max_episode_steps"]
            steps = native_outcome.get("native_control_steps")
            if (
                native_outcome.get("native_success") is not False
                or result.outcome is not EpisodeOutcome.FAILURE
                or steps != result.policy_steps
                or native_outcome.get("native_step_limit") != limit
                or type(steps) is not int
                or steps >= limit
            ):
                changes.update(
                    validity=EpisodeValidity.PROTOCOL_INVALID,
                    outcome=None,
                    terminal_reason="native_outcome_mismatch",
                    failure_stage=EpisodeFailureStage.FINALIZATION,
                    error="Native state at the protocol stop disagrees with the episode",
                )
            else:
                # The worker cannot tell a protocol stop from a censored budget,
                # so its own valid_for_success_rate stays false. Record why this
                # episode is nevertheless a scored failure in the success rate.
                changes["execution_evidence"]["robodojo"] = {
                    **evidence,
                    "scored_protocol_stop": {
                        "terminal_reason": result.terminal_reason,
                        "counts_in_success_rate": True,
                    },
                }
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
