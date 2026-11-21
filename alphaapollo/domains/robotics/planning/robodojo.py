"""Reconcile native RoboDojo evidence with the controller's episode result."""

from collections.abc import Mapping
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


def _tool_call_class(turn) -> str | None:
    """ok / rejected / error for one recorded tool call; None for a text turn."""
    normalization = turn.get("normalization")
    if normalization not in {"request", "malformed"}:
        return None
    if normalization == "malformed" or turn.get("disposition") in {"rejected", "budget_rejected"}:
        return "rejected"
    response = turn.get("tool_response")
    if (
        turn.get("completion") != "returned"
        or "tool_error" in turn
        or (isinstance(response, Mapping) and response.get("exit_code") not in {0, None})
    ):
        return "error"
    return "ok"


def process_metrics(result) -> dict:
    """Diagnostics derived from the episode's existing records, for evaluation only."""
    usage, by_tool = {}, {}
    by_class = {"ok": 0, "rejected": 0, "error": 0}
    driver_mode = result.execution_evidence.get("metadata", {}).get("driver_mode")
    tool_counts_known = driver_mode == "decision"
    for attempt in result.driver_attempts:
        decision = attempt.decision
        if decision is None:
            continue
        for key, value in decision.usage.items():
            usage[key] = usage.get(key, 0) + value
        agent = decision.evidence.get("agent")
        ledger = agent.get("robotics_execution") if isinstance(agent, Mapping) else None
        turns = ledger.get("turns") if isinstance(ledger, Mapping) else None
        if not isinstance(turns, (list, tuple)):
            continue
        tool_counts_known = True
        for turn in turns:
            kind = _tool_call_class(turn)
            if kind is None:
                continue
            by_class[kind] += 1
            request = turn.get("request")
            tool = request.get("tool_id") if isinstance(request, Mapping) else None
            tool = tool if isinstance(tool, str) else "<malformed>"
            by_tool[tool] = by_tool.get(tool, 0) + 1
    metrics = {
        "env_steps": result.policy_steps,
        "env_step_limit": result.spec.task.backend_metadata.get("max_episode_steps"),
        "stop_reason": result.terminal_reason,
    }
    if tool_counts_known:
        calls = sum(by_class.values())
        metrics.update(
            tool_calls=calls,
            tool_calls_by_tool=by_tool,
            tool_calls_by_disposition=by_class,
            invalid_call_rate=by_class["rejected"] / calls if calls else None,
        )
    clock = result.execution_evidence.get("wall_time_budget")
    if isinstance(clock, Mapping):
        metrics["wall_time_s"] = clock.get("elapsed_s")
        if "excluded_model_call_s" in clock:
            metrics["model_time_s"] = clock["excluded_model_call_s"]
    for name, key in (
        ("model_turns", "agent_turns"),
        ("input_tokens", "prompt_tokens"),
        ("cached_input_tokens", "cacheRead"),
        ("output_tokens", "completion_tokens"),
    ):
        if key in usage:
            metrics[name] = usage[key]
    return metrics


def finalize_robodojo(result, evidence):
    try:
        metrics = process_metrics(result)
    except Exception as exc:  # noqa: BLE001 - diagnostics never change the outcome
        metrics = {"error": f"{type(exc).__name__}: {exc}"}
    evidence = {**evidence, "process_metrics": metrics}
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
