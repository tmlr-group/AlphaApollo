"""Adjudicate explicit robot stop reviews against controller-owned facts.

The native AgentVerifier still owns model execution and JSON normalization.
This opt-in adapter checks stop recommendations and passes diagnosis to the next
Workflow role with controller facts separated from unverified model hypotheses.
Ordinary verifier passes and the shared Workflow executor remain unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from alphaapollo.reasoning._immutable import _thaw_json
from alphaapollo.reasoning.verification import (
    AgentVerifier,
    VerificationRequest,
    VerificationResult,
    Verifier,
)
from alphaapollo.reasoning.verification.base import _validate_result_batch


@dataclass(frozen=True, slots=True)
class StopReviewState:
    """Public episode facts copied from the controller, never model metadata.

    Policy steps exclude settling and are distinct from both a stage's action
    limit and the Workflow's Environment turn budget. A live episode has no
    success verdict yet; ``None`` must not be interpreted as success.
    """

    policy_horizon: int
    policy_steps: int
    environment_terminated: bool
    environment_success: bool | None

    def __post_init__(self) -> None:
        if type(self.policy_horizon) is not int or self.policy_horizon <= 0:
            raise ValueError("policy_horizon must be a positive integer")
        if type(self.policy_steps) is not int or not 0 <= self.policy_steps <= self.policy_horizon:
            raise ValueError("policy_steps must be an integer within the policy horizon")
        if type(self.environment_terminated) is not bool:
            raise TypeError("environment_terminated must be a bool")
        if self.environment_success is not None and type(self.environment_success) is not bool:
            raise TypeError("environment_success must be a bool or None")
        if self.environment_success is not None and not self.environment_terminated:
            raise ValueError("a live episode cannot have a terminal success verdict")

    @property
    def remaining_policy_steps(self) -> int:
        return self.policy_horizon - self.policy_steps

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_horizon": self.policy_horizon,
            "policy_steps": self.policy_steps,
            "remaining_policy_steps": self.remaining_policy_steps,
            "environment_terminated": self.environment_terminated,
            "environment_success": self.environment_success,
        }


class RoboticsStopVerifier(Verifier):
    """Check typed stop reasons without treating visual judgments as certificates.

    ``read_state`` is supplied by the bound episode session. This adapter does
    not read state from a candidate, request metadata, or the model's details.
    Model-only reasons cannot stop the episode. The controller alone decides
    benchmark success and whether the physical action budget is exhausted.
    """

    def __init__(
        self,
        verifier: AgentVerifier,
        *,
        read_state: Callable[[], StopReviewState],
    ) -> None:
        if not isinstance(verifier, AgentVerifier):
            raise TypeError("robotics stop review requires an AgentVerifier")
        if verifier.config.tools:
            raise ValueError("robotics stop review must not grant tools")
        if not callable(read_state):
            raise TypeError("read_state must be callable")
        self._verifier = verifier
        self._read_state = read_state

    def verify_batch(self, requests: Sequence[VerificationRequest]) -> list[VerificationResult]:
        if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
            raise TypeError("requests must be a sequence of VerificationRequest objects")
        if len(requests) != 1:
            raise ValueError("a robotics stop review requires exactly one bound episode request")
        if not isinstance(requests[0], VerificationRequest):
            raise TypeError("requests[0] must be a VerificationRequest")
        # Resolve before invoking the model: an unbound or fatal episode must
        # fail without generating a judgment against another episode's state.
        state = self._read_state()
        if not isinstance(state, StopReviewState):
            raise TypeError("read_state must return StopReviewState")
        raw = _validate_result_batch(
            requests,
            self._verifier.verify_batch(requests),
            verifier=type(self._verifier).__name__,
        )[0]
        verdict, feedback, reason = _adjudicate(raw, state)
        result = replace(
            raw,
            verdict=verdict,
            feedback=json.dumps(
                {
                    "controller_check": {
                        "verdict": verdict,
                        "reason": reason,
                        "message": feedback,
                    },
                    "controller_facts": state.to_dict(),
                    "model_hypotheses": {
                        "unverified": True,
                        "verdict": raw.verdict,
                        "feedback": raw.feedback,
                        "details": _thaw_json(raw.details),
                    },
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
            details={
                **raw.details,
                "robotics_stop": {
                    "raw_verdict": raw.verdict,
                    "raw_feedback": raw.feedback,
                    "raw_details": dict(raw.details),
                    "state": state.to_dict(),
                    "guard": {
                        "verdict": verdict,
                        "accepted": verdict == "pass",
                        "reason": reason,
                    },
                },
            },
        )
        return _validate_result_batch(requests, [result], verifier=type(self).__name__)


def _adjudicate(result: VerificationResult, state: StopReviewState) -> tuple[str, str, str]:
    if result.verdict != "pass":
        return (
            result.verdict,
            "No stop recommendation was accepted; continue diagnosis and revision while "
            "the controller permits another phase.",
            "not_a_stop_recommendation",
        )
    reason = result.details.get("stop_reason")
    if isinstance(reason, str) and reason in {"unrecoverable", "low_gain"}:
        return (
            "fail",
            "Model-only early stopping is disabled. Treat the diagnosis as an unverified "
            "hypothesis and propose an executable correction; only controller-confirmed "
            "success or exhaustion of the physical action budget justifies a stop.",
            "model_only_stop_disabled",
        )
    if not isinstance(reason, str) or reason not in {
        "completed",
        "budget_exhausted",
        "continue",
    }:
        return (
            "inconclusive",
            "Stop review has no recognized details.stop_reason; a stop is not justified.",
            "invalid_stop_reason",
        )
    if reason == "continue":
        return (
            "inconclusive",
            "Stop review contradicts itself: pass cannot have stop_reason=continue.",
            "contradictory_stop_reason",
        )
    if reason == "completed":
        if state.environment_success is not True:
            return (
                "fail",
                "The controller has not confirmed task success. Visual completion and the "
                "execution summary do not establish success; another bounded phase is warranted.",
                "completion_not_confirmed",
            )
        return (
            "pass",
            "The controller has confirmed task success.",
            "controller_confirmed_completion",
        )
    if reason == "budget_exhausted":
        if result.details.get("budget_kind") != "policy_steps":
            return (
                "inconclusive",
                "Budget stop requires details.budget_kind=policy_steps. A stage or model-call "
                "limit is not the episode's policy action budget.",
                "invalid_budget_kind",
            )
        if state.remaining_policy_steps != 0:
            return (
                "fail",
                f"The controller reports {state.remaining_policy_steps} policy steps remaining "
                f"({state.policy_steps}/{state.policy_horizon} used). The episode budget is not "
                "exhausted; continue with another bounded phase.",
                "policy_budget_not_exhausted",
            )
        return (
            "pass",
            "The controller has confirmed exhaustion of the physical policy-step budget.",
            "controller_confirmed_policy_budget",
        )
    raise AssertionError("recognized stop reason was not adjudicated")
