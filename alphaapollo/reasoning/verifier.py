"""Reasoning-owned verifier seam and the minimal single-agent implementation.

This module deliberately consumes the Group 0 schema and common generation
protocols. Workspace/tool execution and voting are later capabilities; the
initial implementation only proves that a verifier can return a persistent
``VerificationReport`` without creating a parallel contract.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Protocol

from alphaapollo.common.generation import (
    GenerationBackend,
    GenerationRequest,
    SamplingOptions,
)
from alphaapollo.schema import (
    CandidateSubmission,
    CostProgressRecord,
    RepairableFailure,
    Verdict,
    VerificationReport,
    VerifierLayer,
    VerifierResult,
)

__all__ = ["SingleAgentVerifier", "Verifier"]


class Verifier(Protocol):
    """The Reasoning-side seam consumed by the loop."""

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        """Evaluate one candidate and return the shared schema report."""


_VERDICT_RE = re.compile(
    r"<verdict>\s*(pass|fail|inconclusive)\s*</verdict>",
    re.IGNORECASE,
)
_FEEDBACK_RE = re.compile(r"<feedback>(.*?)</feedback>", re.IGNORECASE | re.DOTALL)

_SYSTEM_PROMPT = (
    "You are an independent verifier. Verify the candidate from the public problem "
    "and candidate text only. You are never given an official answer. Return exactly "
    "<verdict>PASS</verdict>, <verdict>FAIL</verdict>, or "
    "<verdict>INCONCLUSIVE</verdict>, followed by <feedback>...</feedback>."
)


class SingleAgentVerifier:
    """One weak LLM verifier using the architecture generation seam.

    This is intentionally not a certifying verifier: an LLM opinion is trust 1,
    and the report never sets ``is_solve``. Deterministic checkers, workspaces,
    tools, and majority voting belong to later adapters.
    """

    verifier_id = "reasoning.single_agent"
    verifier_version = "1"

    def __init__(
        self,
        backend: GenerationBackend,
        *,
        model: str,
        max_tokens: int = 2048,
    ) -> None:
        self._backend = backend
        self._model = model
        self._max_tokens = max_tokens

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        response = self._backend.generate(
            GenerationRequest(
                model=self._model,
                messages=self._messages(submission),
                sampling=SamplingOptions(temperature=0.0, max_tokens=self._max_tokens),
            )
        )
        raw = response.first.content
        verdict, feedback = self._parse(raw)
        trust = 1 if verdict is not Verdict.INCONCLUSIVE else 0
        cost = CostProgressRecord(
            tokens=_usage_int(response.usage, "total_tokens", "completion_tokens"),
            verifier_calls=1,
        )
        result = VerifierResult(
            verifier_id=self.verifier_id,
            layer=VerifierLayer.WEAK,
            trust_level=trust,
            verdict=verdict,
            score=1.0 if verdict is Verdict.PASS else 0.0,
            false_positive_risk=1.0,
            cost=cost,
            details={"feedback": feedback},
        )
        failures = (
            [RepairableFailure(code="weak_judge_reject", message=feedback)]
            if verdict is Verdict.FAIL and feedback
            else []
        )
        return VerificationReport(
            verdict=verdict,
            trust_level=trust,
            is_solve=False,
            failures=failures,
            report_text=raw,
            results=[result],
            cost=cost,
        )

    @staticmethod
    def _messages(submission: CandidateSubmission) -> list[dict[str, str]]:
        view = submission.problem_view
        constraints = "".join(f"\n- {item}" for item in view.constraints)
        constraints_text = f"\nConstraints:{constraints}" if constraints else ""
        # ProblemView has a legacy success_criteria field for compatibility. It
        # is deliberately not rendered here because this agent must stay GT-free.
        prompt = (
            f"Problem:\n{view.statement}{constraints_text}"
            f"\n\nCandidate solution:\n{submission.answer_text}"
        )
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

    @staticmethod
    def _parse(text: str) -> tuple[Verdict, str]:
        match = _VERDICT_RE.search(text)
        if match is None:
            return Verdict.INCONCLUSIVE, "verifier response did not contain a valid verdict"
        verdict = Verdict(match.group(1).lower())
        feedback_match = _FEEDBACK_RE.search(text)
        feedback = feedback_match.group(1).strip() if feedback_match else ""
        return verdict, feedback


def _usage_int(usage: object, *keys: str) -> int:
    if not isinstance(usage, Mapping):
        return 0
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and value >= 0:
            return value
    return 0
