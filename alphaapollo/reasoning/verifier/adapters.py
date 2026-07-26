"""Composition adapters for LLM and deterministic verifier implementations."""

from __future__ import annotations

from collections.abc import Mapping

from alphaapollo.common.generation import GenerationBackend, GenerationRequest, SamplingOptions
from alphaapollo.reasoning.protocols import Verifier
from alphaapollo.reasoning.verifier.core import (
    DeterministicCheck,
    SingleAgentVerifier,
    _usage_value,
)
from alphaapollo.reasoning.verifier.vote import (
    MajorityVerifier,
    ToolResultCache,
    VerifierRunOutcome,
)
from alphaapollo.reasoning.verifier.witness import (
    RecomputeResult,
    WitnessRecorder,
    WitnessStore,
)
from alphaapollo.schema import CandidateSubmission, CostProgressRecord


class PersistedDeterministicChecker:
    """Run an independent checker and persist its log before returning a check.

    The same ``TrajectoryStore`` must be supplied here and to the loop.  The loop
    will then re-resolve the resulting witness by content hash before recording
    or packaging it.
    """

    def __init__(
        self,
        recompute_fn,
        *,
        store: WitnessStore,
        checker_id: str,
        checker_version: str = "1",
    ) -> None:
        self._recompute_fn = recompute_fn
        self.recorder = WitnessRecorder(
            store,
            checker_id=checker_id,
            checker_version=checker_version,
        )

    def __call__(self, submission: CandidateSubmission) -> DeterministicCheck:
        result = _coerce_recompute_result(self._recompute_fn(submission))
        witness = self.recorder.record(submission, result)
        # Resolve and validate immediately.  This catches the wrong store,
        # malformed bytes, producer mismatch, and candidate-binding errors before
        # a certifying report can be returned.
        self.recorder.read(witness, submission=submission)
        return DeterministicCheck(
            passed=result.passed,
            feedback=result.feedback,
            witness=witness,
            trust_level=result.trust_level,
            false_positive_risk=result.false_positive_risk,
            details={
                **dict(result.details),
                "checker_id": self.recorder.checker_id,
                "checker_version": self.recorder.checker_version,
                "witness_kind": "deterministic_recompute",
            },
        )


def build_verifier(
    backend: GenerationBackend,
    *,
    model: str,
    n_runs: int = 1,
    max_tokens: int = 2048,
    early_stop_after: int = 3,
) -> Verifier:
    """Build a single-agent verifier or an LLM majority verifier."""

    if n_runs == 1:
        return SingleAgentVerifier(backend, model=model, max_tokens=max_tokens)

    def run_vote(
        submission: CandidateSubmission,
        _context: object,
        _cache: ToolResultCache,
        index: int,
    ) -> VerifierRunOutcome:
        response = backend.generate(
            GenerationRequest(
                model=model,
                messages=SingleAgentVerifier._messages(submission),
                sampling=SamplingOptions(temperature=0.2, max_tokens=max_tokens),
                provider_options={"seed": index},
            )
        )
        verdict, feedback = SingleAgentVerifier._parse(response.first.content)
        tokens, token_usage_known = _usage_value(
            response.usage, "total_tokens", "completion_tokens"
        )
        return VerifierRunOutcome(
            verdict=verdict,
            findings=(feedback,) if feedback else (),
            false_positive_risk=1.0,
            cost=CostProgressRecord(tokens=tokens),
            details={"token_usage_known": token_usage_known},
        )

    return MajorityVerifier(run_vote, n_runs=n_runs, early_stop_after=early_stop_after)


def _coerce_recompute_result(value: object) -> RecomputeResult:
    if isinstance(value, RecomputeResult):
        return value
    if isinstance(value, bool):
        return RecomputeResult(passed=value)
    if isinstance(value, Mapping):
        log = value.get("recompute_log", ())
        if isinstance(log, str):
            log = (log,)
        return RecomputeResult(
            passed=bool(value.get("passed", value.get("pass", False))),
            recompute_log=tuple(str(line) for line in log or ()),
            feedback=str(value.get("feedback", "")),
            trust_level=int(value.get("trust_level", 0)),
            false_positive_risk=float(value.get("false_positive_risk", 1.0)),
            details={
                key: item
                for key, item in value.items()
                if key
                not in {
                    "passed",
                    "pass",
                    "recompute_log",
                    "feedback",
                    "trust_level",
                    "false_positive_risk",
                }
            },
        )
    raise TypeError("recompute_fn must return RecomputeResult, bool, or a mapping")


__all__ = ["PersistedDeterministicChecker", "build_verifier"]
