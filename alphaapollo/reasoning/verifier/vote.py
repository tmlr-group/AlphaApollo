"""Advisory majority-vote policy for verifier-agent outputs."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

from alphaapollo.reasoning.verifier.core import _sanitize_free_text
from alphaapollo.schema import (
    ArtifactRef,
    CandidateSubmission,
    CostProgressRecord,
    RepairableFailure,
    Verdict,
    VerificationReport,
    VerifierLayer,
    VerifierResult,
    VoteSummary,
)


@dataclass(frozen=True)
class VerifierRunOutcome:
    """One independent verifier vote and any evidence it produced."""

    verdict: Verdict
    findings: tuple[str, ...] = ()
    evidence_trust: int = 0
    witness: ArtifactRef | None = None
    tool_records: tuple[object, ...] = ()
    false_positive_risk: float | None = None
    cost: CostProgressRecord = field(default_factory=CostProgressRecord)
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, Verdict):
            raise TypeError("verdict must be a Verdict")
        if not isinstance(self.evidence_trust, int) or isinstance(self.evidence_trust, bool):
            raise TypeError("evidence_trust must be an int")
        if not 0 <= self.evidence_trust <= 4:
            raise ValueError("evidence_trust must be in [0, 4]")
        if self.witness is not None and not isinstance(self.witness, ArtifactRef):
            raise TypeError("witness must be an ArtifactRef")
        if self.false_positive_risk is not None:
            if isinstance(self.false_positive_risk, bool) or not isinstance(
                self.false_positive_risk, (int, float)
            ):
                raise TypeError("false_positive_risk must be numeric")
            if not 0.0 <= self.false_positive_risk <= 1.0:
                raise ValueError("false_positive_risk must be in [0, 1]")
        try:
            json.dumps(dict(self.details), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("details must contain JSON values") from exc


class ToolResultCache:
    """Per-verification cache for deterministic tool calls."""

    _DEFAULT_TOOLS = frozenset({"python", "python_code", "pytest", "run_pytest", "lean_check"})

    def __init__(self, deterministic_tools: frozenset[str] | None = None) -> None:
        self.deterministic_tools = deterministic_tools or self._DEFAULT_TOOLS
        self._store: dict[str, object] = {}
        self.hits = 0
        self.misses = 0

    def cacheable(self, tool_id: str) -> bool:
        return tool_id in self.deterministic_tools

    def get(
        self,
        tool_id: str,
        args: Mapping[str, object],
        snapshot_ref: str | None,
    ) -> object | None:
        if not self.cacheable(tool_id):
            return None
        key = cache_key(tool_id, args, snapshot_ref)
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return None

    def put(
        self,
        tool_id: str,
        args: Mapping[str, object],
        snapshot_ref: str | None,
        result: object,
    ) -> None:
        if self.cacheable(tool_id):
            self._store[cache_key(tool_id, args, snapshot_ref)] = result

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "entries": len(self._store)}


class MajorityVerifier:
    """N-sample verifier with majority aggregation and evidence-gated trust."""

    verifier_id = "reasoning.majority"
    verifier_version = "1"

    def __init__(
        self,
        run_fn,
        *,
        n_runs: int = 5,
        early_stop_after: int = 3,
        context: object = None,
    ) -> None:
        if n_runs <= 0 or n_runs % 2 == 0:
            raise ValueError("n_runs must be a positive odd number")
        if early_stop_after < 0:
            raise ValueError("early_stop_after must be non-negative")
        self._run_fn = run_fn
        self._n_runs = n_runs
        self._early_stop_after = early_stop_after
        self._context = context

    def verify(
        self,
        submission: CandidateSubmission,
        *,
        ctx: object = None,
    ) -> VerificationReport:
        run_context = ctx if ctx is not None else self._context
        cache = ToolResultCache()
        outcomes: list[VerifierRunOutcome] = []
        errors = 0
        for index in range(self._n_runs):
            try:
                raw = _invoke_run(self._run_fn, submission, run_context, cache, index)
                outcomes.append(_coerce_outcome(raw))
            except Exception as exc:  # verifier failure is not candidate failure
                errors += 1
                outcomes.append(
                    VerifierRunOutcome(
                        verdict=Verdict.INCONCLUSIVE,
                        findings=("verifier execution failed",),
                        details={"error_type": type(exc).__name__},
                    )
                )
            if (
                self._early_stop_after
                and len(outcomes) >= self._early_stop_after
                and _leading_verdict_is_unbeatable(outcomes, self._n_runs)
            ):
                break
        return aggregate_verifier_judgments(
            outcomes,
            runs_configured=self._n_runs,
            early_stopped=len(outcomes) < self._n_runs,
            cache=cache,
            verifier_id=self.verifier_id,
            verifier_errors=errors,
        )


def _leading_verdict_is_unbeatable(
    outcomes: list[VerifierRunOutcome], runs_configured: int
) -> bool:
    """Whether no allocation of the remaining votes can tie or beat the leader."""

    counts = Counter(item.verdict for item in outcomes)
    ranked = counts.most_common()
    leader = ranked[0][1]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    remaining = runs_configured - len(outcomes)
    return leader > runner_up + remaining


def aggregate_verifier_judgments(
    outcomes: list[VerifierRunOutcome],
    *,
    runs_configured: int | None = None,
    early_stopped: bool = False,
    cache: ToolResultCache | None = None,
    verifier_id: str = "reasoning.majority",
    verifier_errors: int = 0,
) -> VerificationReport:
    """Aggregate independent votes into the shared schema report."""

    if not outcomes:
        return VerificationReport(
            verdict=Verdict.INCONCLUSIVE,
            trust_level=0,
            details={"runs_executed": 0, "fp_risk": 1.0},
        )
    counts = Counter(item.verdict for item in outcomes)
    ranked = counts.most_common()
    verdict = (
        Verdict.INCONCLUSIVE if len(ranked) > 1 and ranked[0][1] == ranked[1][1] else ranked[0][0]
    )
    # Majority voting is an LLM-agent triage layer.  It may preserve tool evidence
    # for audit, but it cannot turn model consensus (or a model-attributed witness)
    # into deterministic certification.
    trust = 1 if verdict is not Verdict.INCONCLUSIVE else 0
    fp_risk = 1.0
    failures: list[RepairableFailure] = []
    for item in outcomes:
        if item.verdict is verdict and verdict is Verdict.FAIL:
            for finding in item.findings:
                message = _sanitize_free_text(finding)
                if message:
                    failures.append(RepairableFailure(code="weak_judge_reject", message=message))
    results = [
        VerifierResult(
            verifier_id=f"{verifier_id}.vote-{index}",
            layer=VerifierLayer.WEAK,
            trust_level=min(item.evidence_trust, 1),
            verdict=item.verdict,
            score=1.0 if item.verdict is Verdict.PASS else 0.0,
            witness=item.witness,
            false_positive_risk=1.0,
            cost=item.cost,
            details=dict(item.details),
        )
        for index, item in enumerate(outcomes)
    ]
    total_cost = CostProgressRecord(verifier_calls=len(outcomes))
    for item in outcomes:
        total_cost = total_cost + item.cost
    details: dict[str, object] = {
        "runs_executed": len(outcomes),
        "runs_configured": runs_configured if runs_configured is not None else len(outcomes),
        "early_stopped": early_stopped,
        "fp_risk": fp_risk,
        "witness_valid": any(
            item.verdict is Verdict.PASS and item.witness is not None for item in outcomes
        ),
        "verifier_errors": verifier_errors,
    }
    if cache is not None:
        details["tool_cache"] = cache.stats()
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] <= 1:
        details["disagreement"] = True
    return VerificationReport(
        verdict=verdict,
        trust_level=trust,
        is_solve=False,
        failures=_dedup_failures(failures),
        votes=VoteSummary(
            n=len(outcomes),
            n_pass=counts.get(Verdict.PASS, 0),
            n_fail=counts.get(Verdict.FAIL, 0),
            n_inconclusive=counts.get(Verdict.INCONCLUSIVE, 0),
        ),
        results=results,
        cost=total_cost,
        details=details,
    )


def cache_key(tool_id: str, args: Mapping[str, object], snapshot_ref: str | None) -> str:
    payload = json.dumps(
        {"tool": tool_id, "args": dict(args), "snapshot": snapshot_ref},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _invoke_run(run_fn, submission, context, cache, index: int):
    parameters = list(inspect.signature(run_fn).parameters.values())
    positional = [submission, context, cache, index]
    positional_count = sum(
        p.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
        for p in parameters
    )
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in parameters):
        return run_fn(*positional)
    return run_fn(*positional[:positional_count])


def _coerce_outcome(value) -> VerifierRunOutcome:
    if isinstance(value, VerifierRunOutcome):
        return value
    if isinstance(value, Verdict):
        return VerifierRunOutcome(verdict=value)
    if isinstance(value, Mapping):
        verdict = value.get("verdict", Verdict.INCONCLUSIVE)
        if not isinstance(verdict, Verdict):
            verdict = Verdict(str(verdict).lower())
        findings = value.get("findings", value.get("feedback", ""))
        if isinstance(findings, str):
            findings = (findings,) if findings else ()
        return VerifierRunOutcome(
            verdict=verdict,
            findings=tuple(str(item) for item in findings or ()),
            evidence_trust=int(value.get("evidence_trust", 0)),
            witness=value.get("witness"),
            tool_records=tuple(value.get("tool_records", ())),
            false_positive_risk=value.get("false_positive_risk"),
            details={
                k: v
                for k, v in value.items()
                if k
                not in {
                    "verdict",
                    "findings",
                    "feedback",
                    "evidence_trust",
                    "witness",
                    "tool_records",
                    "false_positive_risk",
                }
            },
        )
    raise TypeError("run_fn must return VerifierRunOutcome, Verdict, or a mapping")


def _dedup_failures(failures: list[RepairableFailure]) -> list[RepairableFailure]:
    seen: set[tuple[str, str]] = set()
    unique: list[RepairableFailure] = []
    for failure in failures:
        key = (failure.code, failure.message)
        if key not in seen:
            seen.add(key)
            unique.append(failure)
    return unique


# Compatibility name used by the w1 design and earlier verifier experiments.
AgentVerifier = MajorityVerifier

__all__ = [
    "AgentVerifier",
    "MajorityVerifier",
    "ToolResultCache",
    "VerifierRunOutcome",
    "aggregate_verifier_judgments",
    "cache_key",
]
