"""Advisory majority aggregation for independent verifier judgments."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from alphaapollo.reasoning.verification.base import (
    VerificationRequest,
    VerificationResult,
    VerificationVerdict,
    Verifier,
    _validate_result_batch,
)


@dataclass(frozen=True, slots=True)
class VerifierRunOutcome:
    """One independent advisory vote and any model-attributed evidence."""

    verdict: VerificationVerdict | str
    findings: tuple[str, ...] = ()
    evidence_trust: int = 0
    witness: object | None = None
    false_positive_risk: float | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, str):
            raise TypeError("verdict must be a string")
        verdict = self.verdict.strip().lower()
        if verdict not in {"pass", "fail", "inconclusive"}:
            raise ValueError("verdict must be pass, fail, or inconclusive")
        findings = tuple(self.findings)
        if any(not isinstance(finding, str) for finding in findings):
            raise TypeError("findings must contain strings")
        if isinstance(self.evidence_trust, bool) or not isinstance(self.evidence_trust, int):
            raise TypeError("evidence_trust must be an int")
        if not 0 <= self.evidence_trust <= 4:
            raise ValueError("evidence_trust must be in [0, 4]")
        if self.false_positive_risk is not None:
            if isinstance(self.false_positive_risk, bool) or not isinstance(
                self.false_positive_risk, (int, float)
            ):
                raise TypeError("false_positive_risk must be numeric")
            if not 0.0 <= self.false_positive_risk <= 1.0:
                raise ValueError("false_positive_risk must be in [0, 1]")
        details = dict(self.details)
        try:
            json.dumps(details, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("details must contain JSON values") from exc
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "findings", findings)
        object.__setattr__(self, "details", details)
        if self.false_positive_risk is not None:
            object.__setattr__(self, "false_positive_risk", float(self.false_positive_risk))


class ToolResultCache:
    """Per-request cache for explicitly deterministic tool calls."""

    _DEFAULT_TOOLS = frozenset({"python", "python_code", "pytest", "run_pytest", "lean_check"})

    def __init__(self, deterministic_tools: frozenset[str] | None = None) -> None:
        selected = self._DEFAULT_TOOLS if deterministic_tools is None else deterministic_tools
        if not isinstance(selected, frozenset) or any(
            not isinstance(tool_id, str) or not tool_id for tool_id in selected
        ):
            raise TypeError("deterministic_tools must be a frozenset of non-empty strings")
        self.deterministic_tools = selected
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


class MajorityVerifier(Verifier):
    """N-sample advisory verifier; model consensus can never certify."""

    verifier_id = "reasoning.majority"
    verifier_version = "1"

    def __init__(
        self,
        run_fn: object,
        *,
        n_runs: int = 5,
        early_stop_after: int = 3,
        context: object = None,
    ) -> None:
        if not callable(run_fn):
            raise TypeError("run_fn must be callable")
        if (
            isinstance(n_runs, bool)
            or not isinstance(n_runs, int)
            or n_runs <= 0
            or n_runs % 2 == 0
        ):
            raise ValueError("n_runs must be a positive odd number")
        if (
            isinstance(early_stop_after, bool)
            or not isinstance(early_stop_after, int)
            or early_stop_after < 0
        ):
            raise ValueError("early_stop_after must be a non-negative int")
        self._run_fn = run_fn
        self._n_runs = n_runs
        self._early_stop_after = early_stop_after
        self._context = context

    def verify_batch(
        self,
        requests: Sequence[VerificationRequest],
    ) -> list[VerificationResult]:
        materialized = _coerce_requests(requests)
        results = [self._verify_one(request) for request in materialized]
        return _validate_result_batch(materialized, results, verifier=type(self).__name__)

    def _verify_one(self, request: VerificationRequest) -> VerificationResult:
        cache = ToolResultCache()
        outcomes: list[VerifierRunOutcome] = []
        errors = 0
        for index in range(self._n_runs):
            try:
                raw = _invoke_run(self._run_fn, request, self._context, cache, index)
                outcomes.append(_coerce_outcome(raw))
            except Exception as exc:  # noqa: BLE001 - a verifier error is not candidate failure
                errors += 1
                outcomes.append(
                    VerifierRunOutcome(
                        verdict="inconclusive",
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
            request,
            outcomes,
            runs_configured=self._n_runs,
            early_stopped=len(outcomes) < self._n_runs,
            cache=cache,
            verifier_errors=errors,
        )


def aggregate_verifier_judgments(
    request: VerificationRequest,
    outcomes: Sequence[VerifierRunOutcome],
    *,
    runs_configured: int | None = None,
    early_stopped: bool = False,
    cache: ToolResultCache | None = None,
    verifier_errors: int = 0,
) -> VerificationResult:
    """Aggregate votes while forcing advisory trust and FP risk."""

    materialized = tuple(outcomes)
    if not materialized:
        return VerificationResult(
            request_id=request.request_id,
            verdict="inconclusive",
            details={"runs_executed": 0, "runs_configured": runs_configured or 0},
        )
    if not all(isinstance(item, VerifierRunOutcome) for item in materialized):
        raise TypeError("outcomes must contain only VerifierRunOutcome objects")
    counts = Counter(item.verdict for item in materialized)
    ranked = counts.most_common()
    verdict = "inconclusive" if len(ranked) > 1 and ranked[0][1] == ranked[1][1] else ranked[0][0]
    feedback = ""
    if verdict == "fail":
        feedback = "\n".join(
            _deduplicate(
                finding.strip()
                for item in materialized
                if item.verdict == verdict
                for finding in item.findings
                if finding.strip()
            )
        )
    vote_results = [
        {
            "verdict": item.verdict,
            "findings": list(item.findings),
            "evidence_trust": min(item.evidence_trust, 1),
            "witness": item.witness,
            "false_positive_risk": 1.0,
            "details": dict(item.details),
        }
        for item in materialized
    ]
    details: dict[str, Any] = {
        "runs_executed": len(materialized),
        "runs_configured": runs_configured if runs_configured is not None else len(materialized),
        "early_stopped": early_stopped,
        "verifier_errors": verifier_errors,
        "votes": {
            "n": len(materialized),
            "pass": counts.get("pass", 0),
            "fail": counts.get("fail", 0),
            "inconclusive": counts.get("inconclusive", 0),
        },
        "vote_results": vote_results,
    }
    if cache is not None:
        details["tool_cache"] = cache.stats()
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] <= 1:
        details["disagreement"] = True
    return VerificationResult(
        request_id=request.request_id,
        verdict=verdict,
        feedback=feedback,
        details=details,
        trust_level=1 if verdict != "inconclusive" else 0,
        false_positive_risk=1.0,
        witness=None,
        certified=False,
    )


def cache_key(tool_id: str, args: Mapping[str, object], snapshot_ref: str | None) -> str:
    payload = json.dumps(
        {"tool": tool_id, "args": dict(args), "snapshot": snapshot_ref},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _leading_verdict_is_unbeatable(
    outcomes: Sequence[VerifierRunOutcome],
    runs_configured: int,
) -> bool:
    counts = Counter(item.verdict for item in outcomes)
    ranked = counts.most_common()
    leader = ranked[0][1]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    remaining = runs_configured - len(outcomes)
    return leader > runner_up + remaining


def _invoke_run(run_fn: object, request: object, context: object, cache: object, index: int):
    parameters = list(inspect.signature(run_fn).parameters.values())
    positional = [request, context, cache, index]
    positional_count = sum(
        parameter.kind
        in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
        for parameter in parameters
    )
    if any(parameter.kind is inspect.Parameter.VAR_POSITIONAL for parameter in parameters):
        return run_fn(*positional)
    return run_fn(*positional[:positional_count])


def _coerce_outcome(value: object) -> VerifierRunOutcome:
    if isinstance(value, VerifierRunOutcome):
        return value
    if isinstance(value, str):
        return VerifierRunOutcome(verdict=value)
    if isinstance(value, Mapping):
        findings = value.get("findings", value.get("feedback", ""))
        if isinstance(findings, str):
            findings = (findings,) if findings else ()
        return VerifierRunOutcome(
            verdict=str(value.get("verdict", "inconclusive")),
            findings=tuple(str(item) for item in findings or ()),
            evidence_trust=int(value.get("evidence_trust", 0)),
            witness=value.get("witness"),
            false_positive_risk=value.get("false_positive_risk"),
            details={
                key: item
                for key, item in value.items()
                if key
                not in {
                    "verdict",
                    "findings",
                    "feedback",
                    "evidence_trust",
                    "witness",
                    "false_positive_risk",
                }
            },
        )
    raise TypeError("run_fn must return VerifierRunOutcome, a verdict string, or a mapping")


def _coerce_requests(
    requests: Sequence[VerificationRequest],
) -> tuple[VerificationRequest, ...]:
    if isinstance(requests, (str, bytes)) or not isinstance(requests, Sequence):
        raise TypeError("requests must be a sequence of VerificationRequest objects")
    materialized = tuple(requests)
    for index, request in enumerate(materialized):
        if not isinstance(request, VerificationRequest):
            raise TypeError(f"requests[{index}] must be a VerificationRequest")
    return materialized


def _deduplicate(values: Sequence[str] | Any) -> list[str]:
    return list(dict.fromkeys(values))


__all__ = [
    "MajorityVerifier",
    "ToolResultCache",
    "VerifierRunOutcome",
    "aggregate_verifier_judgments",
    "cache_key",
]
