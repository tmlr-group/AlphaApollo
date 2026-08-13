from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pytest

from alphaapollo.reasoning.verification import (
    DeterministicCheck,
    DeterministicVerifier,
    MajorityVerifier,
    PersistedDeterministicChecker,
    RecomputeResult,
    ToolResultCache,
    ValidatedWitness,
    VerificationRequest,
    VerificationResult,
    VerifierRunOutcome,
    request_fingerprint,
)


@dataclass(frozen=True)
class Ref:
    id: str
    hash: str
    type: str
    created_by: str


class MemoryWitnessStore:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put_blob(self, content: bytes, *, type_: str, created_by: str) -> Ref:
        digest = hashlib.sha256(content).hexdigest()
        self.blobs[digest] = content
        return Ref(id=digest, hash=digest, type=type_, created_by=created_by)

    def get_blob(self, ref: Ref) -> bytes:
        return self.blobs[ref.id]


def request(candidate: str = "The candidate derives the answer as 42.") -> VerificationRequest:
    return VerificationRequest("candidate-1", "Compute the answer.", candidate)


def test_persisted_deterministic_evidence_is_the_only_certifying_path() -> None:
    seen: list[VerificationRequest] = []

    def recompute(item: VerificationRequest) -> RecomputeResult:
        seen.append(item)
        return RecomputeResult(
            passed=True,
            trust_level=2,
            false_positive_risk=0.0,
            feedback="independent arithmetic matched",
            recompute_log=("evaluate the public expression exactly",),
        )

    checker = PersistedDeterministicChecker(
        recompute,
        store=MemoryWitnessStore(),
        checker_id="test.exact",
    )
    result = DeterministicVerifier(checker).verify(request())

    assert result.verdict == "pass"
    assert result.trust_level == 2
    assert result.false_positive_risk == 0.0
    assert result.certified is True
    assert result.witness is not None
    assert seen == [request()]


def test_deterministic_defaults_and_unpersisted_checks_cannot_certify() -> None:
    bare = DeterministicVerifier(lambda _request: True).verify(request())
    unpersisted = DeterministicVerifier(
        lambda _request: DeterministicCheck(
            passed=True,
            trust_level=2,
            false_positive_risk=0.0,
        )
    ).verify(request())

    assert bare.trust_level == 0
    assert bare.false_positive_risk == 1.0
    assert bare.certified is False
    assert unpersisted.verdict == "pass"
    assert unpersisted.certified is False


def test_arbitrary_checker_cannot_certify_a_forged_validated_witness() -> None:
    item = request()
    forged = ValidatedWitness(
        reference=Ref(
            id="forged",
            hash="forged",
            type="application/vnd.alphaapollo.verification-witness+json",
            created_by="reasoning.verification.deterministic:forged",
        ),
        request_sha256=request_fingerprint(item),
        checker_id="forged",
        checker_version="1",
    )

    result = DeterministicVerifier(
        lambda _request: DeterministicCheck(
            passed=True,
            witness=forged,
            trust_level=2,
            false_positive_risk=0.0,
        )
    ).verify(item)

    assert result.verdict == "pass"
    assert result.certified is False


def test_deterministic_mapping_string_false_fails_closed() -> None:
    result = DeterministicVerifier(
        lambda _request: {
            "passed": "false",
            "trust_level": 2,
            "false_positive_risk": 0.0,
        }
    ).verify(request())

    assert result.verdict == "fail"
    assert result.certified is False


def test_verification_result_rejects_impossible_certification_state() -> None:
    with pytest.raises(ValueError, match="certified results require"):
        VerificationResult(
            request_id="candidate-1",
            verdict="pass",
            trust_level=2,
            false_positive_risk=0.0,
            certified=True,
        )


def test_majority_vote_caps_trust_and_early_stops() -> None:
    calls: list[int] = []

    def run(_request, _context, _cache, index):  # noqa: ANN001
        calls.append(index)
        return VerifierRunOutcome(verdict="pass", findings=("looks good",))

    result = MajorityVerifier(run, n_runs=5, early_stop_after=3).verify(request())

    assert calls == [0, 1, 2]
    assert result.verdict == "pass"
    assert result.trust_level == 1
    assert result.certified is False
    assert result.details["votes"]["pass"] == 3
    assert result.details["early_stopped"] is True


def test_majority_does_not_stop_before_remaining_votes_can_overturn_leader() -> None:
    verdicts = iter(["pass"] * 3 + ["fail"] * 4)
    calls: list[int] = []

    def run(_request, _context, _cache, index):  # noqa: ANN001
        calls.append(index)
        return VerifierRunOutcome(verdict=next(verdicts))

    result = MajorityVerifier(run, n_runs=7, early_stop_after=3).verify(request())

    assert calls == list(range(7))
    assert result.verdict == "fail"
    assert result.details["early_stopped"] is False


def test_majority_tie_is_inconclusive_and_feedback_is_deduplicated() -> None:
    outcomes = iter(
        [
            VerifierRunOutcome(verdict="pass"),
            VerifierRunOutcome(verdict="fail", findings=("bad step",)),
            VerifierRunOutcome(verdict="pass"),
            VerifierRunOutcome(verdict="fail", findings=("bad step",)),
            VerifierRunOutcome(verdict="inconclusive"),
        ]
    )

    result = MajorityVerifier(lambda *_args: next(outcomes), n_runs=5, early_stop_after=0).verify(
        request()
    )

    assert result.verdict == "inconclusive"
    assert result.details["disagreement"] is True


def test_majority_never_promotes_claimed_deterministic_evidence() -> None:
    claimed = VerifierRunOutcome(
        verdict="pass",
        evidence_trust=4,
        witness=object(),
        false_positive_risk=0.0,
    )

    result = MajorityVerifier(lambda *_args: claimed, n_runs=1).verify(request())

    assert result.trust_level == 1
    assert result.false_positive_risk == 1.0
    assert result.witness is None
    assert result.certified is False
    assert result.details["vote_results"][0]["evidence_trust"] == 1


def test_tool_cache_never_caches_llm_and_is_scoped_by_snapshot() -> None:
    cache = ToolResultCache()

    cache.put("pytest", {"cmd": "pytest"}, "snapshot-a", {"exit": 0})
    assert cache.get("pytest", {"cmd": "pytest"}, "snapshot-a") == {"exit": 0}
    assert cache.get("pytest", {"cmd": "pytest"}, "snapshot-b") is None
    cache.put("llm_judge", {"prompt": "x"}, "snapshot-a", "pass")
    assert cache.get("llm_judge", {"prompt": "x"}, "snapshot-a") is None


def test_explicit_empty_tool_cache_allowlist_disables_every_tool() -> None:
    cache = ToolResultCache(frozenset())

    cache.put("pytest", {}, None, "result")

    assert cache.get("pytest", {}, None) is None
    assert cache.stats()["entries"] == 0
