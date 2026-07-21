from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.verifier import (
    DeterministicCheck,
    DeterministicVerifier,
    MajorityVerifier,
    SingleAgentVerifier,
    ToolResultCache,
    VerifierRunOutcome,
)
from alphaapollo.schema import ArtifactRef, CandidateSubmission, Domain, ProblemView, Verdict


@dataclass
class ScriptedBackend:
    replies: list[str]
    requests: list[GenerationRequest] = field(default_factory=list)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return GenerationResponse(
            candidates=(GenerationCandidate(content=self.replies.pop(0)),),
            usage={"total_tokens": 17},
        )


def submission() -> CandidateSubmission:
    return CandidateSubmission(
        candidate_id="candidate-1",
        session_id="session-1",
        branch_id="main",
        round=0,
        answer_text="The candidate derives the answer as 42.",
        problem_view=ProblemView(
            statement="Compute the answer.",
            domain=Domain.MATH,
            constraints=["Return an integer."],
            # This legacy field must not enter the verifier prompt.
            success_criteria=["final_answer == 99991"],
        ),
    )


def test_single_agent_pass_is_a_weak_non_certifying_report() -> None:
    backend = ScriptedBackend(
        ["<verdict>PASS</verdict><feedback>Independent review agrees.</feedback>"]
    )

    report = SingleAgentVerifier(backend, model="test-model").verify(submission())

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 1
    assert report.is_solve is False
    assert report.failures == []
    assert report.cost.tokens == 17


def test_fail_feedback_is_a_repairable_report() -> None:
    backend = ScriptedBackend(
        ["<verdict>FAIL</verdict><feedback>The second step is unsupported.</feedback>"]
    )

    report = SingleAgentVerifier(backend, model="test-model").verify(submission())

    assert report.verdict is Verdict.FAIL
    assert report.failures[0].code == "weak_judge_reject"
    assert report.failures[0].message == "The second step is unsupported."


def test_malformed_response_is_inconclusive_and_gt_free() -> None:
    backend = ScriptedBackend(["I cannot determine this yet."])

    SingleAgentVerifier(backend, model="test-model").verify(submission())

    request = backend.requests[0]
    prompt = "\n".join(message["content"] for message in request.messages)
    assert "99991" not in prompt
    assert "success_criteria" not in prompt


def test_majority_vote_caps_llm_trust_and_early_stops() -> None:
    calls: list[int] = []

    def run(_submission, _context, _cache, index):
        calls.append(index)
        return VerifierRunOutcome(verdict=Verdict.PASS, findings=("looks good",))

    report = MajorityVerifier(run, n_runs=5, early_stop_after=3).verify(submission())

    assert calls == [0, 1, 2]
    assert report.verdict is Verdict.PASS
    assert report.trust_level == 1
    assert report.is_solve is False
    assert report.votes is not None and report.votes.n_pass == 3
    assert report.details["early_stopped"] is True


def test_majority_tie_is_inconclusive_and_feedback_is_deduplicated() -> None:
    outcomes = iter(
        [
            VerifierRunOutcome(verdict=Verdict.PASS),
            VerifierRunOutcome(verdict=Verdict.FAIL, findings=("bad step",)),
            VerifierRunOutcome(verdict=Verdict.PASS),
            VerifierRunOutcome(verdict=Verdict.FAIL, findings=("bad step",)),
            VerifierRunOutcome(verdict=Verdict.INCONCLUSIVE),
        ]
    )

    report = MajorityVerifier(lambda *_args: next(outcomes), n_runs=5, early_stop_after=0).verify(
        submission()
    )

    assert report.verdict is Verdict.INCONCLUSIVE
    assert report.details["disagreement"] is True


def test_deterministic_evidence_is_the_only_certifying_path() -> None:
    seen: list[CandidateSubmission] = []

    def check(candidate):
        seen.append(candidate)
        return DeterministicCheck(
            passed=True,
            trust_level=2,
            feedback="recomputed without the expected answer",
            witness=ArtifactRef(id="witness-1", hash="a" * 64),
        )

    report = DeterministicVerifier(check).verify(submission())

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2
    assert report.is_solve is True
    assert seen[0].problem_view.success_criteria == []
    assert "expected answer" not in report.results[0].details["feedback"]


def test_deterministic_pass_without_witness_cannot_certify() -> None:
    report = DeterministicVerifier(
        lambda _candidate: DeterministicCheck(passed=True, trust_level=2)
    ).verify(submission())

    assert report.verdict is Verdict.PASS
    assert report.trust_level == 2
    assert report.is_solve is False


def test_tool_cache_never_caches_llm_and_is_scoped_by_snapshot() -> None:
    cache = ToolResultCache()

    cache.put("pytest", {"cmd": "pytest"}, "snapshot-a", {"exit": 0})
    assert cache.get("pytest", {"cmd": "pytest"}, "snapshot-a") == {"exit": 0}
    assert cache.get("pytest", {"cmd": "pytest"}, "snapshot-b") is None
    cache.put("llm_judge", {"prompt": "x"}, "snapshot-a", "pass")
    assert cache.get("llm_judge", {"prompt": "x"}, "snapshot-a") is None
