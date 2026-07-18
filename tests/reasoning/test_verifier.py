from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.verifier import SingleAgentVerifier
from alphaapollo.schema import CandidateSubmission, Domain, ProblemView, Verdict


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
