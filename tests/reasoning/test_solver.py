"""GenerationSolver: tool-free LLM solver behind the frozen Solver protocol.

The candidate carries the FULL solution in ``answer_text`` (so the verifier can audit
the reasoning); ``declared_format`` records whether a boxed final answer is present.
The checkable answer is extracted downstream (see ``test_answers.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.reasoning.solver import GenerationSolver
from alphaapollo.schema import (
    Domain,
    ProblemView,
    RepairableFailure,
    Verdict,
    VerificationReport,
)


@dataclass
class ScriptedBackend:
    replies: list[str]
    requests: list[GenerationRequest] = field(default_factory=list)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        self.requests.append(request)
        return GenerationResponse(
            candidates=(GenerationCandidate(content=self.replies.pop(0)),),
            usage={"total_tokens": 7},
        )


def _view() -> ProblemView:
    return ProblemView(statement="Compute 40 + 2.", constraints=["Integer."], domain=Domain.MATH)


def test_propose_keeps_full_solution_and_flags_boxed() -> None:
    backend = ScriptedBackend(["Work: 40 + 2 = 42. \\boxed{42}"])
    solver = GenerationSolver(backend, model="m", session_id="s1", branch_id="main")

    candidate = solver.propose(_view())

    # Full reasoning is preserved for the verifier to audit; not reduced to "42".
    assert candidate.answer_text == "Work: 40 + 2 = 42. \\boxed{42}"
    assert candidate.declared_format == "boxed"
    assert extract_boxed_answer(candidate.answer_text) == "42"
    assert candidate.round == 0
    assert candidate.parent_candidate_id is None
    assert candidate.session_id == "s1"
    assert candidate.branch_id == "main"
    assert candidate.problem_view == _view()


def test_no_box_still_keeps_the_text_and_flags_none() -> None:
    backend = ScriptedBackend(["I think it is 42 but I won't box it."])
    solver = GenerationSolver(backend, model="m", session_id="s1")

    candidate = solver.propose(_view())

    assert candidate.declared_format is None
    assert candidate.answer_text == "I think it is 42 but I won't box it."


def test_revise_increments_round_links_parent_and_carries_feedback() -> None:
    backend = ScriptedBackend(["Sum is \\boxed{41}", "Recomputed 40+2. \\boxed{42}"])
    solver = GenerationSolver(backend, model="m", session_id="s1")

    first = solver.propose(_view())
    report = VerificationReport(
        verdict=Verdict.FAIL,
        trust_level=1,
        failures=[RepairableFailure(code="arith", message="Recompute the sum.")],
    )
    second = solver.revise(_view(), first, report)

    assert second.round == 1
    assert second.parent_candidate_id == first.candidate_id
    assert extract_boxed_answer(second.answer_text) == "42"
    revise_request = backend.requests[-1]
    joined = "\n".join(m["content"] for m in revise_request.messages)
    # FAIL feedback is carried (GT-free), and the prior FULL solution is shown back.
    assert "Recompute the sum." in joined
    assert "Sum is \\boxed{41}" in joined


def test_revise_on_weak_pass_does_not_say_rejected() -> None:
    # A weak PASS (trust 1, is_solve False) is not a rejection; the prompt must ask
    # for stronger justification, not tell the solver it was wrong.
    backend = ScriptedBackend(["\\boxed{42}", "Same answer, more rigor. \\boxed{42}"])
    solver = GenerationSolver(backend, model="m", session_id="s1")
    first = solver.propose(_view())
    weak_pass = VerificationReport(verdict=Verdict.PASS, trust_level=1, is_solve=False)

    solver.revise(_view(), first, weak_pass)

    joined = "\n".join(m["content"] for m in backend.requests[-1].messages).lower()
    assert "reject" not in joined
    assert "not yet certified" in joined
