"""GenerationSolver: tool-free LLM solver behind the frozen Solver protocol."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphaapollo.common.generation import (
    GenerationCandidate,
    GenerationRequest,
    GenerationResponse,
)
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


def test_propose_extracts_boxed_answer_and_stamps_identity() -> None:
    backend = ScriptedBackend(["Work: 40 + 2 = 42. \\boxed{42}"])
    solver = GenerationSolver(backend, model="m", session_id="s1", branch_id="main")

    candidate = solver.propose(_view())

    assert candidate.answer_text == "42"
    assert candidate.declared_format == "boxed"
    assert candidate.round == 0
    assert candidate.parent_candidate_id is None
    assert candidate.session_id == "s1"
    assert candidate.branch_id == "main"
    assert candidate.problem_view == _view()


def test_no_box_falls_back_to_full_text() -> None:
    backend = ScriptedBackend(["I think it is 42 but I won't box it."])
    solver = GenerationSolver(backend, model="m", session_id="s1")

    candidate = solver.propose(_view())

    assert candidate.declared_format is None
    assert "42" in candidate.answer_text


def test_revise_increments_round_links_parent_and_carries_feedback() -> None:
    backend = ScriptedBackend(["\\boxed{41}", "Recomputed. \\boxed{42}"])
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
    assert second.answer_text == "42"
    # The revise prompt carried the canonical feedback, not the gold answer.
    revise_request = backend.requests[-1]
    joined = "\n".join(m["content"] for m in revise_request.messages)
    assert "Recompute the sum." in joined


def test_last_box_wins_when_multiple() -> None:
    backend = ScriptedBackend(["First guess \\boxed{7}, on reflection \\boxed{42}"])
    solver = GenerationSolver(backend, model="m", session_id="s1")

    assert solver.propose(_view()).answer_text == "42"


# --- Codex 2nd-pass regressions: boxed extraction edge cases ---


def test_nested_latex_box_is_extracted_whole() -> None:
    backend = ScriptedBackend(["Final: \\boxed{\\text{204}}"])
    solver = GenerationSolver(backend, model="m", session_id="s1")
    assert solver.propose(_view()).answer_text == "204"


def test_unclosed_box_falls_back_not_truncated() -> None:
    backend = ScriptedBackend(["oops \\boxed{204 and the rest is missing"])
    solver = GenerationSolver(backend, model="m", session_id="s1")
    candidate = solver.propose(_view())
    assert candidate.declared_format is None  # no closed box -> fallback


def test_frac_box_is_kept_whole_for_the_checker() -> None:
    backend = ScriptedBackend(["\\boxed{\\frac{408}{2}}"])
    solver = GenerationSolver(backend, model="m", session_id="s1")
    # Kept intact (a \frac is unscoreable by the integer checker, which is safe).
    assert solver.propose(_view()).answer_text == "\\frac{408}{2}"
