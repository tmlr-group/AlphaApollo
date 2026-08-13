"""A concrete, tool-free generation Solver for the single-branch loop.

This is Reasoning-owned policy: it turns a GT-free ``ProblemView`` into a
``CandidateSubmission`` by calling an injected, backend-neutral
``GenerationBackend`` (see ``alphaapollo.common.generation``). It deliberately
does not use tools or a sandbox -- those seams (#102/#108) are not on this base
yet, so this solver produces a single generated answer per round.

Session identity is a construction argument because the frozen ``Solver`` protocol
(`propose(problem)` / `revise(problem, candidate, report)`) does not carry it, yet
the loop validates that every candidate belongs to the running session/branch.
The composition root (an eval harness or workflow) builds one solver per session.
"""

from __future__ import annotations

from alphaapollo.common.generation import GenerationBackend, GenerationRequest, SamplingOptions
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.schema import CandidateSubmission, ProblemView, Verdict, VerificationReport

__all__ = ["GenerationSolver"]

_SOLVER_SYSTEM = (
    "You are a careful problem solver. Work step by step and put the final answer "
    "in \\boxed{...}. Only the boxed value is graded."
)


class GenerationSolver:
    """Single-shot-per-round LLM solver behind the frozen ``Solver`` protocol."""

    def __init__(
        self,
        backend: GenerationBackend,
        *,
        model: str,
        session_id: str,
        branch_id: str = "main",
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> None:
        if not session_id.strip():
            raise ValueError("session_id must be non-empty")
        self._backend = backend
        self._model = model
        self._session_id = session_id
        self._branch_id = branch_id
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)

    def propose(self, problem: ProblemView) -> CandidateSubmission:
        text = self._generate(self._propose_messages(problem))
        return self._candidate(problem, text, round_index=0, parent=None)

    def revise(
        self,
        problem: ProblemView,
        candidate: CandidateSubmission,
        report: VerificationReport,
    ) -> CandidateSubmission:
        text = self._generate(self._revise_messages(problem, candidate, report))
        return self._candidate(
            problem,
            text,
            round_index=candidate.round + 1,
            parent=candidate.candidate_id,
        )

    def _candidate(
        self,
        problem: ProblemView,
        text: str,
        *,
        round_index: int,
        parent: str | None,
    ) -> CandidateSubmission:
        # The candidate carries the FULL solution so the verifier can audit the
        # reasoning (D-06). The checkable final answer is extracted downstream, at the
        # points that consume "the answer" (eval scorer, SolutionPackage, verifier);
        # `declared_format` records whether a boxed final answer is present.
        text = text.strip()
        has_box = extract_boxed_answer(text) is not None
        return CandidateSubmission(
            candidate_id=f"{self._session_id}-{self._branch_id}-r{round_index}",
            session_id=self._session_id,
            branch_id=self._branch_id,
            round=round_index,
            answer_text=text,
            declared_format="boxed" if has_box else None,
            parent_candidate_id=parent,
            problem_view=problem,
        )

    def _generate(self, messages: list[dict[str, str]]) -> str:
        response = self._backend.generate(
            GenerationRequest(
                model=self._model,
                messages=messages,
                sampling=SamplingOptions(
                    temperature=self._temperature,
                    max_tokens=self._max_tokens,
                ),
            )
        )
        return response.first.content

    @staticmethod
    def _problem_text(problem: ProblemView) -> str:
        constraints = "".join(f"\n- {item}" for item in problem.constraints)
        constraints_text = f"\nConstraints:{constraints}" if constraints else ""
        return f"Problem:\n{problem.statement}{constraints_text}"

    def _propose_messages(self, problem: ProblemView) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": _SOLVER_SYSTEM},
            {"role": "user", "content": self._problem_text(problem)},
        ]

    def _revise_messages(
        self,
        problem: ProblemView,
        candidate: CandidateSubmission,
        report: VerificationReport,
    ) -> list[dict[str, str]]:
        # Only failures[].message is the canonical, GT-free feedback channel.
        feedback = "\n".join(f"- {failure.message}" for failure in report.failures)
        # A PASS that did not certify (weak verifier: trust 1, is_solve False) is not a
        # rejection -- do not tell the solver it was wrong, or it may rewrite a correct
        # answer. Ask it to STRENGTHEN the same answer instead. Only a FAIL is a
        # rejection to correct. In both cases any failure messages are relayed as gaps.
        if report.verdict is Verdict.PASS:
            reason = (
                "Your previous answer was accepted but not yet certified. Keep the same "
                "answer and make the reasoning rigorous enough for a deterministic checker "
                "to confirm."
            )
            if feedback:
                reason += f"\nGaps to close:\n{feedback}"
            ask = "Produce a strengthened solution with the final answer in \\boxed{...}."
        else:
            reason = (
                f"A verifier found problems with your previous answer:\n{feedback}"
                if feedback
                else "A verifier rejected your previous answer. Reconsider it."
            )
            ask = "Produce a corrected solution with a new \\boxed{...}."
        return [
            {"role": "system", "content": _SOLVER_SYSTEM},
            {"role": "user", "content": self._problem_text(problem)},
            {"role": "assistant", "content": candidate.answer_text},
            {"role": "user", "content": f"\n\n{reason}\n\n{ask}"},
        ]
