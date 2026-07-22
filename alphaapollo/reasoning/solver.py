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
from alphaapollo.schema import CandidateSubmission, ProblemView, VerificationReport

__all__ = ["GenerationSolver"]

_BOXED_MARKER = "\\boxed{"
_LATEX_WRAPPERS = ("\\text", "\\mathrm", "\\mathbf", "\\mathit")

_SOLVER_SYSTEM = (
    "You are a careful problem solver. Work step by step and put the final answer "
    "in \\boxed{...}. Only the boxed value is graded."
)


def _normalize_latex(value: str) -> str:
    """Unwrap one layer of common LaTeX answer wrappers and math delimiters."""

    v = value.strip()
    for wrapper in _LATEX_WRAPPERS:
        if v.startswith(wrapper + "{") and v.endswith("}"):
            v = v[len(wrapper) + 1 : -1].strip()
            break
    if len(v) >= 2 and v[0] == "$" and v[-1] == "$":
        v = v[1:-1].strip()
    return v


def _extract_answer(text: str) -> str | None:
    """Return the last balanced ``\\boxed{...}`` content, normalized, or None.

    A balanced-brace scan (not a flat regex) so nested LaTeX like
    ``\\boxed{\\text{204}}`` or ``\\boxed{\\frac{408}{2}}`` is captured whole. An
    unclosed box returns None rather than a truncated fragment.
    """

    start = text.rfind(_BOXED_MARKER)
    if start == -1:
        return None
    i = start + len(_BOXED_MARKER)
    depth = 1
    chars: list[str] = []
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return _normalize_latex("".join(chars)).strip()
        chars.append(ch)
        i += 1
    return None  # unclosed \boxed{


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
        answer = _extract_answer(text)
        return CandidateSubmission(
            candidate_id=f"{self._session_id}-{self._branch_id}-r{round_index}",
            session_id=self._session_id,
            branch_id=self._branch_id,
            round=round_index,
            answer_text=answer if answer is not None else text,
            declared_format="boxed" if answer is not None else None,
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
        feedback_block = (
            f"\n\nA verifier rejected your previous answer with this feedback:\n{feedback}"
            if feedback
            else "\n\nA verifier rejected your previous answer. Reconsider it."
        )
        return [
            {"role": "system", "content": _SOLVER_SYSTEM},
            {"role": "user", "content": self._problem_text(problem)},
            {"role": "assistant", "content": candidate.answer_text},
            {
                "role": "user",
                "content": (
                    f"{feedback_block}\n\nProduce a corrected solution with a new \\boxed{{...}}."
                ),
            },
        ]
