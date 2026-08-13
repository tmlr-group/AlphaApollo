"""ProblemSession: run one problem end to end and score it, GT-isolated.

This is the eval/solve seam over :class:`SingleBranchLoop`. It builds a
``ProblemSpec``, runs propose -> verify -> revise, and scores the final answer
against the gold **outside** the loop.

Ground-truth isolation is a data-flow property here, enforced in one place: the
``gold`` answer flows into ``score_answer`` only. It never enters ``ProblemSpec``,
the loop, the solver, or the verifier -- the loop already projects a
``ProblemView`` that drops ``success_criteria``, so nothing the agents see can
carry it. This is API-level isolation, not an information-flow proof.

The ``TrajectoryStore`` is injected rather than owned: a certifying verifier must
write its witness into the *same* store the loop reads from (the loop re-resolves
every certifying witness by hash), so the caller builds one store and hands it to
both the verifier and this session. Use :meth:`build_store` for the common case.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.reasoning.loop import SingleBranchLoop
from alphaapollo.reasoning.protocols import Solver, Verifier
from alphaapollo.schema import Domain, ProblemSpec, SolutionPackage


def _normalize(answer: str) -> str:
    return str(answer).strip().rstrip(".").strip()


def score_answer(answer: str | None, gold: str | None) -> bool | None:
    """Compare a candidate answer to the gold; ``None`` if either is missing.

    This is the ONLY place gold is read. Keeping it out of the loop means it can
    never contaminate the trajectory or the verifier's judgment.
    """

    if gold is None or answer is None:
        return None
    return _normalize(answer) == _normalize(gold)


def build_store(jsonl_path: Path, artifact_root: Path) -> TrajectoryStore:
    """Build the trajectory store the loop and verifier must share."""

    return TrajectoryStore(
        jsonl_path=Path(jsonl_path),
        artifacts=ArtifactStore(Path(artifact_root)),
    )


@dataclass(frozen=True)
class SolveOutcome:
    outcome: str  # "solved" | "unsolved"
    final_answer: str | None
    rounds: int
    correct: bool | None  # scored vs gold OUTSIDE the loop; None when no gold given
    certified: bool  # a certified (FP=0) solve was reached
    package: SolutionPackage | None  # frozen schema object, only on a certified solve
    trajectory_location: str


class ProblemSession:
    """One problem end to end: propose -> verify -> revise, GT-isolated scoring."""

    def __init__(
        self,
        *,
        solver: Solver,
        verifier: Verifier,
        store: TrajectoryStore,
        session_id: str,
        branch_id: str = "main",
        max_rounds: int = 3,
    ) -> None:
        self._store = store
        self._loop = SingleBranchLoop(
            solver=solver,
            verifier=verifier,
            trajectory=store,
            max_rounds=max_rounds,
        )
        self._session_id = session_id
        self._branch_id = branch_id

    def run(
        self,
        problem_statement: str,
        *,
        domain: Domain = Domain.MATH,
        constraints: list[str] | None = None,
        gold: str | None = None,
    ) -> SolveOutcome:
        # GT isolation: ``gold`` is used only by ``score_answer`` below. It is not
        # part of the ProblemSpec and never reaches the loop/solver/verifier.
        problem = ProblemSpec(
            problem_statement=problem_statement,
            domain=domain,
            constraints=list(constraints or []),
        )
        result = self._loop.run(
            problem,
            session_id=self._session_id,
            branch_id=self._branch_id,
        )
        # The candidate carries the full solution; the scored "final answer" is the
        # boxed value extracted from it (falling back to the whole text if unboxed).
        if result.candidates:
            solution = result.candidates[-1].answer_text
            final_answer = extract_boxed_answer(solution) or solution
        else:
            final_answer = None
        return SolveOutcome(
            outcome="solved" if result.solved else "unsolved",
            final_answer=final_answer,
            rounds=len(result.candidates),
            correct=score_answer(final_answer, gold),
            certified=result.solved,
            package=result.package,
            trajectory_location=str(self._store.trajectory_ref().location),
        )
