"""Benchmark harness: run the single-branch loop over a problem set, GT-isolated.

For each problem it builds a per-session ``GenerationSolver`` and ``ProblemSession``,
runs propose -> verify -> revise, and scores the final answer against the gold with an
injected checker **outside** the loop. The verifier is injected (Shiyang's #125, or a
fake for tests) via a per-session factory, because a certifying verifier must share the
session's ``TrajectoryStore`` so its witnesses resolve.

This reports three distinct rates that must not be conflated:
- ``correct``: final answer matches gold (measured out of loop; needs gold).
- ``certified``: the loop reached an FP=0 certified solve (needs a witness-producing
  verifier; a bare LLM verifier can never certify).
- ``certified_correct``: certified AND correct -- the only cell that would expose a
  false positive if it ever diverged from ``certified``.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from alphaapollo.common.generation import GenerationBackend
from alphaapollo.reasoning.eval.aime import AimeProblem, check_aime_answer, load_aime2024
from alphaapollo.reasoning.protocols import Verifier
from alphaapollo.reasoning.session import ProblemSession, SolveOutcome, build_store
from alphaapollo.reasoning.solver import GenerationSolver
from alphaapollo.schema import Domain

__all__ = [
    "BenchmarkReport",
    "FalsePositiveCertificationError",
    "ProblemResult",
    "run_aime2024",
]


class FalsePositiveCertificationError(RuntimeError):
    """Raised when the loop certified a solve the checker cannot confirm correct.

    This is the benchmark-level FP=0 enforcement: certification means "we stand
    behind this answer as correct", so a certified-but-wrong (or certified-but-
    unscoreable) result is a contract violation that must fail loudly.
    """


@dataclass(frozen=True)
class ProblemResult:
    problem_id: str
    outcome: SolveOutcome
    correct: bool | None


@dataclass(frozen=True)
class BenchmarkReport:
    n: int
    n_correct: int
    n_certified: int
    n_certified_correct: int
    results: tuple[ProblemResult, ...]

    @property
    def correct_rate(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def certified_rate(self) -> float:
        return self.n_certified / self.n if self.n else 0.0

    @property
    def false_positive_certifications(self) -> int:
        """Certified but wrong -- must be zero if the FP=0 gate holds."""
        return self.n_certified - self.n_certified_correct


def _allocate_run_dir(parent: Path) -> Path:
    """Create and return the first unused ``run-NNNN`` directory under ``parent``."""

    for index in itertools.count():
        candidate = parent / f"run-{index:04d}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise AssertionError("unreachable")  # pragma: no cover


def run_aime2024(
    backend: GenerationBackend,
    *,
    model: str,
    verifier_factory: Callable[[str, object], Verifier],
    workdir: Path,
    problems: list[AimeProblem] | None = None,
    limit: int | None = None,
    max_rounds: int = 3,
) -> BenchmarkReport:
    """Run the loop over AIME 2024 and score against gold outside the loop.

    ``verifier_factory(session_id, store)`` builds the verifier for one problem; it
    receives the session's store so a certifying verifier can write resolvable
    witnesses. ``gold`` never enters the solver, verifier, or loop -- only the
    out-of-loop ``check_aime_answer``.
    """

    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a non-negative int")

    tasks = problems if problems is not None else load_aime2024()
    if limit is not None:
        tasks = tasks[:limit]

    # Each invocation gets its own run-NNNN directory under workdir, so reusing the
    # same workdir across calls cannot silently append to a prior run's trajectory.
    # Exclusive-create finds a genuinely unused suffix even when the run-* namespace
    # is sparse or contains unrelated names, and is race-safe across invocations.
    parent = Path(workdir)
    parent.mkdir(parents=True, exist_ok=True)
    base = _allocate_run_dir(parent)

    results: list[ProblemResult] = []
    for index, task in enumerate(tasks):
        # Session/store identity is derived from the run index, never the external
        # problem id, so a hostile or duplicate id cannot escape workdir or collide.
        run_token = f"p{index:04d}"
        store = build_store(base / f"{run_token}.jsonl", base / f"{run_token}-artifacts")
        # Release the store's file handle/lock deterministically per problem rather
        # than leaving it to GC; a long batch would otherwise accumulate open fds.
        try:
            solver = GenerationSolver(backend, model=model, session_id=run_token)
            verifier = verifier_factory(run_token, store)
            session = ProblemSession(
                solver=solver,
                verifier=verifier,
                store=store,
                session_id=run_token,
                max_rounds=max_rounds,
            )
            outcome = session.run(task.problem, domain=Domain.MATH)
            correct = check_aime_answer(outcome.final_answer, task.gold_answer)
            results.append(ProblemResult(problem_id=task.id, outcome=outcome, correct=correct))
        finally:
            store.close()

    # Fail-closed FP=0 enforcement: a certified result whose correctness we cannot
    # confirm (wrong or unscoreable) is a contract violation, not a report row.
    violations = [r.problem_id for r in results if r.outcome.certified and r.correct is not True]
    if violations:
        raise FalsePositiveCertificationError(f"certified but not verified-correct: {violations}")

    n_correct = sum(1 for r in results if r.correct is True)
    n_certified = sum(1 for r in results if r.outcome.certified)
    n_certified_correct = sum(1 for r in results if r.outcome.certified and r.correct is True)
    return BenchmarkReport(
        n=len(results),
        n_correct=n_correct,
        n_certified=n_certified,
        n_certified_correct=n_certified_correct,
        results=tuple(results),
    )
