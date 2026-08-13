# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Small GT-isolated benchmark harness over canonical Workflow execution."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path

from alphaapollo.reasoning.eval.aime import AimeProblem, check_aime_answer, load_aime2024
from alphaapollo.reasoning.eval.answers import extract_final_answer
from alphaapollo.reasoning.eval.batch import _write_trajectory_projection
from alphaapollo.reasoning.eval.config import coerce_config, run_config_for_cell
from alphaapollo.reasoning.runtime import AgentResult
from alphaapollo.reasoning.verification import VerificationResult
from alphaapollo.workflows.main import run_workflow
from alphaapollo.workflows.workflow import WorkflowInput, WorkflowResult

__all__ = [
    "BenchmarkOutcome",
    "BenchmarkReport",
    "FalsePositiveCertificationError",
    "ProblemResult",
    "run_aime2024",
]


class FalsePositiveCertificationError(RuntimeError):
    """Raised when a canonical certified result fails out-of-band scoring."""


@dataclass(frozen=True, slots=True)
class BenchmarkOutcome:
    """Evaluation projection of one canonical ``WorkflowResult``."""

    outcome: str
    final_answer: str | None
    rounds: int
    correct: bool | None
    certified: bool
    workflow_result: WorkflowResult
    trajectory_location: str


@dataclass(frozen=True, slots=True)
class ProblemResult:
    problem_id: str
    outcome: BenchmarkOutcome
    correct: bool | None


@dataclass(frozen=True, slots=True)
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
        return self.n_certified - self.n_certified_correct


def _allocate_run_dir(parent: Path) -> Path:
    for index in itertools.count():
        candidate = parent / f"run-{index:04d}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise AssertionError("unreachable")  # pragma: no cover


def run_aime2024(
    config: object,
    *,
    workdir: Path,
    problems: list[AimeProblem] | None = None,
    limit: int | None = None,
) -> BenchmarkReport:
    """Run one canonical Workflow batch and score gold strictly out of band.

    ``config`` accepts :class:`EvaluationRunConfig`, canonical ``RunConfig``, or
    their mapping form.  Backend/verifier object injection was a legacy harness
    seam and is intentionally absent: callers select resources in ``RunConfig``.
    """

    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a non-negative int")
    normalized = coerce_config(config)
    tasks = problems if problems is not None else load_aime2024()
    if limit is not None:
        tasks = tasks[:limit]

    parent = Path(workdir)
    parent.mkdir(parents=True, exist_ok=True)
    base = _allocate_run_dir(parent)
    canonical = run_config_for_cell(
        normalized,
        run_dir=base,
        condition="no_tool",
        seed=normalized.evaluation.seed_base,
    )
    inputs = tuple(
        WorkflowInput(
            input_id=f"p{index:04d}",
            problem=task.problem,
            metadata={"problem_id": task.id, "year": task.year},
        )
        for index, task in enumerate(tasks)
    )
    workflow_results = run_workflow(canonical, inputs=inputs)
    if len(workflow_results) != len(tasks):
        raise RuntimeError(
            "canonical run_workflow did not return one ordered result per benchmark input"
        )

    results: list[ProblemResult] = []
    for index, (task, workflow_result) in enumerate(zip(tasks, workflow_results, strict=True)):
        trajectory_path = base / f"p{index:04d}.jsonl"
        _write_trajectory_projection(
            workflow_result,
            trajectory_path,
            session_id=f"p{index:04d}",
        )
        text = _output_text(workflow_result.output)
        final_answer = extract_final_answer(text) or (text.strip() or None)
        correct = check_aime_answer(final_answer, task.gold_answer)
        selected_steps = [
            step
            for step in workflow_result.steps
            if workflow_result.selected_branch_index is None
            or step.branch_index == workflow_result.selected_branch_index
        ]
        verifications = [
            step.output for step in selected_steps if isinstance(step.output, VerificationResult)
        ]
        certified = _final_output_is_certified(workflow_result)
        outcome = BenchmarkOutcome(
            outcome="solved" if workflow_result.status == "completed" else "unsolved",
            final_answer=final_answer,
            rounds=len(verifications),
            correct=correct,
            certified=certified,
            workflow_result=workflow_result,
            trajectory_location=str(trajectory_path.resolve()),
        )
        results.append(ProblemResult(problem_id=task.id, outcome=outcome, correct=correct))

    violations = [
        result.problem_id
        for result in results
        if result.outcome.certified and result.correct is not True
    ]
    if violations:
        raise FalsePositiveCertificationError(f"certified but not verified-correct: {violations}")

    n_correct = sum(result.correct is True for result in results)
    n_certified = sum(result.outcome.certified for result in results)
    n_certified_correct = sum(
        result.outcome.certified and result.correct is True for result in results
    )
    return BenchmarkReport(
        n=len(results),
        n_correct=n_correct,
        n_certified=n_certified,
        n_certified_correct=n_certified_correct,
        results=tuple(results),
    )


def _output_text(output: object) -> str:
    if isinstance(output, AgentResult):
        return output.final_text
    if isinstance(output, VerificationResult) and output.agent_result is not None:
        return output.agent_result.final_text
    return ""


def _final_output_is_certified(_result: WorkflowResult) -> bool:
    """Fail closed until WorkflowResult carries a final-output witness binding.

    A verification step certifies the candidate it received.  The canonical
    vanilla topology subsequently runs a finalizer, whose ``AgentResult`` is a
    different object and may change that candidate.  ``WorkflowResult`` currently
    retains both steps but not the original ``VerificationRequest`` (or an
    equivalent candidate digest) needed to prove that its selected output is the
    certified text.  Treating any earlier certificate as a certificate for the
    finalizer would therefore transfer trust across an unverified model call.

    Issue #186 owns the durable reference/recorder contract needed for that
    binding.  Until it lands, evaluation reports no final-output certification;
    correctness remains independently scored out of band.
    """

    return False
