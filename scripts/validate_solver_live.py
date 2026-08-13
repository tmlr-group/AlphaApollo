"""Live e2e validation of the PR #142 fixes against the real vLLM API (A100-1).

Proves the #1 fix on a real model: the candidate carries the FULL solution (so the
verifier can audit it), while the scored/packaged final answer is the extracted boxed
value. Runs one AIME problem through the real GenerationSolver + SingleBranchLoop and
checks:
  - candidate.answer_text is the full solution (much longer than the boxed value),
  - declared_format == "boxed" when the model boxed its answer,
  - extract_boxed_answer(answer_text) recovers the final answer,
  - that extracted answer scores against gold with the deterministic checker.

Usage (on A100-1, API bound to 127.0.0.1):
    /data/jinbo/envs/apollo-vllm/bin/python scripts/validate_solver_live.py [problem_index]
"""

from __future__ import annotations

import sys
from pathlib import Path

from alphaapollo.common.generation import OpenAICompatibleBackend
from alphaapollo.reasoning.eval.aime import check_aime_answer, load_aime2024
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.reasoning.eval.run_dir import RunDirLayout
from alphaapollo.reasoning.loop import SingleBranchLoop
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.solver import GenerationSolver
from alphaapollo.schema import (
    Domain,
    ProblemSpec,
    RepairableFailure,
    Verdict,
    VerificationReport,
)

BASE_URL = "http://127.0.0.1:18901/v1"
MODEL = "Qwen/Qwen3.5-27B"


class _NoCertify:
    """Single verify call, never certifies -- we only inspect the proposed candidate."""

    def verify(self, submission) -> VerificationReport:
        return VerificationReport(
            verdict=Verdict.FAIL,
            trust_level=1,
            failures=[RepairableFailure(code="noop", message="inspection only")],
        )


def main() -> int:
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    task = load_aime2024()[index]

    run = RunDirLayout(Path("runs/solver-live") / f"p{index:04d}").ensure()
    store = build_store(run.trajectory, run.artifacts)

    solver = GenerationSolver(
        OpenAICompatibleBackend(base_url=BASE_URL),
        model=MODEL,
        session_id=f"p{index:04d}",
        temperature=0.6,
        max_tokens=16384,
    )
    result = SingleBranchLoop(
        solver=solver, verifier=_NoCertify(), trajectory=store, max_rounds=1
    ).run(
        ProblemSpec(problem_statement=task.problem, domain=Domain.MATH),
        session_id=f"p{index:04d}",
    )
    store.close()

    candidate = result.candidates[-1]
    full = candidate.answer_text
    extracted = extract_boxed_answer(full)
    correct = check_aime_answer(extracted, task.gold_answer)

    print("=== PR #142 #1 fix — live solver validation ===")
    print("problem id      :", task.id)
    print("answer_text len :", len(full), "chars (full solution, not just the number)")
    print("declared_format :", candidate.declared_format)
    print("extracted answer:", repr(extracted), " gold:", repr(task.gold_answer))
    print("correct (checker):", correct)
    print("answer_text head:", repr(full[:120]))

    reasoning_preserved = candidate.declared_format == "boxed" and len(full) > len(extracted or "")
    print("reasoning preserved (full solution kept, not just the number):", reasoning_preserved)
    ok = reasoning_preserved and extracted is not None
    print("OVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
