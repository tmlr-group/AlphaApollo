"""Run one real-model E3 verifier experiment against the A100-1 Qwen API.

The experiment uses AIME 2024 I Problem 1 (dataset id 60), for which
``run_e3_verifier.py`` provides an exact GT-free recomputation.  Qwen produces
the candidate through the real ``GenerationSolver``; the deterministic verifier
persists a candidate-bound witness through the same store used by the loop.

Each invocation exclusively allocates:

    <output-parent>/run-NNNN/p0060/
      traj.jsonl
      artifacts/
      generation/
      summary.json
      REPLAY.md

Usage on A100-1:

    /data/jinbo/envs/apollo-vllm/bin/python \
      scripts/run_e3_verifier_live.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from run_e3_verifier import PROBLEM_ID, recompute_aime_2024_i_problem_1

from alphaapollo.common.generation import (
    GenerationBackend,
    GenerationRequest,
    GenerationResponse,
    OpenAICompatibleBackend,
)
from alphaapollo.reasoning.eval.aime import check_aime_answer, load_aime2024
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.reasoning.eval.run_dir import RunDirLayout
from alphaapollo.reasoning.loop import SingleBranchLoop
from alphaapollo.reasoning.session import build_store
from alphaapollo.reasoning.solver import GenerationSolver
from alphaapollo.reasoning.verifier import (
    DeterministicVerifier,
    PersistedDeterministicChecker,
)
from alphaapollo.schema import Domain, ProblemSpec

DEFAULT_BASE_URL = "http://127.0.0.1:18901/v1"
DEFAULT_MODEL = "Qwen/Qwen3.5-27B"


class RecordingBackend:
    """Persist exact semantic requests and responses in ``generation/``."""

    def __init__(self, backend: GenerationBackend, generation_dir: Path) -> None:
        self._backend = backend
        self._generation_dir = generation_dir
        self.records: list[dict[str, object]] = []

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        response = self._backend.generate(request)
        record: dict[str, object] = {
            "call_index": len(self.records),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "request": {
                "model": request.model,
                "messages": [dict(message) for message in request.messages],
                "sampling": {
                    "temperature": request.sampling.temperature,
                    "max_tokens": request.sampling.max_tokens,
                    "n": request.sampling.n,
                },
                "provider_options": dict(request.provider_options),
            },
            "response": {
                "candidates": [
                    {
                        "content": candidate.content,
                        "reasoning_content": candidate.reasoning_content,
                        "finish_reason": candidate.finish_reason,
                    }
                    for candidate in response.candidates
                ],
                "usage": dict(response.usage),
                "backend_metadata": dict(response.backend_metadata),
            },
        }
        path = self._generation_dir / f"call-{len(self.records):04d}.json"
        path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        self.records.append(record)
        return response


def _allocate_run(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    for index in itertools.count():
        candidate = parent / f"run-{index:04d}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        return candidate
    raise AssertionError("unreachable")


def _git_commit() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() or None if completed.returncode == 0 else None


def _replay(
    layout: RunDirLayout,
    *,
    problem_statement: str,
    result,
    witness_documents: list[dict[str, object]],
    summary: dict[str, object],
) -> None:
    lines = [
        "# E3 live verifier replay",
        "",
        "## Configuration",
        "",
        f"- model: `{summary['model']}`",
        f"- problem: AIME 2024 dataset id `{summary['problem_id']}`",
        f"- max rounds: `{summary['max_rounds']}`",
        f"- max output tokens: `{summary['max_tokens']}`",
        "",
        "## Public problem",
        "",
        problem_statement,
        "",
    ]
    for index, (candidate, report, witness) in enumerate(
        zip(result.candidates, result.reports, witness_documents, strict=True)
    ):
        verifier_result = report.results[0]
        lines.extend(
            [
                f"## Round {index}",
                "",
                "### Model reasoning and answer",
                "",
                candidate.answer_text,
                "",
                "### Deterministic verifier",
                "",
                f"- verdict: **{report.verdict.value}**",
                f"- trust: **{report.trust_level}**",
                f"- false-positive risk: **{verifier_result.false_positive_risk}**",
                f"- certified: **{report.is_solve}**",
                f"- witness: `artifacts/{verifier_result.witness.location}`",
                "",
                "Independent recomputation log:",
                "",
            ]
        )
        lines.extend(f"- {entry}" for entry in witness["recompute_log"])
        lines.append("")
    lines.extend(
        [
            "## Outcome",
            "",
            f"- event sequence: `{' -> '.join(summary['event_sequence'])}`",
            f"- final boxed answer: `{summary['final_answer']}`",
            f"- correct (scored outside the loop): **{summary['correct']}**",
            f"- certified: **{summary['certified']}**",
            f"- generation calls: **{summary['generation_calls']}**",
            f"- total provider tokens: **{summary['total_tokens']}**",
            "",
            "## Verified claims",
            "",
        ]
    )
    lines.extend(f"- {name}: **{value}**" for name, value in summary["claims"].items())
    layout.replay.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-parent",
        type=Path,
        default=Path("runs") / "e3-verifier-live",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()
    if args.max_rounds < 1:
        parser.error("--max-rounds must be at least one")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least one")

    task = next(problem for problem in load_aime2024() if problem.id == PROBLEM_ID)
    run_root = _allocate_run(args.output_parent.resolve())
    layout = RunDirLayout(run_root / f"p{int(PROBLEM_ID):04d}").ensure()
    recording = RecordingBackend(
        OpenAICompatibleBackend(base_url=args.base_url, timeout=900.0),
        layout.ensure_generation(),
    )
    session_id = f"e3-live-p{int(PROBLEM_ID):04d}"

    with build_store(layout.trajectory, layout.artifacts) as store:
        persisted = PersistedDeterministicChecker(
            recompute_aime_2024_i_problem_1,
            store=store,
            checker_id="aime2024.i.problem1.exact",
            checker_version="1",
        )
        result = SingleBranchLoop(
            solver=GenerationSolver(
                recording,
                model=args.model,
                session_id=session_id,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
            ),
            verifier=DeterministicVerifier(persisted),
            trajectory=store,
            max_rounds=args.max_rounds,
        ).run(
            ProblemSpec(problem_statement=task.problem, domain=Domain.MATH),
            session_id=session_id,
        )
        witness_documents = []
        for candidate, report in zip(result.candidates, result.reports, strict=True):
            witness = report.results[0].witness
            if witness is None:
                raise RuntimeError("deterministic verifier did not emit a witness")
            witness_documents.append(persisted.recorder.read(witness, submission=candidate))
        event_sequence = [event.type.value for event in store.read_events()]
        replay_event_sequence = [event.type.value for event in store.export()]

    final_answer = extract_boxed_answer(result.candidates[-1].answer_text)
    correct = check_aime_answer(final_answer, task.gold_answer)
    trajectory_text = layout.trajectory.read_text(encoding="utf-8").lower()
    gt_keys_absent = all(
        key not in trajectory_text
        for key in ('"gold"', '"gold_answer"', '"success_criteria"', '"expected_answer"')
    )
    total_tokens = sum(
        int(record["response"]["usage"].get("total_tokens", 0)) for record in recording.records
    )
    generation_files = sorted(layout.generation.glob("call-*.json"))
    reports = [
        {
            "round": index,
            "verdict": report.verdict.value,
            "trust_level": report.trust_level,
            "is_solve": report.is_solve,
            "false_positive_risk": report.results[0].false_positive_risk,
            "witness": report.results[0].witness.model_dump(mode="json"),
        }
        for index, report in enumerate(result.reports)
    ]
    claims = {
        "generation_captured": len(generation_files) == len(result.candidates) > 0,
        "deterministic_witnesses_resolve": len(witness_documents) == len(result.reports),
        "certified_implies_correct": not result.solved or correct is True,
        "gt_keys_absent_from_trajectory": gt_keys_absent,
        "replay_event_order_stable": event_sequence == replay_event_sequence,
    }
    summary: dict[str, object] = {
        "experiment": "E3-live",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model": args.model,
        "base_url": args.base_url,
        "model_context_tokens": 262144,
        "dataset": "AIME2024",
        "problem_id": PROBLEM_ID,
        "max_rounds": args.max_rounds,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "rounds": len(result.candidates),
        "generation_calls": len(recording.records),
        "total_tokens": total_tokens,
        "final_answer": final_answer,
        "correct": correct,
        "certified": result.solved,
        "reports": reports,
        "event_sequence": event_sequence,
        "claims": claims,
    }
    layout.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _replay(
        layout,
        problem_statement=task.problem,
        result=result,
        witness_documents=witness_documents,
        summary=summary,
    )

    complete = all(claims.values())
    print(f"E3 live verifier: {'PASS' if complete else 'FAIL'}")
    print(f"  run_dir={layout.root}")
    print(f"  rounds={len(result.candidates)} generation_calls={len(recording.records)}")
    print(f"  final_answer={final_answer!r} correct={correct} certified={result.solved}")
    print(f"  verdicts={[report.verdict.value for report in result.reports]}")
    print(f"  total_tokens={total_tokens}")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
