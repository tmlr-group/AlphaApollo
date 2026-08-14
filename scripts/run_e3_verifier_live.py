#!/usr/bin/env python3
"""Run a real-model E3 experiment through canonical Runtime and Workflow APIs."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_e3_verifier import (
    PROBLEM_ID,
    PassthroughRuntime,
    TextOnlyEnvironment,
    append_workflow_evidence,
    build_store,
    e3_workflow,
    recompute_aime_2024_i_problem_1,
    verification_pairs,
)

from alphaapollo.reasoning.eval.aime import check_aime_answer, load_aime2024
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.reasoning.eval.run_dir import RunDirLayout
from alphaapollo.reasoning.runtime import AgentResult, AlphaApolloAgentRuntime
from alphaapollo.reasoning.verification import (
    DeterministicVerifier,
    PersistedDeterministicChecker,
    ValidatedWitness,
)
from alphaapollo.workflows import WorkflowExecutor, WorkflowInput

DEFAULT_BASE_URL = "http://127.0.0.1:18901/v1"
DEFAULT_MODEL = "Qwen/Qwen3.5-27B"


@dataclass(frozen=True, slots=True)
class _DirectResponse:
    """One-response projection used only on a pre-#189 checkout."""

    request_id: str
    content: str
    group_id: str = ""
    sample_id: int = 0
    reasoning_content: str | None = None
    finish_reason: str | None = None
    tool_calls: tuple[object, ...] = ()
    usage: Mapping[str, Any] = field(default_factory=dict)
    backend_metadata: Mapping[str, Any] = field(default_factory=dict)


class _LegacyGenerationBatchAdapter:
    """Confine the old Common response nesting to the application boundary."""

    def __init__(self, delegate: object) -> None:
        self._delegate = delegate

    def generate_batch(self, requests: Sequence[object]) -> list[_DirectResponse]:
        from alphaapollo.common.generation.types import GenerationRequest, SamplingOptions

        responses: list[_DirectResponse] = []
        for request in requests:
            sampling = request.sampling  # type: ignore[attr-defined]
            old_request = GenerationRequest(
                model=request.model,  # type: ignore[attr-defined]
                messages=request.messages,  # type: ignore[attr-defined]
                sampling=SamplingOptions(
                    temperature=sampling.temperature,
                    max_tokens=sampling.max_tokens,
                    n=1,
                ),
                tools=getattr(request, "tools", ()),
                tool_choice=getattr(request, "tool_choice", None),
                provider_options={
                    **dict(getattr(request, "provider_options", {})),
                    "top_p": sampling.top_p,
                },
            )
            old_response = self._delegate.generate(old_request)  # type: ignore[attr-defined]
            candidates = tuple(getattr(old_response, "candidates", ()))
            if len(candidates) != 1:
                raise RuntimeError("legacy backend must return exactly one candidate")
            candidate = candidates[0]
            responses.append(
                _DirectResponse(
                    request_id=request.request_id,  # type: ignore[attr-defined]
                    group_id=request.group_id,  # type: ignore[attr-defined]
                    sample_id=request.sample_id,  # type: ignore[attr-defined]
                    content=candidate.content,
                    reasoning_content=getattr(candidate, "reasoning_content", None),
                    finish_reason=getattr(candidate, "finish_reason", None),
                    tool_calls=tuple(getattr(candidate, "tool_calls", ()) or ()),
                    usage=dict(getattr(old_response, "usage", {}) or {}),
                    backend_metadata=dict(getattr(old_response, "backend_metadata", {}) or {}),
                )
            )
        return responses

    def close(self) -> None:
        close = getattr(self._delegate, "close", None)
        if callable(close):
            close()


class RecordingBackend:
    """Persist exact canonical requests/responses while preserving batch identity."""

    def __init__(self, backend: object, generation_dir: Path) -> None:
        self._backend = backend
        self._generation_dir = generation_dir
        self.records: list[dict[str, object]] = []

    def generate_batch(self, requests: Sequence[object]) -> list[object]:
        materialized = tuple(requests)
        responses = list(self._backend.generate_batch(materialized))  # type: ignore[attr-defined]
        if len(responses) != len(materialized):
            raise RuntimeError("generation batch cardinality changed")
        for request, response in zip(materialized, responses, strict=True):
            record = {
                "call_index": len(self.records),
                "captured_at": datetime.now(timezone.utc).isoformat(),
                "request": {
                    "request_id": getattr(request, "request_id", None),
                    "model": getattr(request, "model", None),
                    "messages": [dict(message) for message in getattr(request, "messages", ())],
                    "sampling": {
                        "temperature": getattr(request.sampling, "temperature", None),
                        "max_tokens": getattr(request.sampling, "max_tokens", None),
                        "top_p": getattr(request.sampling, "top_p", None),
                    },
                    "provider_options": dict(getattr(request, "provider_options", {}) or {}),
                },
                "response": {
                    "request_id": getattr(response, "request_id", None),
                    "content": getattr(response, "content", None),
                    "reasoning_content": getattr(response, "reasoning_content", None),
                    "finish_reason": getattr(response, "finish_reason", None),
                    "usage": dict(getattr(response, "usage", {}) or {}),
                    "backend_metadata": dict(getattr(response, "backend_metadata", {}) or {}),
                },
            }
            path = self._generation_dir / f"call-{len(self.records):04d}.json"
            path.write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            self.records.append(record)
        return responses

    def close(self) -> None:
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()


def _new_backend(*, base_url: str, api_key: str) -> object:
    """Use #189 directly when present; isolate the current-base adapter otherwise."""

    try:
        from alphaapollo.common.generation import OpenAICompatibleGenerationBackend
    except ImportError:
        from alphaapollo.common.generation import OpenAICompatibleBackend

        return _LegacyGenerationBatchAdapter(
            OpenAICompatibleBackend(base_url=base_url, api_key=api_key, timeout=900.0)
        )
    return OpenAICompatibleGenerationBackend(
        base_url=base_url,
        api_key=api_key,
        timeout=900.0,
    )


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


def _agent_outputs(outcome: object) -> list[AgentResult]:
    return [
        step.output
        for step in outcome.steps  # type: ignore[attr-defined]
        if isinstance(step.output, AgentResult) and step.step_id != "final"
    ]


def _witness_json(witness: ValidatedWitness) -> dict[str, Any]:
    reference = witness.reference
    if hasattr(reference, "model_dump"):
        return reference.model_dump(mode="json")
    if isinstance(reference, Mapping):
        return dict(reference)
    raise TypeError("witness reference is not serializable")


def _write_replay(
    layout: RunDirLayout,
    *,
    problem: str,
    candidates: Sequence[AgentResult],
    reports: Sequence[dict[str, Any]],
    witness_documents: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> None:
    lines = [
        "# E3 live canonical Workflow replay",
        "",
        "## Configuration",
        "",
        f"- model: `{summary['model']}`",
        f"- max rounds: `{summary['max_rounds']}`",
        "",
        "## Public problem",
        "",
        problem,
        "",
    ]
    for index, (candidate, report, witness) in enumerate(
        zip(candidates, reports, witness_documents, strict=True)
    ):
        lines.extend(
            [
                f"## Round {index}",
                "",
                candidate.final_text,
                "",
                f"- verdict: **{report['verdict']}**",
                f"- trust: **{report['trust_level']}**",
                f"- certified: **{report['certified']}**",
                f"- witness: `artifacts/{report['witness']['location']}`",
                "",
                *(f"- {entry}" for entry in witness["recompute_log"]),
                "",
            ]
        )
    lines.extend(
        [
            "## Outcome",
            "",
            f"- canonical events: `{' -> '.join(summary['event_sequence'])}`",
            f"- final boxed answer: `{summary['final_answer']}`",
            f"- correct (gold scored after Workflow): **{summary['correct']}**",
            f"- certified: **{summary['certified']}**",
        ]
    )
    layout.replay.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-parent", type=Path, default=Path("runs") / "e3-verifier-live")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--api-key", default="EMPTY")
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
        _new_backend(base_url=args.base_url, api_key=args.api_key),
        layout.ensure_generation(),
    )
    session_id = f"e3-live-p{int(PROBLEM_ID):04d}"
    workflow_input = WorkflowInput(
        input_id=session_id,
        problem=task.problem,
        metadata={"problem_id": PROBLEM_ID},
    )
    try:
        with build_store(layout.trajectory, layout.artifacts) as store:
            checker = PersistedDeterministicChecker(
                recompute_aime_2024_i_problem_1,
                store=store,
                checker_id="aime2024.i.problem1.exact",
                checker_version="1",
            )
            runtime = AlphaApolloAgentRuntime(
                recording,
                model=args.model,
                environment_factory=lambda _task: TextOnlyEnvironment(),
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                max_turns=1,
            )
            outcome = WorkflowExecutor(
                e3_workflow(max_rounds=args.max_rounds),
                runtimes={"solver": runtime, "selector": PassthroughRuntime()},
                verifiers={"verifier": DeterministicVerifier(checker)},
            ).run(workflow_input)
            pairs = verification_pairs(outcome, workflow_input)
            witness_documents: list[dict[str, object]] = []
            for request, result in pairs:
                if not isinstance(result.witness, ValidatedWitness):
                    raise RuntimeError("deterministic verifier did not emit a validated witness")
                witness_documents.append(checker.recorder.read(result.witness, request=request))
            event_sequence = append_workflow_evidence(store, outcome, session_id=session_id)
            replay_sequence = tuple(event.type.value for event in store.export())
    finally:
        recording.close()

    assert isinstance(outcome.output, AgentResult)
    candidates = _agent_outputs(outcome)
    final_answer = extract_boxed_answer(outcome.output.final_text)
    correct = check_aime_answer(final_answer, task.gold_answer)
    trajectory_text = layout.trajectory.read_text(encoding="utf-8").lower()
    gt_keys_absent = all(
        key not in trajectory_text
        for key in ('"gold"', '"gold_answer"', '"success_criteria"', '"expected_answer"')
    )
    reports = [
        {
            "round": index,
            "verdict": result.verdict,
            "trust_level": result.trust_level,
            "certified": result.certified,
            "false_positive_risk": result.false_positive_risk,
            "witness": _witness_json(result.witness),
        }
        for index, (_request, result) in enumerate(pairs)
        if isinstance(result.witness, ValidatedWitness)
    ]
    total_tokens = sum(
        int(record["response"]["usage"].get("total_tokens", 0))  # type: ignore[index,union-attr]
        for record in recording.records
    )
    claims = {
        "generation_captured": len(recording.records) == len(candidates) > 0,
        "deterministic_witnesses_resolve": len(witness_documents) == len(pairs),
        "certified_implies_correct": not any(result.certified for _, result in pairs)
        or correct is True,
        "gt_keys_absent_from_trajectory": gt_keys_absent,
        "replay_event_order_stable": event_sequence == replay_sequence,
    }
    summary: dict[str, Any] = {
        "experiment": "E3-live",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "model": args.model,
        "base_url": args.base_url,
        "problem_id": PROBLEM_ID,
        "max_rounds": args.max_rounds,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "rounds": len(candidates),
        "generation_calls": len(recording.records),
        "total_tokens": total_tokens,
        "final_answer": final_answer,
        "correct": correct,
        "certified": any(result.certified for _, result in pairs),
        "reports": reports,
        "event_sequence": list(event_sequence),
        "claims": claims,
    }
    layout.summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_replay(
        layout,
        problem=task.problem,
        candidates=candidates,
        reports=reports,
        witness_documents=witness_documents,
        summary=summary,
    )

    complete = all(claims.values())
    print(f"E3 live verifier: {'PASS' if complete else 'FAIL'}")
    print(f"  run_dir={layout.root}")
    print(f"  rounds={len(candidates)} generation_calls={len(recording.records)}")
    print(f"  final_answer={final_answer!r} correct={correct} certified={summary['certified']}")
    print(f"  verdicts={[report['verdict'] for report in reports]}")
    print(f"  total_tokens={total_tokens}")
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
