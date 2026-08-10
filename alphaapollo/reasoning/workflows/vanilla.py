# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""VanillaWorkflow: Problem -> Solver -> Verifier -> Revise -> Final Result.

This is the two-day vertical slice (#154 §3). It composes a Solver runtime, a
pluggable Verifier (the existing LLM-as-judge runtime or a deterministic verifier),
and a shared ``TrajectoryStore``, then drives the minimal control flow:

    propose -> verify -> (on FAIL: revise once) -> final

An LLM Verifier is non-certifying and only controls revise/stop. A deterministic
Verifier may additionally return a witnessed ``is_solve`` report; the workflow
persists and resolves that witness before exposing the certification bit.

Invariants it preserves:

* **GT isolation.** It consumes a ``ProblemView`` (already gold-free) and passes
  only text to the runtimes. Gold never enters the workflow, the runtimes, or the
  Environment; the batch runner scores the returned answer out of band.
* **No tag parsing here.** The workflow never reads ``<python_code>`` /
  ``<tool_response>``. Tool parsing/execution happens inside the Environment the
  runtime drives; the workflow only records the request/response the runtime
  surfaces.
* **Trajectory completeness.** Every problem, candidate, verifier report, tool
  round-trip, and the final result is appended to the store as a typed event.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.answers import extract_boxed_answer, extract_final_answer
from alphaapollo.reasoning.protocols import Verifier, repair_feedback
from alphaapollo.reasoning.runtimes.agent_runtime import AgentResult, AgentRuntime, AgentTask
from alphaapollo.reasoning.workflows.result import WorkflowResult
from alphaapollo.schema import (
    CandidateSubmission,
    ProblemView,
    ProvenanceRef,
    RepairableFailure,
    TrajectoryEvent,
    TrajectoryEventType,
    Verdict,
    VerificationReport,
    VerifierResult,
)
from alphaapollo.schema.enums import VerifierLayer

__all__ = ["VanillaWorkflow", "parse_verdict"]

_PROVENANCE = ProvenanceRef(id="reasoning.vanilla_workflow", version="1")

# Fed back to the solver when the verifier would have PASSed a solution that has no
# extractable final answer (see the strictness downgrade in ``run``).
_NO_ANSWER_FEEDBACK = (
    "No extractable final answer was found. State your final result on its own "
    "line as \\boxed{<integer>}."
)
_LEAN4_REVISE_REQUEST = (
    "Return a corrected Lean4 proof term only. Follow the system message's exact output "
    "contract: one labelled Lean4 code fence and no theorem statement, imports, "
    "explanation, or other text."
)


@dataclass(frozen=True, slots=True)
class _Verdict:
    verdict: Verdict
    feedback: tuple[str, ...]


class VanillaWorkflow:
    """Run one problem through propose -> verify -> revise and return the result."""

    def __init__(
        self,
        *,
        solver_runtime: AgentRuntime,
        verifier_runtime: AgentRuntime | None = None,
        verifier: Verifier | None = None,
        trajectory: TrajectoryStore,
        session_id: str,
        condition: str,
        config_digest: str,
        solver_system: str,
        verifier_system: str | None = None,
        verifier_kind: str = "llm_as_judge",
        branch_id: str = "main",
        max_rounds: int = 2,
        config_snapshot: Mapping[str, Any] | None = None,
        env_records_tools: bool = False,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least one")
        if not session_id.strip() or not branch_id.strip():
            raise ValueError("session_id and branch_id must be non-empty")
        if (verifier_runtime is None) == (verifier is None):
            raise ValueError("provide exactly one of verifier_runtime or verifier")
        if verifier_runtime is not None and not (verifier_system or "").strip():
            raise ValueError("LLM verifier_runtime requires verifier_system")
        self._solver = solver_runtime
        self._verifier_runtime = verifier_runtime
        self._verifier = verifier
        self._store = trajectory
        self._session_id = session_id
        self._condition = condition
        self._config_digest = config_digest
        self._solver_system = solver_system
        self._verifier_system = verifier_system
        self._verifier_kind = verifier_kind
        self._branch_id = branch_id
        self._max_rounds = max_rounds
        # A redacted, full config snapshot (prompts, decoding, tools, seeds, ...) for
        # the trajectory -- #158 requires the config snapshot, not only its digest.
        self._config_snapshot = dict(config_snapshot or {})
        # True when the production Environment already writes tool events to the store
        # (its TrajectoryEnvironmentEventSink is the canonical tool-event source). In
        # that case the workflow must NOT also emit TOOL_CALLED, or one tool round-trip
        # would be persisted twice. The offline reference Environments have no sink, so
        # the workflow emits the tool events itself.
        self._env_records_tools = env_records_tools

    def run(self, problem: ProblemView) -> WorkflowResult:
        self._emit(
            TrajectoryEventType.PROBLEM_UNDERSTOOD,
            {
                "statement": problem.statement,
                "constraints": list(problem.constraints),
                "domain": problem.domain.value,
                "condition": self._condition,
                "config_digest": self._config_digest,
                "config_snapshot": self._config_snapshot,
            },
        )

        solver_results: list[AgentResult] = []
        verifier_agent_results: list[AgentResult] = []
        solution = ""
        final_answer: str | None = None
        verdict = _Verdict(Verdict.FAIL, ())
        termination = "max_rounds"
        certified = False
        parent_id: str | None = None

        for round_index in range(self._max_rounds):
            if round_index == 0:
                task = self._propose_task(problem)
            else:
                task = self._revise_task(problem, solution, verdict.feedback, round_index)
            solver_result = self._solver.run(task)
            solver_results.append(solver_result)
            solution = solver_result.final_text
            final_answer = _final_answer(solution, solver_result.termination_reason)

            candidate = self._candidate(problem, solution, round_index, parent_id)
            candidate_ref = self._store.put_blob(
                candidate.model_dump_json().encode("utf-8"),
                type_="application/vnd.alphaapollo.candidate+json",
                created_by="reasoning.vanilla_workflow",
                provenance=_PROVENANCE,
            )
            self._emit(
                TrajectoryEventType.HYPOTHESIS_CREATED,
                {
                    "candidate_id": candidate.candidate_id,
                    "parent_candidate_id": parent_id,
                    "round": round_index,
                    "candidate_ref": candidate_ref.model_dump(mode="json"),
                    "termination_reason": solver_result.termination_reason,
                    "tool_calls": solver_result.tool_calls,
                },
                artifacts=[candidate_ref],
            )
            self._emit_model_turns("solver", solver_result, round_index)
            if not self._env_records_tools:
                self._emit_tool_events("solver", solver_result, round_index)

            report, verifier_result, verdict = self._verify_candidate(
                candidate, problem, solution, round_index
            )
            if verifier_result is not None:
                verifier_agent_results.append(verifier_result)
            # Strictness: a PASS on a solution with no extractable final answer
            # would terminate the run "solved" yet leave it unscoreable. Downgrade
            # to FAIL so the solver gets a revision round to actually box an answer;
            # the recorded verdict reflects this effective decision. ``not
            # final_answer`` also catches an empty ``\boxed{}`` (extracts to "").
            if (
                self._verifier_kind == "llm_as_judge"
                and verdict.verdict is Verdict.PASS
                and not final_answer
            ):
                verdict = _Verdict(Verdict.FAIL, (*verdict.feedback, _NO_ANSWER_FEEDBACK))
                report = self._report(verdict)
            report = report.model_copy(deep=True)
            self._validate_report(report)
            report_artifacts = _report_artifacts(report)
            for ref in report_artifacts:
                self._store.get_blob(ref)
            certified = report.is_solve
            report_ref = self._store.put_blob(
                report.model_dump_json().encode("utf-8"),
                type_="application/vnd.alphaapollo.verification-report+json",
                created_by="reasoning.vanilla_workflow",
                provenance=_PROVENANCE,
            )
            self._emit(
                (
                    TrajectoryEventType.VERIFIER_PASSED
                    if verdict.verdict is Verdict.PASS
                    else TrajectoryEventType.VERIFIER_FAILED
                ),
                {
                    "candidate_id": candidate.candidate_id,
                    "round": round_index,
                    "verdict": verdict.verdict.value,
                    "feedback": list(verdict.feedback),
                    "report_ref": report_ref.model_dump(mode="json"),
                    "tool_calls": verifier_result.tool_calls if verifier_result else 0,
                    "certified": certified,
                },
                artifacts=[*report_artifacts, report_ref],
            )
            if verifier_result is not None:
                self._emit_model_turns("verifier", verifier_result, round_index)
                if not self._env_records_tools:
                    self._emit_tool_events("verifier", verifier_result, round_index)

            if verdict.verdict is Verdict.PASS:
                termination = "verifier_pass"
                break
            parent_id = candidate.candidate_id

        result = self._build_result(
            solution=solution,
            final_answer=final_answer,
            verdict=verdict,
            termination=termination,
            solver_results=solver_results,
            verifier_results=verifier_agent_results,
            certified=certified,
        )
        self._emit(
            TrajectoryEventType.SOLUTION_PACKAGED,
            {
                "final_answer": result.final_answer,
                "verdict": result.verdict,
                "verifier_passed": result.verifier_passed,
                "certified": result.certified,
                "rounds": result.rounds,
                "termination_reason": result.termination_reason,
                "usage": result.usage.total_tokens,
                "note": (
                    "certifying: deterministic verifier witness resolved"
                    if result.certified
                    else "non-certifying or verifier did not certify"
                ),
            },
        )
        return result

    def _build_result(
        self,
        *,
        solution: str,
        final_answer: str | None,
        verdict: _Verdict,
        termination: str,
        solver_results: list[AgentResult],
        verifier_results: list[AgentResult],
        certified: bool,
    ) -> WorkflowResult:
        usage = sum((r.usage for r in (*solver_results, *verifier_results)), _zero_usage())
        return WorkflowResult(
            session_id=self._session_id,
            condition=self._condition,
            final_answer=final_answer,
            final_solution=solution,
            verdict=verdict.verdict.value,
            verifier_passed=verdict.verdict is Verdict.PASS,
            certified=certified,
            rounds=len(solver_results),
            termination_reason=termination,
            usage=usage,
            solver_tool_calls=sum(r.tool_calls for r in solver_results),
            verifier_tool_calls=sum(r.tool_calls for r in verifier_results),
            solver_tool_failures=sum(r.tool_failures for r in solver_results),
            verifier_tool_failures=sum(r.tool_failures for r in verifier_results),
            solver_python_tool_failures=sum(r.python_tool_failures for r in solver_results),
            verifier_python_tool_failures=sum(r.python_tool_failures for r in verifier_results),
            solver_python_tool_repairs=sum(r.python_tool_repairs for r in solver_results),
            verifier_python_tool_repairs=sum(r.python_tool_repairs for r in verifier_results),
            trajectory_location=str(self._store.trajectory_ref().location),
            config_digest=self._config_digest,
        )

    def _verify_candidate(
        self,
        candidate: CandidateSubmission,
        problem: ProblemView,
        solution: str,
        round_index: int,
    ) -> tuple[VerificationReport, AgentResult | None, _Verdict]:
        if self._verifier is not None:
            report = self._verifier.verify(candidate.model_copy(deep=True))
            if not isinstance(report, VerificationReport):
                raise TypeError("Verifier must return VerificationReport")
            verdict = _Verdict(report.verdict, repair_feedback(report))
            return report, None, verdict

        assert self._verifier_runtime is not None
        verifier_result = self._verifier_runtime.run(
            self._verify_task(problem, solution, round_index)
        )
        verdict = parse_verdict(verifier_result.final_text)
        return self._report(verdict), verifier_result, verdict

    @staticmethod
    def _validate_report(report: VerificationReport) -> None:
        if not report.is_solve:
            return
        certifying = [
            result
            for result in report.results
            if result.verdict is Verdict.PASS
            and result.trust_level >= 2
            and result.witness is not None
            and result.false_positive_risk == 0.0
        ]
        if report.verdict is not Verdict.PASS or report.trust_level < 2 or not certifying:
            raise ValueError("certifying verifier report does not satisfy the FP=0 gate")

    def _candidate(
        self,
        problem: ProblemView,
        solution: str,
        round_index: int,
        parent_id: str | None,
    ) -> CandidateSubmission:
        text = solution.strip() or "(empty)"
        has_box = extract_boxed_answer(text) is not None
        return CandidateSubmission(
            candidate_id=f"{self._session_id}-{self._branch_id}-r{round_index}",
            session_id=self._session_id,
            branch_id=self._branch_id,
            round=round_index,
            answer_text=text,
            declared_format="boxed" if has_box else None,
            parent_candidate_id=parent_id,
            problem_view=problem,
        )

    @staticmethod
    def _report(verdict: _Verdict) -> VerificationReport:
        # A non-certifying LLM verifier: trust WEAK (1), is_solve False, one
        # WEAK-layer VerifierResult carrying the model's verdict, no witness.
        result = VerifierResult(
            verifier_id="reasoning.vanilla_workflow.llm_verifier",
            layer=VerifierLayer.WEAK,
            trust_level=1,
            verdict=verdict.verdict,
            score=1.0 if verdict.verdict is Verdict.PASS else 0.0,
        )
        failures = [
            RepairableFailure(code="verifier_feedback", message=message)
            for message in verdict.feedback
        ]
        return VerificationReport(
            verdict=verdict.verdict,
            trust_level=1,
            is_solve=False,
            failures=failures,
            results=[result],
        )

    def _emit_model_turns(self, role: str, result: AgentResult, round_index: int) -> None:
        """Persist every model turn (full input transcript, output, usage, finish
        reason, and any tool exchange) as an EVIDENCE_ADDED event.

        This is emitted for BOTH conditions, so the trajectory carries the complete
        model interactions even for ``no_tool`` (whose Environment has no capture
        sink) -- the #158 "complete model interactions" acceptance item. The bulky
        transcript is offloaded to a content-addressed blob; the event keeps a small,
        queryable summary (role/round/turn/usage/finish_reason) plus the blob ref.
        """

        for turn in result.turns:
            interaction = {
                "role": role,
                "round": round_index,
                "turn": turn.index,
                "model_input": [dict(message) for message in turn.model_input],
                "model_output": turn.model_output,
                "finish_reason": turn.finish_reason,
                "usage": {
                    "prompt_tokens": turn.usage.prompt_tokens,
                    "completion_tokens": turn.usage.completion_tokens,
                },
                "tool": (
                    None
                    if turn.tool is None
                    else {
                        "request": dict(turn.tool.request),
                        "response": dict(turn.tool.response) if turn.tool.response else None,
                        "ok": turn.tool.ok,
                        "error": turn.tool.error,
                    }
                ),
            }
            blob = self._store.put_blob(
                json.dumps(interaction, ensure_ascii=False).encode("utf-8"),
                type_="application/vnd.alphaapollo.model-interaction+json",
                created_by="reasoning.vanilla_workflow",
                provenance=_PROVENANCE,
            )
            self._emit(
                TrajectoryEventType.EVIDENCE_ADDED,
                {
                    "role": role,
                    "round": round_index,
                    "turn": turn.index,
                    "capture_kind": "model_interaction",
                    "finish_reason": turn.finish_reason,
                    "prompt_tokens": turn.usage.prompt_tokens,
                    "completion_tokens": turn.usage.completion_tokens,
                    "has_tool_call": turn.tool is not None,
                    "interaction_ref": blob.model_dump(mode="json"),
                },
                artifacts=[blob],
            )

    def _emit_tool_events(self, role: str, result: AgentResult, round_index: int) -> None:
        for turn in result.turns:
            if turn.tool is None:
                continue
            self._emit(
                (
                    TrajectoryEventType.TOOL_CALLED
                    if turn.tool.ok
                    else TrajectoryEventType.TOOL_FAILED
                ),
                {
                    "role": role,
                    "round": round_index,
                    "turn": turn.index,
                    "request": dict(turn.tool.request),
                    "response": dict(turn.tool.response) if turn.tool.response else None,
                    "error": turn.tool.error,
                },
            )

    def _propose_task(self, problem: ProblemView) -> AgentTask:
        return AgentTask(
            system=self._solver_system,
            prompt=_problem_text(problem),
            metadata={"role": "solver", "session_id": self._session_id, "round": 0},
        )

    def _revise_task(
        self, problem: ProblemView, solution: str, feedback: Iterable[str], round_index: int
    ) -> AgentTask:
        gaps = "\n".join(f"- {item}" for item in feedback) or "- (no specific feedback given)"
        request = (
            _LEAN4_REVISE_REQUEST
            if self._verifier_kind == "lean4"
            else "Produce a corrected solution with the final answer in \\boxed{...}."
        )
        prompt = (
            f"{_problem_text(problem)}\n\n"
            f"Your previous solution was:\n{solution}\n\n"
            f"A verifier rejected it. Issues to fix:\n{gaps}\n\n"
            f"{request}"
        )
        return AgentTask(
            system=self._solver_system,
            prompt=prompt,
            metadata={"role": "solver", "session_id": self._session_id, "round": round_index},
        )

    def _verify_task(self, problem: ProblemView, solution: str, round_index: int) -> AgentTask:
        prompt = (
            f"{_problem_text(problem)}\n\n"
            f"Candidate solution to check:\n{solution}\n\n"
            "Decide whether the final answer is correct and the reasoning is sound."
        )
        assert self._verifier_system is not None
        return AgentTask(
            system=self._verifier_system,
            prompt=prompt,
            metadata={"role": "verifier", "session_id": self._session_id, "round": round_index},
        )

    def _emit(
        self,
        event_type: TrajectoryEventType,
        payload: dict,
        *,
        artifacts: list | None = None,
    ) -> None:
        self._store.append(
            TrajectoryEvent(
                type=event_type,
                event_id=str(uuid.uuid4()),
                session_id=self._session_id,
                branch_id=self._branch_id,
                timestamp=datetime.now(timezone.utc),
                payload=TrajectoryStore.stamp_payload(payload, source_flags=[]),
                provenance=_PROVENANCE,
                artifact_refs=artifacts or [],
            )
        )


def _final_answer(solution: str, termination_reason: str) -> str | None:
    """Extract the scoreable answer from a role's final text.

    Prefer the boxed value, then the layered fallbacks in ``extract_final_answer``
    (an explicit "answer is ..." statement or a trailing standalone integer),
    which recover the frequent case of a verbose model that reasoned to the answer
    but never boxed it. A ``max_turns`` run never chose to stop, so it stays
    unscoreable (``None``) rather than mining a dangling transcript for a number.
    Never falls back to the whole prose: that only ever scored as unscoreable.
    """

    boxed = extract_boxed_answer(solution)
    if boxed is not None:
        return boxed
    # Weaker fallbacks are only trustworthy when the model chose to stop: a
    # max_turns run's tail is a dangling transcript, not a conclusion.
    if termination_reason == "final":
        return extract_final_answer(solution)
    return None


def _problem_text(problem: ProblemView) -> str:
    constraints = "".join(f"\n- {item}" for item in problem.constraints)
    suffix = f"\nConstraints:{constraints}" if constraints else ""
    return f"Problem:\n{problem.statement}{suffix}"


def _zero_usage():
    from alphaapollo.reasoning.runtimes.agent_runtime import TokenUsage

    return TokenUsage()


def _report_artifacts(report: VerificationReport) -> list:
    refs = [result.witness for result in report.results if result.witness is not None]
    refs.extend(failure.evidence for failure in report.failures if failure.evidence is not None)
    seen: set[tuple[str, str | None]] = set()
    unique = []
    for ref in refs:
        key = (ref.id, ref.hash)
        if key not in seen:
            seen.add(key)
            unique.append(ref)
    return unique


def parse_verdict(text: str) -> _Verdict:
    """Parse a structured PASS/FAIL verifier output.

    The verifier is instructed to end with a ``VERDICT: PASS`` / ``VERDICT: FAIL``
    line and optional ``FEEDBACK:`` lines. The last ``VERDICT`` line wins. Any
    output without a parseable verdict is treated as FAIL (conservative: it triggers
    a revision rather than silently accepting an unscoreable judgment).
    """

    verdict: Verdict | None = None
    feedback: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        upper = line.upper()
        # Accept "VERDICT:" or "VERDICT " (a missing colon should not drop the verdict),
        # but not a longer word like "VERDICTS".
        if upper == "VERDICT" or upper.startswith("VERDICT:") or upper.startswith("VERDICT "):
            # Match the first verdict TOKEN exactly, not by containment: otherwise
            # "VERDICT: NOT PASS" or "VERDICT: FAIL, not PASS" would be misread. A
            # line whose first token is neither PASS nor FAIL sets no verdict (and an
            # unparseable report as a whole falls through to the conservative FAIL).
            body = line[len("VERDICT") :].lstrip(": \t").strip()
            token = body.split()[0].strip(".,!:;-").upper() if body.split() else ""
            if token == "PASS":
                verdict = Verdict.PASS
            elif token == "FAIL":
                verdict = Verdict.FAIL
        elif upper.startswith("FEEDBACK:"):
            note = line.split(":", 1)[1].strip()
            if note:
                feedback.append(note)
    if verdict is None:
        return _Verdict(Verdict.FAIL, ("verifier produced no parseable VERDICT line",))
    if verdict is Verdict.FAIL and not feedback:
        feedback = ["verifier rejected the solution without specific feedback"]
    return _Verdict(verdict, tuple(feedback))
