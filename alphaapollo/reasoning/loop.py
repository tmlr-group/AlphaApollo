"""``ProposeEvaluateReviseLoop`` — the closed propose → verify → revise loop (03-06).

This is the integration core that IS AlphaApollo (REASON-01): it drives a single
branch through ``propose → VerifierGraph.verify → revise`` and turns the fixed
budget B into a verified ``SolutionPackage`` (or an honest low-trust FAILED).

What it wires (all injected keyword-only — the house seam idiom from
``VerifierGraph.__init__``):

  - ``VerifierGraph.verify`` (02-06/03-08) — the GT-free truth oracle. The loop reads
    ``report.is_solve`` (executable trust-2 solve, D-04) and
    ``report.repairable_failures`` (the white-listed GT-free revise feedback).
  - ``SessionLLM`` (03-03) — the propose/revise model seam; replay re-feeds a
    ``RecordedSessionLLM`` (D-05). The judge call (03-08 ``WeakVerifier``) runs over
    the SAME seam thinking-OFF by default (D-19a) via the
    :class:`SessionLLMJudgeAdapter` built HERE.
  - ``Orchestrator.emit`` (03-04) — every §5.6 lifecycle seam is emitted through the
    orchestrator in ``STEP_EVENT_ORDER`` (LIFECYCLE-01, Task 2); the loop never
    builds a ``TrajectoryEvent`` itself.
  - ``TrajectoryStore`` (03-01) — records each completion as a blob so replay re-feeds
    it (XCUT-04).
  - ``SolutionPackageBuilder`` (03-05) — assembles the final ``SolutionPackage``.

Dual termination (D-04 / D-17c/d):

  - **Executable (pytest) line:** first ``is_solve`` (verdict PASS at trust >= 2) →
    VERIFIED (D-04). After D-17a only the deterministic pytest/formal layers can
    reach this; AIME's format-only ``AnswerChecker`` is below the bar.
  - **AIME line (no trust-2 layer after D-17a):** terminates on WEAK-JUDGE
    CONVERGENCE — no actionable ``weak_step_feedback`` this round AND the format
    check is valid — OR per-problem budget B consumed. On convergence the branch
    ends ``BranchStatus.FAILED`` (the FROZEN enum has no advisory member, XCUT-03);
    the in-process ``LoopResult.termination_reason`` carries the
    ``"aime_converged"`` marker that distinguishes this advisory-converged FAILED
    from a structurally non-repairable D-03 FAILED. The 03-07 harness scores AIME
    off ``LoopResult`` (the extracted answer), never off ``branch.status``.
  - **Non-repairable fail (empty ``repairable_failures``):** stops the branch
    immediately as FAILED (``termination_reason="non_repairable"``, D-03).

Ground-truth isolation (D-17a primary; D-15 defense-in-depth): the verifier never
reads gold at the source; ``_revise_feedback`` additionally never emits
``gold``/``expected``, and the trajectory-side ``store.stamp_payload`` strips them.

Import direction (no cycle, T-03-06-06): the :class:`SessionLLMJudgeAdapter` lives
HERE in ``reasoning/`` and imports the ``JudgeClient`` Protocol FROM
``verifiers/base.py`` (the allowed direction), so ``verifiers/`` never imports
``alphaapollo.reasoning``.

Conventions: ``from __future__ import annotations`` first; stdlib → ``alphaapollo.*``
import groups; ``%``-style lazy logger args; custom exception ends in ``Error``;
fail-loud on bad config; NO field added to any frozen ``alphaapollo/schema`` model;
NO verl import (XCUT-02).
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from alphaapollo.reasoning.orchestrator import STEP_EVENT_ORDER, Orchestrator
from alphaapollo.schema.enums import (
    BranchStatus,
    ContaminationPolicy,
    Verdict,
    VerifierLayer,
)
from alphaapollo.schema.events import LifecycleEvent
from alphaapollo.schema.models import (
    BranchState,
    CostProgressRecord,
    ProblemSession,
    SolutionPackage,
    VerifierResult,
)
from alphaapollo.schema.refs import ArtifactRef, ProvenanceRef
from alphaapollo.session.program_graph import transition
from alphaapollo.session.solution_builder import SolutionPackageBuilder
# NOTE: import direction is one-way (T-03-06-06): reasoning/ imports the JudgeClient
# Protocol FROM verifiers/base.py; verifiers/ NEVER imports alphaapollo.reasoning.
from alphaapollo.verifiers.base import JudgeClient
from alphaapollo.verifiers.graph import SOLVE_TRUST_BAR

logger = logging.getLogger(__name__)

# Rough chars→tokens estimate (the SessionLLM seam returns text, not token ids).
# A coarse 4-chars-per-token heuristic is enough for honest budget metering and the
# D-02 transcript cap (this is metering discipline, not a tokenizer contract).
_CHARS_PER_TOKEN = 4

# The terminal-status reason strings on the in-process LoopResult that disambiguate
# the two FAILED meanings WITHOUT adding a frozen BranchStatus member (XCUT-03).
_REASON_VERIFIED = "verified"
_REASON_AIME_CONVERGED = "aime_converged"
_REASON_NON_REPAIRABLE = "non_repairable"
_REASON_BUDGET_EXHAUSTED = "budget_exhausted"

# The trust floor a candidate must reach to count as a verified solve. WR-02:
# imported from the SINGLE source of truth (alphaapollo.verifiers.graph) rather than
# re-declared locally, so a change to the solve bar can never leave a stale copy here
# (the reasoning -> verifiers import direction is the allowed one — T-03-06-06).
_SOLVE_TRUST_BAR = SOLVE_TRUST_BAR

# D-19b: split answer extraction on the LAST </think> so a stray/leaked thinking
# block can never have its \boxed{} parsed as the final answer.
_THINK_CLOSE = "</think>"
_BOXED_RE = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")
_AIME_MIN, _AIME_MAX = 0, 999


class LoopError(Exception):
    """Raised on a malformed loop configuration (fail-loud, never silent)."""


# ===========================================================================
# Per-benchmark extract/format seam (D-16) + </think>-robust extraction (D-19b)
# ===========================================================================
@runtime_checkable
class AnswerExtractStrategy(Protocol):
    """The injectable per-benchmark answer extract/format seam (D-16).

    ``extract_and_validate(completion) -> (extracted, format_valid)`` returns the
    extracted canonical answer (or ``None``) plus a FORMAT-valid flag. Format-valid
    is NOT a correctness verdict (D-16) — AIME correctness is the eval-layer GT
    oracle's call (03-07). A Phase-5 ``BenchmarkAdapter`` swaps a strategy in without
    reshaping the loop.
    """

    def extract_and_validate(self, completion: str) -> tuple[str | int | None, bool]:
        """Return ``(extracted_answer, format_valid)`` for ``completion``."""
        ...


class AimeBoxedStrategy:
    """Default AIME ``\\boxed{int∈[0,999]}`` extract/format strategy (D-16/D-19b).

    A valid ``\\boxed{N}`` with ``N ∈ [0, 999]`` extractable from the post-thinking
    region → ``(N, True)`` (FORMAT-valid, NOT a correctness claim). Anything else →
    ``(None, False)``.

    **</think>-robust (D-19b):** if the completion contains a ``</think>`` tag, only
    the substring AFTER the LAST ``</think>`` is parsed; a ``\\boxed{}`` appearing
    ONLY inside a ``<think>…</think>`` block yields format-INVALID. With thinking off
    (D-19a) there is normally no ``</think>``, but this strip guards a stray/leaked
    thinking block (threat T-03-06-08).
    """

    def extract_and_validate(self, completion: str) -> tuple[str | int | None, bool]:
        if not isinstance(completion, str) or not completion.strip():
            return None, False
        # D-19b: operate ONLY on the region AFTER the last </think> if present.
        if _THINK_CLOSE in completion:
            region = completion.rsplit(_THINK_CLOSE, 1)[1]
        else:
            region = completion
        match = _BOXED_RE.search(region)
        if match is None:
            return None, False
        value = int(match.group(1))
        if _AIME_MIN <= value <= _AIME_MAX:
            return value, True
        return None, False


# ===========================================================================
# SessionLLM → JudgeClient adapter (thinking-off D-19a; </think>-robust D-19b)
# ===========================================================================
class SessionLLMJudgeAdapter:
    """Adapt a reasoning ``SessionLLM`` to the verifiers ``JudgeClient`` Protocol.

    Built HERE at the loop-wiring site (NOT in ``verifiers/``) so the import
    direction stays one-way (``reasoning`` imports the ``JudgeClient`` Protocol FROM
    ``verifiers/base.py``; ``verifiers/`` never imports ``reasoning`` — T-03-06-06).

    ``judge(*, problem, solution, steps)`` builds a judge prompt, calls
    ``self._llm.propose(messages)`` on the SAME Qwen3-4B-Instruct-2507 SessionLLM (D-17e), and
    parses the completion into the structured verdict dict the ``WeakVerifier`` maps
    into ``details["weak_step_feedback"]``:
    ``{"converged": bool, "wrong_step": int|None, "step_feedback": str,
    "format_issue": str|None}``.

    Thinking is OFF by default on the prod SessionLLM (D-19a), so the completion is a
    bare parseable JSON verdict. As belt-and-suspenders (D-19b applied to the judge
    parse too) the adapter parses only the tail AFTER the last ``</think>`` if one is
    present, and parses DEFENSIVELY: a malformed completion yields a best-effort
    non-converged verdict (the authoritative never-raise boundary lives in
    ``WeakVerifier``, which collapses a non-dict verdict to INCONCLUSIVE).

    The adapter is NEVER handed ``final_answer`` / gold (T-03-06-05): its signature
    exposes only ``problem`` / ``solution`` / ``steps``.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def judge(
        self,
        *,
        problem: str,
        solution: str,
        steps: list[str] | None = None,
    ) -> dict[str, Any]:
        """Judge ``solution`` (and ``steps``) for ``problem`` via the SessionLLM seam."""
        messages = self._build_messages(problem=problem, solution=solution, steps=steps)
        completion = self._llm.propose(messages)
        return self._parse_verdict(completion)

    @staticmethod
    def _build_messages(
        *,
        problem: str,
        solution: str,
        steps: list[str] | None,
    ) -> list[dict[str, str]]:
        """Build the thinking-off judge prompt (NO gold ever supplied — T-03-06-05)."""
        steps_block = ""
        if steps:
            # IN-01: 1-indexed so the judge's "Step N" labels match the candidate's
            # own 1-based "Step 1/2/..." markers; a returned wrong_step then points at
            # the same step the solver labeled (no 0-vs-1 off-by-one in revise).
            steps_block = "\n\nSteps:\n" + "\n".join(
                f"{i + 1}. {s}" for i, s in enumerate(steps)
            )
        user = (
            "You are judging a candidate solution's reasoning. Decide whether it "
            "converged and, if not, which step is wrong. Respond with a single JSON "
            'object: {"converged": bool, "wrong_step": int|null, "step_feedback": '
            'str, "format_issue": str|null}.\n\n'
            f"Problem:\n{problem}\n\nSolution:\n{solution}{steps_block}"
        )
        return [
            {"role": "system", "content": "Respond ONLY with the JSON verdict object."},
            {"role": "user", "content": user},
        ]

    @staticmethod
    def _parse_verdict(completion: str) -> dict[str, Any]:
        """Parse the bare structured verdict; tolerate a stray ``</think>`` (D-19b)."""
        text = completion if isinstance(completion, str) else str(completion)
        # D-19b: parse only the tail after the last </think> if a stray block leaked.
        if _THINK_CLOSE in text:
            text = text.rsplit(_THINK_CLOSE, 1)[1]
        text = text.strip()
        # Pull the first {...} object so prose around the JSON does not break parse.
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
        try:
            verdict = json.loads(text)
        except (ValueError, TypeError):
            # Defensive: an unparseable completion is treated as non-converged with
            # no actionable step (the WeakVerifier's never-raise boundary owns the
            # authoritative INCONCLUSIVE collapse).
            logger.debug("SessionLLMJudgeAdapter: unparseable judge completion")
            return {
                "converged": False,
                "wrong_step": None,
                "step_feedback": "",
                "format_issue": None,
            }
        if not isinstance(verdict, dict):
            return {
                "converged": False,
                "wrong_step": None,
                "step_feedback": "",
                "format_issue": None,
            }
        return verdict


# ===========================================================================
# In-process aggregate dataclasses (NOT frozen schema models — like
# VerifierGraphReport). They carry no §3-bus contract weight (XCUT-03).
# ===========================================================================
@dataclass
class RoundRecord:
    """One revise round's retained signals for the 03-07 D-18b evaluator (D-18b).

    Every field is data the round ALREADY computes/records — this is a typed
    RETAINED view, NOT a re-computation or a duplicate of the completion bytes (only
    the ``output_ref`` is kept, never the blob). The 03-07 improvement evaluator
    reads per-round trust / failing-test count / weak-judge step-issue count /
    output ref directly off ``LoopResult.rounds`` WITHOUT re-walking raw trajectory
    events (the trajectory remains the system-of-record).
    """

    round_index: int
    trust_level: int
    repairable_failures: list[dict[str, Any]]
    extracted: str | int | None
    format_valid: bool
    output_ref: ArtifactRef


@dataclass
class LoopResult:
    """The in-process aggregate of a full ``ProposeEvaluateReviseLoop.run`` (D-18b).

    A plain dataclass (mirrors ``VerifierGraphReport``'s "in-process aggregate, not a
    §3 bus contract" rule). ``termination_reason`` is what distinguishes the two
    FAILED meanings downstream without adding a frozen ``BranchStatus`` member
    (XCUT-03): ``"verified" | "aime_converged" | "non_repairable" |
    "budget_exhausted"``.

    ``session`` carries the UPDATED :class:`ProblemSession` (CR-03): ``run`` no
    longer mutates the caller's session in place (which would stale any pre-run
    snapshot and corrupt replay round-trips); it returns a fresh ``model_copy`` here
    with ``solution_package`` + ``trajectory_ref`` populated. The caller reads the
    updated session off the result instead of off its own (now untouched) reference.
    """

    branch: BranchState
    final_trust: int
    termination_reason: str
    rounds: list[RoundRecord] = field(default_factory=list)
    solution_package: SolutionPackage | None = None
    session: ProblemSession | None = None


# ===========================================================================
# The loop
# ===========================================================================
class ProposeEvaluateReviseLoop:
    """The closed propose → verify → revise loop (REASON-01).

    Construct with the wired collaborators keyword-only (the house injected-seam
    idiom). The ``verifier_graph`` is constructed by the CALLER with a
    ``WeakVerifier(*, judge=SessionLLMJudgeAdapter(llm))`` so the weak step-judge
    runs on the SAME Qwen3-4B-Instruct-2507 thinking-off (D-19a).
    """

    def __init__(
        self,
        *,
        verifier_graph: Any,
        llm: Any,
        router: Any,
        orchestrator: Orchestrator,
        store: Any,
        builder: SolutionPackageBuilder,
        answer_strategy: AnswerExtractStrategy | None = None,
        max_revise_rounds: int = 4,
        max_tokens_per_round: int = 4096,
        stderr_cap: int = 2048,
    ) -> None:
        if max_revise_rounds <= 0:
            raise LoopError(
                f"max_revise_rounds must be positive, got {max_revise_rounds!r}"
            )
        if max_tokens_per_round <= 0:
            raise LoopError(
                f"max_tokens_per_round must be positive, got {max_tokens_per_round!r}"
            )
        if stderr_cap <= 0:
            raise LoopError(f"stderr_cap must be positive, got {stderr_cap!r}")
        self._graph = verifier_graph
        self._llm = llm
        self._router = router
        self._orchestrator = orchestrator
        self._store = store
        self._builder = builder
        self._answer_strategy = answer_strategy or AimeBoxedStrategy()
        self._max_revise_rounds = int(max_revise_rounds)
        self._max_tokens_per_round = int(max_tokens_per_round)
        self._stderr_cap = int(stderr_cap)

    # -----------------------------------------------------------------------
    # run
    # -----------------------------------------------------------------------
    def run(self, session: ProblemSession, *, branch: BranchState) -> LoopResult:
        """Drive the propose → verify → revise loop to a terminal status.

        Returns a :class:`LoopResult` carrying the terminal ``branch``, the final
        trust, the disambiguating ``termination_reason``, the per-round
        ``RoundRecord`` view (D-18b), and the assembled ``SolutionPackage``.
        """
        spec = session.spec
        # Contamination flags inherited from the spec/input artifacts; the loop is
        # conservative (training-eligible only on a VERIFIED branch AND only on a
        # spec with NO contamination provenance — D-07). stamp_payload forces
        # training_eligibility False whenever these flags are non-empty, so a
        # contaminated spec can NEVER be marked training-eligible.
        contamination_flags = _contamination_flags(session)
        messages = self._initial_messages(session)

        result = LoopResult(
            branch=branch,
            final_trust=0,
            termination_reason=_REASON_BUDGET_EXHAUSTED,
        )
        last_results: list[VerifierResult] = []
        last_extracted: str | int | None = None

        # round 0 = propose; rounds 1.. = revise. The +1 lets round 0 plus
        # max_revise_rounds revise rounds run before B is declared consumed.
        for round_index in range(self._max_revise_rounds + 1):
            self._emit(LifecycleEvent.BRANCH_BEFORE_STEP, branch, contamination_flags)
            self._emit(LifecycleEvent.PROPOSE_START, branch, contamination_flags)

            # MODEL_ROUTE is observe-only; route for the model config seam (D-09).
            self._router.route({"branch_id": branch.branch_id})
            self._emit(LifecycleEvent.MODEL_ROUTE, branch, contamination_flags)

            completion = self._llm.propose(messages)

            # Meter this round's spend up-front so the step's RECORDING events carry
            # the round CostProgressRecord (BUDGET_CHARGE itself is observe-only in
            # the §5.7 map — the cost rides on the step's emitting rows, XCUT-05).
            cost = self._round_cost(completion)

            # Record the completion as a blob so replay re-feeds it (D-05/XCUT-04).
            output_ref = self._store.put_blob(
                completion.encode("utf-8"),
                type_="completion",
                created_by="loop",
                provenance=ProvenanceRef(id=f"round:{round_index}"),
            )
            # PROPOSE_END records the round's completion blob ref (HypothesisCreated)
            # so replay (replay_session) can recover the ordered completions from the
            # trajectory WITHOUT re-calling the model (D-05/XCUT-04).
            self._emit(
                LifecycleEvent.PROPOSE_END,
                branch,
                contamination_flags,
                payload={"output_ref": output_ref.model_dump(mode="json"), "round_index": round_index},
            )

            self._emit(LifecycleEvent.VERIFY_START, branch, contamination_flags)
            report = self._graph.verify(completion, spec)
            top_result = self._top_verifier_result(report)
            self._emit(
                LifecycleEvent.VERIFIER_RESULT,
                branch,
                contamination_flags,
                verifier_result=top_result,
                cost_delta=cost,
            )
            self._emit(
                LifecycleEvent.VERIFY_END,
                branch,
                contamination_flags,
                cost_delta=cost,
            )

            extracted, format_valid = self._answer_strategy.extract_and_validate(completion)
            last_results = list(getattr(report, "results", []) or [])
            last_extracted = extracted

            result.rounds.append(
                RoundRecord(
                    round_index=round_index,
                    trust_level=int(report.trust_level),
                    repairable_failures=list(report.repairable_failures or []),
                    extracted=extracted,
                    format_valid=bool(format_valid),
                    output_ref=output_ref,
                )
            )

            # --- budget metering (XCUT-05 honest metering) -----------------
            # `cost` was computed up-front (above) so the step's recording events
            # already carry it; here it accumulates into the branch/session total.
            branch = branch.model_copy(
                update={"cost_so_far": branch.cost_so_far.add(cost)}
            )
            result.branch = branch
            self._emit(
                LifecycleEvent.BUDGET_CHARGE, branch, contamination_flags, cost_delta=cost
            )

            # --- termination checks IN ORDER (D-04 / D-17c-d) --------------
            # (a) executable-line solve.
            if report.is_solve:
                branch = branch.model_copy(update={"trust_level": int(report.trust_level)})
                branch = transition(branch, BranchStatus.VERIFIED)
                result.branch = branch
                result.final_trust = int(report.trust_level)
                result.termination_reason = _REASON_VERIFIED
                self._emit(LifecycleEvent.BRANCH_STEP_END, branch, contamination_flags)
                break

            has_weak_feedback = self._has_weak_feedback(report.repairable_failures)

            # (b) AIME weak-judge convergence: no actionable weak feedback AND format
            #     valid. BranchStatus is frozen (no advisory member, XCUT-03) → the
            #     terminal enum value is FAILED, but this is a LOW-TRUST, FORMAT-VALID
            #     advisory convergence (correctness deferred to the 03-07 eval oracle)
            #     — SEMANTICALLY DISTINCT from the non-repairable FAILED in (c). The
            #     termination_reason carries that distinction.
            if not has_weak_feedback and format_valid:
                branch = transition(branch, BranchStatus.FAILED)
                result.branch = branch
                result.final_trust = int(report.trust_level)
                result.termination_reason = _REASON_AIME_CONVERGED
                self._emit(LifecycleEvent.BRANCH_STEP_END, branch, contamination_flags)
                break

            # (c) non-repairable: no executable/formal case AND no weak feedback.
            #     Shares the FAILED enum value with (b) but means a structurally-broken
            #     attempt — the reason field disambiguates (D-03).
            if not report.repairable_failures:
                branch = transition(branch, BranchStatus.FAILED)
                result.branch = branch
                result.final_trust = int(report.trust_level)
                result.termination_reason = _REASON_NON_REPAIRABLE
                self._emit(LifecycleEvent.BRANCH_STEP_END, branch, contamination_flags)
                break

            # (d) repairable: build the next revise message (GT-free, D-17b/c) and
            #     continue — unless this was the last allowed round (B consumed).
            if round_index >= self._max_revise_rounds:
                branch = transition(branch, BranchStatus.FAILED)
                result.branch = branch
                result.final_trust = int(report.trust_level)
                result.termination_reason = _REASON_BUDGET_EXHAUSTED
                self._emit(LifecycleEvent.BRANCH_STEP_END, branch, contamination_flags)
                break

            self._emit(LifecycleEvent.REVISE_START, branch, contamination_flags)
            feedback = self._revise_feedback(report.repairable_failures, extracted)
            self._emit(LifecycleEvent.REVISE_PLAN, branch, contamination_flags)
            messages = self._append_revise_turn(messages, completion, feedback)
            self._emit(LifecycleEvent.REVISE_END, branch, contamination_flags)
            self._emit(LifecycleEvent.BRANCH_STEP_END, branch, contamination_flags)

        # --- finalize: build the SolutionPackage (Task 2 emits the tail) ----
        package = self._build_package(
            session, branch, last_results, last_extracted, contamination_flags
        )
        result.solution_package = package
        # CR-03: do NOT mutate the caller's ProblemSession in place — that would
        # stale any pre-run snapshot the caller holds and (in replay) make the
        # restored session diverge from what was serialized. Return a NEW session on
        # the LoopResult instead; the input ``session`` is left untouched.
        result.session = session.model_copy(
            update={
                "solution_package": package,
                "trajectory_ref": self._store.trajectory_ref(),
            }
        )
        return result

    # -----------------------------------------------------------------------
    # revise feedback (GT-free, D-17b/c, D-01 bounded by stderr_cap)
    # -----------------------------------------------------------------------
    def _revise_feedback(
        self,
        repairable_failures: list[dict[str, Any]],
        extracted: str | int | None,
    ) -> str:
        """Build the model-visible GT-free revise text from ``repairable_failures``.

        For a WEAK step-judge detail (the AIME signal, D-17b/c) emit the
        ``weak_step_feedback`` "which step is wrong" message + the model's OWN
        ``extracted`` answer + the ``format_issue`` if present. For an executable
        detail keep the failing pytest case + assertion (D-01 rich feedback). For a
        formal detail keep the Lean error line. As belt-and-suspenders (D-15 retained
        even though D-17a removed GT at source) NEVER emit ``gold``/``expected``.
        Any stderr/traceback is truncated to ``stderr_cap`` (D-01, T-03-06-02).
        """
        lines: list[str] = ["The previous attempt did not pass verification. Revise it."]
        for failure in repairable_failures:
            details = dict(failure.get("details", {}))
            # Belt-and-suspenders GT strip (D-15): never surface gold/expected.
            details.pop("gold", None)
            details.pop("expected", None)

            weak_feedback = details.get("weak_step_feedback")
            if weak_feedback:
                lines.append(f"Reviewer feedback: {self._cap(str(weak_feedback))}")
                wrong_step = details.get("wrong_step")
                if wrong_step is not None:
                    lines.append(f"First wrong step: {wrong_step}")
                if extracted is not None:
                    lines.append(f"Your previous answer was: {extracted}")
                format_issue = details.get("format_issue")
                if format_issue:
                    lines.append(f"Format issue: {self._cap(str(format_issue))}")
                continue

            failing_test = details.get("failing_test")
            if failing_test:
                lines.append(f"Failing test: {failing_test}")
                message = details.get("message")
                if message:
                    lines.append(f"Assertion: {self._cap(str(message))}")
                continue

            lean_error = details.get("lean_error") or details.get("error")
            if lean_error:
                lines.append(f"Compiler error: {self._cap(str(lean_error))}")

        return "\n".join(lines)

    def _cap(self, text: str) -> str:
        """Truncate a (possibly runaway) detail string to ``stderr_cap`` (D-01)."""
        if len(text) <= self._stderr_cap:
            return text
        return text[: self._stderr_cap] + "…[truncated]"

    @staticmethod
    def _has_weak_feedback(repairable_failures: list[dict[str, Any]]) -> bool:
        """True iff any repairable failure carries an actionable weak step-issue."""
        for failure in repairable_failures:
            details = failure.get("details", {})
            if details.get("weak_step_feedback"):
                return True
        return False

    # -----------------------------------------------------------------------
    # transcript management (accumulate + D-02 token cap)
    # -----------------------------------------------------------------------
    def _append_revise_turn(
        self,
        messages: list[dict[str, str]],
        completion: str,
        feedback: str,
    ) -> list[dict[str, str]]:
        """Append the prior attempt + its GT-free feedback; cap the transcript (D-02).

        The transcript accumulates ``(assistant completion, user feedback)`` turns;
        when the estimated token mass exceeds ``max_tokens_per_round`` the OLDEST
        non-system turns are dropped first (D-02 oldest-rounds eviction).
        """
        grown = list(messages)
        grown.append({"role": "assistant", "content": completion})
        grown.append({"role": "user", "content": feedback})
        return self._cap_transcript(grown)

    def _cap_transcript(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """Drop oldest non-system turns until the transcript fits the token cap (D-02)."""
        system = [m for m in messages if m.get("role") == "system"]
        body = [m for m in messages if m.get("role") != "system"]
        while body and self._estimate_tokens(system + body) > self._max_tokens_per_round:
            body.pop(0)  # evict the oldest non-system turn
        return system + body

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, str]]) -> int:
        """Coarse char→token estimate over the chat transcript (metering only)."""
        chars = sum(len(m.get("content", "")) for m in messages)
        return chars // _CHARS_PER_TOKEN

    def _round_cost(self, completion: str) -> CostProgressRecord:
        """Meter a round into a per-round CostProgressRecord (XCUT-05 honest)."""
        tokens = max(1, len(completion) // _CHARS_PER_TOKEN)
        fraction = 1.0 / float(self._max_revise_rounds + 1)
        return CostProgressRecord(
            tokens=tokens,
            verifier_calls=1,
            budget_consumed_fraction=fraction,
        )

    # -----------------------------------------------------------------------
    # prompt + finalize helpers
    # -----------------------------------------------------------------------
    @staticmethod
    def _initial_messages(session: ProblemSession) -> list[dict[str, str]]:
        """Build the initial propose messages from the session Workspace (D-12).

        system = AGENTS.md + SOUL.md (the scaffold); user = PROBLEM.md + TOOLS.md
        (the functional prompt-injected files). Missing files degrade gracefully to
        the spec problem statement so a bare session still proposes.
        """
        files = dict(getattr(session.workspace, "files", {}) or {})
        system_parts = [files[k] for k in ("AGENTS.md", "SOUL.md") if files.get(k)]
        user_parts = [files[k] for k in ("PROBLEM.md", "TOOLS.md") if files.get(k)]
        system = "\n\n".join(str(p) for p in system_parts) or "You are a problem solver."
        user = "\n\n".join(str(p) for p in user_parts) or session.spec.problem_statement
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _build_package(
        self,
        session: ProblemSession,
        branch: BranchState,
        results: list[VerifierResult],
        extracted: str | int | None,
        contamination_flags: list[str],
    ) -> SolutionPackage:
        """Assemble the final SolutionPackage (Task 2 emits SOLUTION_BUILD/FINALIZE).

        For an executable-line solve the package trust is the passed layer (>=2); for
        an AIME convergence/exhaustion the package is LOW-trust (the builder handles
        "no trust-2 layer passed" gracefully). Correctness for AIME is NOT claimed —
        it is the eval-layer GT oracle's call (03-07).
        """
        verified = branch.status is BranchStatus.VERIFIED
        self._emit(
            LifecycleEvent.SOLUTION_BUILD,
            branch,
            contamination_flags,
            training_eligible=verified,
        )
        final_answer = "" if extracted is None else str(extracted)
        package = self._builder.build(
            verifier_results=results,
            final_answer=final_answer,
            reasoning_summary=f"propose-evaluate-revise over {len(results)} layer result(s)",
            trajectory_ref=self._store.trajectory_ref(),
            reproducibility_instructions="Re-run the recorded trajectory through the VerifierGraph.",
        )
        self._emit(
            LifecycleEvent.SOLUTION_FINALIZE,
            branch,
            contamination_flags,
            training_eligible=verified,
            payload=package.model_dump(mode="json"),
        )
        return package

    @staticmethod
    def _top_verifier_result(report: Any) -> VerifierResult:
        """Pick the top VerifierResult to drive the VERIFIER_RESULT PASS/FAIL resolution.

        Prefer the highest-trust PASS (the certifying layer); else the first FAIL;
        else a synthesized weak INCONCLUSIVE so the orchestrator always has a record.
        """
        results = list(getattr(report, "results", []) or [])
        passed = [r for r in results if r.verdict is Verdict.PASS]
        if passed:
            return max(passed, key=lambda r: r.trust_level)
        failed = [r for r in results if r.verdict is Verdict.FAIL]
        if failed:
            return failed[0]
        if results:
            return results[0]
        verdict = Verdict.PASS if getattr(report, "is_solve", False) else Verdict.FAIL
        return VerifierResult(
            verifier_id="loop",
            layer=VerifierLayer.WEAK,
            trust_level=int(getattr(report, "trust_level", 0)),
            verdict=verdict,
            score=0.0,
        )

    # -----------------------------------------------------------------------
    # lifecycle emission (Task 2 — the loop owns no map-walking; orchestrator does)
    # -----------------------------------------------------------------------
    def _emit(
        self,
        event: LifecycleEvent,
        branch: BranchState,
        contamination_flags: list[str],
        *,
        verifier_result: VerifierResult | None = None,
        tool_record: Any | None = None,
        cost_delta: CostProgressRecord | None = None,
        training_eligible: bool = False,
        payload: dict[str, Any] | None = None,
    ) -> None:
        """Emit ``event`` through the Orchestrator with the §5.6 ctx (LIFECYCLE-01).

        The loop NEVER builds a TrajectoryEvent — the orchestrator stamps + GT-strips
        every payload (D-07 + D-15) and resolves the runtime-conditional
        VERIFIER_RESULT / TOOL_RESULT types from the live record.
        """
        ctx: dict[str, Any] = {
            "branch_id": branch.branch_id,
            "contamination_flags": list(contamination_flags),
            "training_eligible": training_eligible,
        }
        if verifier_result is not None:
            ctx["verifier_result"] = verifier_result
        if tool_record is not None:
            ctx["tool_record"] = tool_record
        if cost_delta is not None:
            ctx["cost_delta"] = cost_delta.model_dump(mode="json")
        if payload is not None:
            ctx["payload"] = payload
        self._orchestrator.emit(event, ctx)


def _contamination_flags(session: ProblemSession) -> list[str]:
    """Derive the spec/input contamination provenance honestly (D-07).

    The frozen §3.2 ``ProblemSpec`` carries NO ``contamination_flags`` field and no
    new field may be added (XCUT-03), so this reads the contamination provenance
    that genuinely exists on the §3 bus, conservatively:

      - ``ComponentSpec.contamination_policy`` (an enum present on the spec when the
        spec is a contamination-aware ComponentSpec). Any policy other than
        ``ContaminationPolicy.NONE`` (FLAG / QUARANTINE / REJECT) marks the spec
        contaminated.
      - ``Artifact.contamination_flags`` on any §3.8 input ``Artifact`` reachable
        from the session workspace files (each Artifact carries its own
        ``contamination_flags`` list).

    The result feeds ``stamp_payload(source_flags=...)`` which forces
    ``training_eligibility`` False whenever the returned list is non-empty — so a
    contaminated spec is NEVER admitted into training data (T-03-01-03). When no
    contamination provenance exists the list is empty (a clean spec on a VERIFIED
    branch stays training-eligible).
    """
    flags: list[str] = []

    spec = session.spec
    policy = getattr(spec, "contamination_policy", None)
    if policy is not None and policy is not ContaminationPolicy.NONE:
        policy_value = getattr(policy, "value", str(policy))
        flags.append(f"spec_contamination_policy:{policy_value}")

    # Explicit per-spec flags, if a contamination-aware spec ever carries them.
    flags.extend(str(f) for f in getattr(spec, "contamination_flags", []) or [])

    # Any §3.8 input Artifact reachable via the workspace carries its own flags.
    files = getattr(getattr(session, "workspace", None), "files", {}) or {}
    for value in files.values():
        artifact_flags = getattr(value, "contamination_flags", None)
        if artifact_flags:
            flags.extend(str(f) for f in artifact_flags)

    return sorted(set(flags))


def _recorded_completions(store: Any) -> list[str]:
    """Recover the ordered recorded completions from a TrajectoryStore (D-05).

    Reads the trajectory back (``read_events`` — causal/append order) and, for each
    PROPOSE_END event carrying an ``output_ref`` (the round's completion blob),
    dereferences the blob via ``store.get_blob``. The result is the EXACT ordered
    completion list the live run produced — the replay re-feed source (XCUT-04).
    """
    from alphaapollo.schema.enums import TrajectoryEventType

    completions: list[tuple[int, str]] = []
    for event in store.read_events():
        if event.type is not TrajectoryEventType.HYPOTHESIS_CREATED:
            continue
        ref_payload = event.payload.get("output_ref")
        if not ref_payload:
            continue
        ref = ArtifactRef.model_validate(ref_payload)
        blob = store.get_blob(ref)
        round_index = int(event.payload.get("round_index", len(completions)))
        completions.append((round_index, blob.decode("utf-8")))
    completions.sort(key=lambda pair: pair[0])
    return [text for _idx, text in completions]


def _make_replay_store_cls() -> type:
    """Build the replay-only TrajectoryStore subclass lazily (import-light).

    Imported here (not at module top) so ``alphaapollo.reasoning.loop`` keeps its
    no-heavy-import discipline; the subclass writes replay events to a throw-away
    JSONL but reports the ORIGINAL ``trajectory_ref`` so the rebuilt SolutionPackage
    is byte-identical to the live run's (the original log is the system-of-record,
    XCUT-04).
    """
    from alphaapollo.trajectory.store import TrajectoryStore

    class _ReplayTrajectoryStore(TrajectoryStore):
        def __init__(self, *, original_ref: Any, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self._original_ref = original_ref

        def trajectory_ref(self):  # type: ignore[override]
            return self._original_ref

    return _ReplayTrajectoryStore


def replay_session(
    session: ProblemSession,
    *,
    branch: BranchState,
    store: Any,
    verifier_graph: Any,
    builder: SolutionPackageBuilder,
    router: Any | None = None,
    answer_strategy: AnswerExtractStrategy | None = None,
    llm: Any | None = None,
    max_revise_rounds: int = 4,
) -> LoopResult:
    """Replay a recorded run model-free, reproducing trust + SolutionPackage (XCUT-04).

    Recovers the recorded completions from ``store`` (``read_events`` + dereferenced
    blobs), re-feeds them through the SAME ``verifier_graph`` and pure ``builder`` by
    constructing a ``RecordedSessionLLM`` over the dereferenced completions and
    re-running :meth:`ProposeEvaluateReviseLoop.run` — so replay re-walks the exact
    termination logic and re-builds the package. It MUST NOT call ``llm.propose``:
    pass a guard ``SessionLLM`` (e.g. one that raises) to prove the run is model-free
    (D-05). Replay writes to a FRESH in-memory-style store layered over the original
    ArtifactStore so the recorded log is never mutated.

    Args:
        llm: Ignored for the re-feed (a ``RecordedSessionLLM`` over the recovered
            completions is always used); accepted only so a caller can pass a raising
            guard to assert model-free replay. If the guard is ever invoked the
            recorded set was too short — a bug, surfaced as a fail-loud exhaustion.
    """
    import pathlib as _pathlib
    import tempfile as _tempfile

    from alphaapollo.reasoning.session_llm import RecordedSessionLLM
    from alphaapollo.reasoning.model_router import ModelRouter

    # Recover the recorded completions FIRST (read happens before any replay append),
    # so re-running reproduces the original TrajectoryRef in the rebuilt
    # SolutionPackage (the trajectory is the system-of-record — XCUT-04).
    completions = _recorded_completions(store)
    if not completions:
        raise LoopError("replay_session: no recorded completions found in the store")

    # CR-02 / D-05 / XCUT-04: replay MUST NOT mutate the recorded log. Layer a FRESH
    # TrajectoryStore over a throw-away JSONL that SHARES the original read-only
    # ArtifactStore (so recorded completion blobs are still dereferenceable) — every
    # replay emit() then appends to the throw-away log, never to the original. Re-
    # running replay_session on the same store therefore yields byte-identical
    # results AND leaves the original jsonl unchanged (two replays = same event list).
    replay_root = _pathlib.Path(_tempfile.mkdtemp(prefix="alphaapollo-replay-"))
    original_ref = store.trajectory_ref()
    replay_store_cls = _make_replay_store_cls()
    replay_store = replay_store_cls(
        jsonl_path=replay_root / "replay.jsonl",
        artifacts=store._artifacts,  # share the read-only blob backend, not the log
        original_ref=original_ref,
    )

    recorded_llm = RecordedSessionLLM(list(completions))
    orchestrator = Orchestrator(store=replay_store, session_id=session.id)

    loop = ProposeEvaluateReviseLoop(
        verifier_graph=verifier_graph,
        llm=recorded_llm,
        router=router or ModelRouter(),
        orchestrator=orchestrator,
        store=replay_store,
        builder=builder,
        answer_strategy=answer_strategy,
        max_revise_rounds=max_revise_rounds,
    )
    return loop.run(session, branch=branch)


__all__ = [
    "ProposeEvaluateReviseLoop",
    "replay_session",
    "LoopError",
    "LoopResult",
    "RoundRecord",
    "AnswerExtractStrategy",
    "AimeBoxedStrategy",
    "SessionLLMJudgeAdapter",
    "STEP_EVENT_ORDER",
]
