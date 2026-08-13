"""Single-branch propose → evaluate → revise composition.

The loop owns Reasoning policy and emits typed audit events. It depends only on
the frozen Solver/Verifier protocols, shared Schema records, and the injected
TrajectoryStore. Multi-branch scheduling, budgets, checkpoints and UI are not
part of this first slice.

Trust boundaries. The Solver and Verifier are UNTRUSTED (they run model output and
may be adversarial): the loop hands them only deep copies and never reads back the
object it gave them, so they cannot mutate the candidate/report/projection it
persists, packages, or returns. The injected TrajectoryStore is TRUSTED
infrastructure supplied by the composition root, not model output, so the loop does
not defend against a malicious recorder. Independently of trust, ``run`` returns a
deep-copied ``LoopResult`` (see ``_result``) so the returned graph shares no mutable
object identity with the recorder, the persisted blobs, or across its own fields.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone

from alphaapollo.common.trajectory import TrajectoryStore
from alphaapollo.reasoning.eval.answers import extract_boxed_answer
from alphaapollo.reasoning.protocols import Solver, Verifier, repair_feedback
from alphaapollo.schema import (
    ArtifactRef,
    CandidateSubmission,
    ProblemSpec,
    ProblemView,
    ProvenanceRef,
    SolutionPackage,
    TrajectoryEvent,
    TrajectoryEventType,
    Verdict,
    VerificationReport,
    VerifierResult,
)


class LoopContractError(RuntimeError):
    """A Solver or Verifier violated the frozen single-branch seam."""


@dataclass(frozen=True)
class LoopResult:
    session_id: str
    candidates: tuple[CandidateSubmission, ...]
    reports: tuple[VerificationReport, ...]
    package: SolutionPackage | None

    @property
    def solved(self) -> bool:
        return self.package is not None


class SingleBranchLoop:
    """Legacy single-branch evaluation and certification loop.

    Generic orchestration now lives in :mod:`alphaapollo.workflows`.  This loop
    remains available while evaluation sessions and deterministic-certification
    consumers are migrated without losing their persisted evidence semantics.
    """

    def __init__(
        self,
        *,
        solver: Solver,
        verifier: Verifier,
        trajectory: TrajectoryStore,
        max_rounds: int = 3,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be at least one")
        self._solver = solver
        self._verifier = verifier
        self._trajectory = trajectory
        self._max_rounds = max_rounds

    def run(
        self,
        problem: ProblemSpec,
        *,
        session_id: str,
        branch_id: str = "main",
    ) -> LoopResult:
        if not session_id.strip() or not branch_id.strip():
            raise ValueError("session_id and branch_id must be non-empty")
        public_problem = ProblemView(
            statement=problem.problem_statement,
            constraints=list(problem.constraints),
            domain=problem.domain,
        )
        provenance = ProvenanceRef(id="reasoning.single_branch_loop", version="1")
        self._append(
            TrajectoryEventType.PROBLEM_UNDERSTOOD,
            session_id,
            branch_id,
            {
                "statement": public_problem.statement,
                "constraints": list(public_problem.constraints),
                "domain": public_problem.domain.value,
            },
            provenance=provenance,
        )

        candidates: list[CandidateSubmission] = []
        reports: list[VerificationReport] = []
        seen_candidate_ids: set[str] = set()
        # ``public_problem`` is the private validation baseline; the solver only ever
        # sees deep copies so it cannot mutate the projection we validate against.
        candidate = _require_candidate(self._solver.propose(public_problem.model_copy(deep=True)))
        previous: CandidateSubmission | None = None

        for round_index in range(self._max_rounds):
            self._validate_candidate(
                candidate,
                public_problem=public_problem,
                session_id=session_id,
                branch_id=branch_id,
                round_index=round_index,
                previous=previous,
                seen_candidate_ids=seen_candidate_ids,
            )
            # Authoritative immutable snapshot. Untrusted components (the verifier,
            # and the next revise call) receive independent deep copies so they
            # cannot mutate the candidate we persist, verify, and package -- the
            # candidate objects are mutable Pydantic models.
            snapshot = candidate.model_copy(deep=True)
            seen_candidate_ids.add(snapshot.candidate_id)
            candidates.append(snapshot)
            candidate_artifacts = list(snapshot.artifacts)
            # Every artifact ref the untrusted solver claims must resolve from the
            # store before we record an event that references it -- otherwise a
            # fabricated ref lands in a durable, non-replayable audit graph.
            self._resolve_refs(candidate_artifacts, what="candidate artifact")
            candidate_ref = self._trajectory.put_blob(
                snapshot.model_dump_json().encode("utf-8"),
                type_="application/vnd.alphaapollo.candidate+json",
                created_by="reasoning.single_branch_loop",
                provenance=provenance,
            )
            self._append(
                TrajectoryEventType.HYPOTHESIS_CREATED,
                session_id,
                branch_id,
                {
                    "candidate_id": snapshot.candidate_id,
                    "parent_candidate_id": snapshot.parent_candidate_id,
                    "round": round_index,
                    "candidate_ref": candidate_ref.model_dump(mode="json"),
                },
                artifacts=_dedup_refs([candidate_ref, *candidate_artifacts]),
                provenance=provenance,
            )

            # Private authoritative report snapshot taken immediately: the verifier
            # keeps its own reference to the returned object and, being stateful,
            # could mutate a prior report on a later round. Everything downstream
            # (validation, persistence, packaging, return, revise copy) uses this
            # snapshot, so the loop never reads the verifier's live object again.
            report = _require_report(self._verifier.verify(snapshot.model_copy(deep=True)))
            report = report.model_copy(deep=True)
            certifying_results = _certifying_results(report)
            self._validate_report(report, certifying_results)
            # Resolve EVERY verifier-supplied ref (all result witnesses and failure
            # evidence, certifying or not) before recording the verifier event, so no
            # dangling attacker-supplied ref enters the persisted or returned report.
            report_refs = [result.witness for result in report.results]
            report_refs += [failure.evidence for failure in report.failures]
            self._resolve_refs(report_refs, what="verifier-supplied artifact")
            reports.append(report)
            report_ref = self._trajectory.put_blob(
                report.model_dump_json().encode("utf-8"),
                type_="application/vnd.alphaapollo.verification-report+json",
                created_by="reasoning.single_branch_loop",
                provenance=provenance,
            )
            terminal = not report.is_solve and round_index + 1 == self._max_rounds
            self._append(
                (
                    TrajectoryEventType.VERIFIER_PASSED
                    if report.verdict is Verdict.PASS
                    else TrajectoryEventType.VERIFIER_FAILED
                ),
                session_id,
                branch_id,
                {
                    "candidate_id": snapshot.candidate_id,
                    "round": round_index,
                    "verdict": report.verdict.value,
                    "trust_level": report.trust_level,
                    "is_solve": report.is_solve,
                    "failure_codes": [failure.code for failure in report.failures],
                    "feedback": list(repair_feedback(report)),
                    "report_ref": report_ref.model_dump(mode="json"),
                    "terminal": terminal,
                    "termination_reason": "max_rounds" if terminal else None,
                },
                artifacts=[report_ref],
                provenance=provenance,
            )

            if report.is_solve:
                package = self._package(
                    snapshot,
                    report,
                    certifying_results,
                    artifacts=_dedup_refs([candidate_ref, report_ref, *candidate_artifacts]),
                )
                self._append(
                    TrajectoryEventType.SOLUTION_PACKAGED,
                    session_id,
                    branch_id,
                    {
                        "candidate_id": snapshot.candidate_id,
                        "round": round_index,
                        "trust_level": package.trust_level,
                        "trajectory": package.trajectory_summary.model_dump(mode="json"),
                    },
                    artifacts=list(package.artifacts),
                    provenance=provenance,
                )
                return self._result(session_id, candidates, reports, package)

            if round_index + 1 == self._max_rounds:
                break
            previous = snapshot
            # Deep copies everywhere: the solver cannot mutate the validation baseline,
            # the persisted candidate snapshot, or the already-recorded report.
            candidate = _require_candidate(
                self._solver.revise(
                    public_problem.model_copy(deep=True),
                    snapshot.model_copy(deep=True),
                    report.model_copy(deep=True),
                )
            )

        return self._result(session_id, candidates, reports, None)

    @staticmethod
    def _result(
        session_id: str,
        candidates: list[CandidateSubmission],
        reports: list[VerificationReport],
        package: SolutionPackage | None,
    ) -> LoopResult:
        # Return an independent, internally self-consistent snapshot: deep copies so
        # LoopResult shares no mutable nested object identity with the recorder's
        # retained refs, the persisted blobs, or between reports and the package.
        return LoopResult(
            session_id=session_id,
            candidates=tuple(c.model_copy(deep=True) for c in candidates),
            reports=tuple(r.model_copy(deep=True) for r in reports),
            package=package.model_copy(deep=True) if package is not None else None,
        )

    def _package(
        self,
        candidate: CandidateSubmission,
        report: VerificationReport,
        certifying_results: tuple[VerifierResult, ...],
        *,
        artifacts: list[ArtifactRef],
    ) -> SolutionPackage:
        evidence = tuple(
            result.witness for result in certifying_results if result.witness is not None
        )
        unique_evidence = tuple({(ref.id, ref.hash): ref for ref in evidence}.values())
        risk = max(result.false_positive_risk for result in certifying_results)
        package_artifacts = list(artifacts)
        known_artifacts = {(ref.id, ref.hash) for ref in package_artifacts}
        package_artifacts.extend(
            ref for ref in unique_evidence if (ref.id, ref.hash) not in known_artifacts
        )
        # The candidate's answer_text is the full solution; the package's final_answer
        # is the extracted boxed value (fall back to the whole text if unboxed).
        final_answer = extract_boxed_answer(candidate.answer_text) or candidate.answer_text
        return SolutionPackage(
            final_answer=final_answer,
            reasoning_summary=(
                f"Certified candidate {candidate.candidate_id} at revision round {candidate.round}."
            ),
            executable_evidence=list(unique_evidence),
            verifier_results=list(report.results),
            trust_level=report.trust_level,
            artifacts=package_artifacts,
            reproducibility_instructions=(
                "Replay the ordered trajectory and resolve every ArtifactRef by hash."
            ),
            trajectory_summary=self._trajectory.trajectory_ref(),
            confidence=1.0 - risk,
        )

    def _resolve_refs(self, refs: Iterable[ArtifactRef | None], *, what: str) -> None:
        """Fail loudly if any externally supplied artifact ref does not resolve."""

        for ref in refs:
            if ref is None:
                continue
            try:
                self._trajectory.get_blob(ref)
            except (OSError, ValueError) as exc:
                raise LoopContractError(f"{what} must resolve from the loop ArtifactStore") from exc

    @staticmethod
    def _validate_report(
        report: VerificationReport,
        certifying_results: tuple[VerifierResult, ...],
    ) -> None:
        if not report.is_solve:
            return
        certifying_trust = max(
            (result.trust_level for result in certifying_results),
            default=0,
        )
        if (
            report.verdict is not Verdict.PASS
            or not certifying_results
            or report.trust_level != certifying_trust
        ):
            raise LoopContractError(
                "is_solve requires PASS and trust bound to a zero-risk witnessed result"
            )

    def _append(
        self,
        event_type: TrajectoryEventType,
        session_id: str,
        branch_id: str,
        payload: dict,
        *,
        artifacts: list[ArtifactRef] | None = None,
        provenance: ProvenanceRef,
    ) -> None:
        self._trajectory.append(
            TrajectoryEvent(
                type=event_type,
                event_id=str(uuid.uuid4()),
                session_id=session_id,
                branch_id=branch_id,
                timestamp=datetime.now(timezone.utc),
                payload=TrajectoryStore.stamp_payload(payload, source_flags=[]),
                provenance=provenance,
                artifact_refs=artifacts or [],
            )
        )

    @staticmethod
    def _validate_candidate(
        candidate: CandidateSubmission,
        *,
        public_problem: ProblemView,
        session_id: str,
        branch_id: str,
        round_index: int,
        previous: CandidateSubmission | None,
        seen_candidate_ids: set[str],
    ) -> None:
        if not candidate.candidate_id.strip():
            raise LoopContractError("candidate_id must be non-empty")
        if not candidate.answer_text.strip():
            # An empty answer must never reach the certify gate; otherwise a
            # witness-bearing verifier could package a blank solution as certified.
            raise LoopContractError("answer_text must be non-empty")
        boxed = extract_boxed_answer(candidate.answer_text)
        if boxed is not None and not boxed.strip():
            # A non-empty solution that boxes an EMPTY final answer (``\boxed{}``) is
            # still unscoreable garbage; reject it before certification/packaging so an
            # empty box cannot be certified and then silently packaged as prose.
            raise LoopContractError("boxed final answer must be non-empty")
        if candidate.candidate_id in seen_candidate_ids:
            raise LoopContractError("candidate_id must be unique within the run")
        if candidate.session_id != session_id or candidate.branch_id != branch_id:
            raise LoopContractError("candidate session/branch identity does not match the loop")
        if candidate.problem_view != public_problem:
            raise LoopContractError("candidate changed the GT-free public problem projection")
        if candidate.round != round_index:
            raise LoopContractError("candidate round does not match append order")
        expected_parent = None if previous is None else previous.candidate_id
        if candidate.parent_candidate_id != expected_parent:
            raise LoopContractError("candidate revision lineage is invalid")


def _certifying_results(report: VerificationReport) -> tuple[VerifierResult, ...]:
    return tuple(
        result
        for result in report.results
        if result.verdict is Verdict.PASS
        and result.trust_level >= 2
        and result.witness is not None
        and result.false_positive_risk == 0.0
    )


def _require_candidate(value: object) -> CandidateSubmission:
    if not isinstance(value, CandidateSubmission):
        raise LoopContractError(
            f"Solver must return a CandidateSubmission, got {type(value).__name__}"
        )
    return value


def _require_report(value: object) -> VerificationReport:
    if not isinstance(value, VerificationReport):
        raise LoopContractError(
            f"Verifier must return a VerificationReport, got {type(value).__name__}"
        )
    return value


def _dedup_refs(refs: list[ArtifactRef]) -> list[ArtifactRef]:
    seen: set[tuple[str, str | None]] = set()
    unique: list[ArtifactRef] = []
    for ref in refs:
        key = (ref.id, ref.hash)
        if key not in seen:
            seen.add(key)
            unique.append(ref)
    return unique


__all__ = ["LoopContractError", "LoopResult", "SingleBranchLoop"]
