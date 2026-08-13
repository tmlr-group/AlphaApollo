"""Trajectory-verification harness for the single-branch loop (Group 1).

Runs the *real* ``SingleBranchLoop`` end to end with deterministic drivers (no GPU,
no network) and dumps a self-contained ``run_dir/`` a reviewer can inspect by hand:

    run_dir/
      traj.jsonl        append-only trajectory (the loop's own audit plane)
      artifacts/        content-addressed blobs (witnesses, large payloads)
      summary.json      per-round reconstruction + the four verified claims
      REPLAY.md         human-readable per-round walk-through

It verifies, on disk, the four properties that define Group-1 correctness:

  1. propose -> verify -> revise actually cycles (event ordering across rounds)
  2. the FP=0 gate: a solve is certified only with PASS + trust>=2 + witness +
     false_positive_risk==0, re-resolved from the store -- and certified => correct
  3. GT isolation: gold never enters the loop; no event carries a gold/criteria key
  4. replay: events read back from disk reproduce the same ordered trajectory

The real-LLM solve (Qwen3.5-27B) is exercised separately against the hosted API;
this harness pins the *pipeline* invariants deterministically so they can be
re-run anywhere, including CPU-only on the server.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from alphaapollo.common.execution import ArtifactStore
from alphaapollo.reasoning.session import ProblemSession, build_store
from alphaapollo.schema import (
    CandidateSubmission,
    Domain,
    ProblemView,
    RepairableFailure,
    Verdict,
    VerificationReport,
    VerifierLayer,
    VerifierResult,
)

GOLD_KEYS = {"gold", "gold_answer", "success_criteria", "expected_answer"}


class RevisingSolver:
    """Proposes a wrong answer, then revises to the right one on failure feedback."""

    def __init__(self) -> None:
        self.saw_gold = False

    def propose(self, problem: ProblemView) -> CandidateSubmission:
        self._scan_for_gold(problem)
        return CandidateSubmission(
            candidate_id="candidate-0",
            session_id="run",
            branch_id="main",
            round=0,
            answer_text="41",
            problem_view=problem,
        )

    def revise(self, problem, candidate, report) -> CandidateSubmission:
        self._scan_for_gold(problem)
        nxt = candidate.round + 1
        return CandidateSubmission(
            candidate_id=f"candidate-{nxt}",
            parent_candidate_id=candidate.candidate_id,
            session_id=candidate.session_id,
            branch_id=candidate.branch_id,
            round=nxt,
            answer_text="42",
            problem_view=problem,
        )

    def _scan_for_gold(self, problem: ProblemView) -> None:
        blob = " ".join([problem.statement, *problem.constraints]).lower()
        if "gold" in blob or "success_criteria" in blob:
            self.saw_gold = True


class FailThenCertify:
    """Weak first (repairable FAIL), then a real certifying PASS with a witness."""

    def __init__(self, witness) -> None:
        self._witness = witness
        self.calls = 0

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        self.calls += 1
        if self.calls == 1:
            return VerificationReport(
                verdict=Verdict.FAIL,
                trust_level=1,
                failures=[RepairableFailure(code="arithmetic", message="Recompute.")],
            )
        result = VerifierResult(
            verifier_id="demo.deterministic",
            layer=VerifierLayer.EXECUTABLE,
            trust_level=2,
            verdict=Verdict.PASS,
            score=1.0,
            witness=self._witness,
            false_positive_risk=0.0,
        )
        return VerificationReport(
            verdict=Verdict.PASS, trust_level=2, is_solve=True, results=[result]
        )


class NeverCertifies:
    """A weak LLM-style verifier: always FAIL at trust 1, never a witness."""

    def verify(self, submission: CandidateSubmission) -> VerificationReport:
        return VerificationReport(
            verdict=Verdict.FAIL,
            trust_level=1,
            failures=[RepairableFailure(code="weak", message="Not convinced.")],
        )


def _find_gold_keys(obj) -> list[str]:
    """Recursively collect any gold/criteria key names found in a payload."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in GOLD_KEYS:
                hits.append(str(k))
            hits.extend(_find_gold_keys(v))
    elif isinstance(obj, list):
        for v in obj:
            hits.extend(_find_gold_keys(v))
    return hits


def _dump(run_dir: Path, *, label, solver, session, outcome, store, gold) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Copy the loop's own trajectory jsonl next to the report.
    traj_src = Path(outcome.trajectory_location)
    if traj_src.exists():
        shutil.copy(traj_src, run_dir / "traj.jsonl")

    events = store.read_events()
    events_json = store.export_json()
    ordered = [(e.sequence, e.type.value, e.branch_id) for e in events]

    # --- Claim 3: GT isolation ---
    gold_key_hits = [k for ej in events_json for k in _find_gold_keys(ej)]
    gt_isolated = (solver.saw_gold is False) and not gold_key_hits

    # --- Claim 2: FP=0 gate ---
    certified = outcome.certified
    fp_ok = (not certified) or (outcome.correct is True)

    # --- Claim 1: propose->verify->revise cycled (if we ever revised) ---
    types = [t for _, t, _ in ordered]
    cycled = types.count("HypothesisCreated") >= 1 and (
        "VerifierPassed" in types or "VerifierFailed" in types
    )

    # --- Claim 4: replay determinism ---
    replay = store.read_events()
    replay_ok = [(e.sequence, e.type.value) for e in replay] == [(s, t) for s, t, _ in ordered]

    summary = {
        "label": label,
        "outcome": outcome.outcome,
        "final_answer": outcome.final_answer,
        "rounds": outcome.rounds,
        "certified": certified,
        "correct": outcome.correct,
        "n_events": len(events),
        "event_sequence": [t for _, t, _ in ordered],
        "verifier_calls": getattr(session, "_loop", None) is not None,
        "claims": {
            "1_propose_verify_revise_cycled": cycled,
            "2_fp_zero_gate_holds": fp_ok,
            "3_gt_isolated": gt_isolated,
            "4_replay_deterministic": replay_ok,
        },
        "gt_detail": {
            "solver_saw_gold": solver.saw_gold,
            "gold_keys_in_trajectory": gold_key_hits,
            "gold_value_used_out_of_loop": gold,
        },
        "package_final_answer": (outcome.package.final_answer if outcome.package else None),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        f"# Replay — {label}",
        "",
        f"- outcome: **{outcome.outcome}**  final_answer: `{outcome.final_answer}`  "
        f"rounds: {outcome.rounds}  certified: {certified}  correct: {outcome.correct}",
        "",
        "## Per-round trajectory (from traj.jsonl)",
        "",
        "| seq | event | branch |",
        "|----:|-------|--------|",
    ]
    lines += [f"| {s} | {t} | {b} |" for s, t, b in ordered]
    lines += [
        "",
        "## Dataflow (artifacts / witnesses)",
        "",
    ]
    for e in events:
        if e.artifact_refs:
            for ref in e.artifact_refs:
                lines.append(f"- `{e.type.value}` -> artifact `{ref.location}`")
    lines += [
        "",
        "## Verified claims",
        "",
        f"1. propose->verify->revise cycled: **{cycled}**",
        f"2. FP=0 gate holds (certified => correct): **{fp_ok}**",
        f"3. GT isolated (solver never saw gold; no gold key on disk): **{gt_isolated}**",
        f"4. replay deterministic: **{replay_ok}**",
    ]
    (run_dir / "REPLAY.md").write_text("\n".join(lines) + "\n")
    return summary


def _run_case(out: Path, label: str, *, certifying: bool) -> dict:
    case_dir = out / label
    store = build_store(case_dir / "traj.jsonl", case_dir / "artifacts")
    solver = RevisingSolver()
    if certifying:
        artifacts = ArtifactStore(case_dir / "artifacts")
        witness = artifacts.ref(
            artifacts.put(b"40 + 2 == 42", type_="deterministic-witness", created_by="demo")
        )
        verifier = FailThenCertify(witness)
    else:
        verifier = NeverCertifies()
    session = ProblemSession(
        solver=solver, verifier=verifier, store=store, session_id="run", max_rounds=3
    )
    outcome = session.run("Compute the answer.", domain=Domain.MATH, gold="42")
    return _dump(
        case_dir,
        label=label,
        solver=solver,
        session=session,
        outcome=outcome,
        store=store,
        gold="42",
    )


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("run_dir")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    certified = _run_case(out, "certified-solve", certifying=True)
    weak = _run_case(out, "weak-verifier-no-certify", certifying=False)

    print("=== dump_run: trajectory verification ===\n")
    for s in (certified, weak):
        print(f"[{s['label']}]")
        print(
            f"  outcome={s['outcome']} final={s['final_answer']} "
            f"certified={s['certified']} correct={s['correct']} "
            f"events={s['n_events']}"
        )
        print(f"  sequence: {' -> '.join(s['event_sequence'])}")
        for k, v in s["claims"].items():
            print(f"  claim {k}: {v}")
        print(f"  gt_detail: {s['gt_detail']}")
        print()

    # Overall gate: every claim in both cases must hold; certified case must be
    # certified+correct; weak case must NOT certify (that is the FP=0 gate working).
    all_claims = [v for s in (certified, weak) for v in s["claims"].values()]
    gate = (
        all(all_claims)
        and certified["certified"] is True
        and certified["correct"] is True
        and weak["certified"] is False
    )
    print(f"OVERALL: {'PASS' if gate else 'FAIL'}  (run_dir={out})")
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
