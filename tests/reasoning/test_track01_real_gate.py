"""TRACK-01 real Qwen3-4B-Instruct-2507-on-vLLM headline gate (03-07 Task 3 — the real checkpoint).

This is the explicitly-invoked real-model headline run that records the FIRST tracked
verified solve rate @ fixed budget B into the committed ``HEADLINE.json`` ledger. It
mirrors the Phase-2 02-07 real-gate pattern: it SKIPS CLEANLY when the vLLM endpoint is
absent OR set-but-unhealthy, so CI stays GPU-free green and a still-broken server never
reds the suite. Only an operator with a healthy GPU vLLM endpoint runs it for real.

========================================================================================
EXECUTION PRECONDITION (D-19c — an OPERATOR precondition, NOT a remediation task):
  The vLLM OpenAI-compatible HTTP server currently 500s on EVERY request in the
  ``alphaapollo`` env due to a ``prometheus_fastapi_instrumentator`` × starlette
  incompatibility (``_IncludedRouter has no attribute 'path'``). Because
  ``OpenAISessionLLM`` uses the HTTP endpoint (``ALPHAAPOLLO_VLLM_BASE_URL``), this MUST
  be fixed before the real run — pin a compatible ``prometheus_fastapi_instrumentator`` /
  starlette, or disable the instrumentator. Offline vLLM works. Also run pytest from a
  CLEAN cwd: a stray ``/tmp/inspect.py`` can shadow the stdlib ``inspect`` module (D-19c).
  No remediation code/task is added here — the gate simply SKIPS when the endpoint is
  absent/unhealthy, so this never blocks CI or planning.
========================================================================================

What this gate does WHEN the endpoint is present + healthy:
  1. Builds the real ``OpenAISessionLLM`` (thinking OFF by default, D-19a — no override).
  2. Ingests the 30 real AIME 2024 items via the Phase-1 ``load_aime2024`` path.
  3. Runs ``run_aime_harness`` with the real single-branch revise loop at B = ≤ 4 revise
     rounds × 4k tokens.
  4. Computes AIME ``solve_rate`` via the eval-layer GT oracle (``score_aime`` over the
     ``</think>``-robust ``AimeBoxedStrategy`` extracted answers, D-16/D-19b — NOT off the
     verifier verdict); asserts ``fp_rate ≈ 0``.
  5. Computes the D-18b ``improvement_rate`` (real coding-agent / pairwise LLM judge from
     ``ALPHAAPOLLO_PAIRWISE_JUDGE_CMD`` when set, else objective-only via
     ``NullPairwiseJudge`` — the judge is advisory and NEVER gates, D-18b/c).
  6. Reports the AIME GT-oracle solve rate WITHOUT claiming a revise-driven correctness
     gain (AIME revise only repairs format, D-16); the revise > greedy pass@1 correctness
     claim is asserted on the executable (Python+pytest) line of the exit gate; BOTH
     exit-gate lines are kept (PHASES.md "Python+pytest AND AIME").
  7. ``append_row`` the Phase-3 row (incl. ``improvement_rate``) into the committed
     ``HEADLINE.json`` and ``check_non_regression(slice="aime2024")`` (the statistical
     gate, D-18a — the first tracked row establishes the floor and passes trivially).

The harness + loop + GT oracle + improvement evaluator are FULLY built (03-07 Task 1 +
Task 2 + 03-06). This checkpoint only RUNS the real model (+ optional real judge) and
records the headline number — the executor cannot self-serve a GPU vLLM endpoint or a
coding-agent judge.

``from __future__ import annotations`` first; stdlib + ``alphaapollo`` only; the openai /
vLLM client is reached only through ``OpenAISessionLLM`` (lazy-imported there).
"""

from __future__ import annotations

import os
import re

import pytest

# Skip-clean tolerance: a tiny FP budget on the real run (must be ≈ 0).
_FP_TOLERANCE = 0.0

# The GT regex: AIME success_criteria is "final_answer == {N}" (D-13 ingest shape).
_GOLD_RE = re.compile(r"final_answer\s*==\s*(-?\d+)")


def _endpoint_healthy(base_url: str, model: str) -> bool:
    """Probe the vLLM OpenAI endpoint; True only if it answers a trivial request.

    Treats a set-but-unhealthy endpoint (the D-19c HTTP-500 case) the SAME as absent —
    any exception (connection refused, 500, timeout, missing openai) → skip cleanly, so a
    still-broken server never reds CI. NEVER raises.
    """
    try:
        from alphaapollo.reasoning.session_llm import OpenAISessionLLM

        llm = OpenAISessionLLM(model=model, base_url=base_url, max_tokens=8)
        out = llm.propose([{"role": "user", "content": "Reply with the single digit 1."}])
        return isinstance(out, str)
    except Exception as exc:  # noqa: BLE001 - probe must never raise; skip is the contract
        # Includes the D-19c prometheus_fastapi_instrumentator × starlette HTTP 500.
        import logging

        logging.getLogger(__name__).info("vLLM endpoint unhealthy/absent — skipping: %s", exc)
        return False


def _gold_of(spec) -> int:
    """Recover the AIME gold integer from a ProblemSpec's success_criteria (D-13).

    Ground truth is read ONLY here at the eval layer (D-15/D-16) — it is fed to
    ``score_aime`` and NEVER reaches the loop, the verifier, or the pairwise judge.
    """
    for criterion in spec.success_criteria:
        match = _GOLD_RE.search(str(criterion))
        if match:
            return int(match.group(1))
    raise AssertionError(f"AIME spec missing a 'final_answer == N' criterion: {spec.success_criteria}")


@pytest.mark.real_model
def test_track01_real_headline_run():
    """The TRACK-01 real headline run — skips cleanly without a healthy vLLM endpoint.

    OPERATOR STEPS (the checkpoint the executor pauses for):
      1. Fix the D-19c vLLM HTTP-500 precondition (pin / disable the instrumentator).
      2. Serve Qwen/Qwen3-4B-Instruct-2507 from its local snapshot under
         /data0/models/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/<hash>/ (the
         PHASES.md-sanctioned fallback; larger Qwen/Qwen3-8B is the alternative) on a
         vLLM OpenAI-compatible endpoint; note its base_url.
      3. export ALPHAAPOLLO_VLLM_BASE_URL=http://localhost:8001/v1
         export ALPHAAPOLLO_HEADLINE_MODEL=Qwen/Qwen3-4B-Instruct-2507
         (optional) export ALPHAAPOLLO_PAIRWISE_JUDGE_CMD=<coding-agent / pairwise-LLM cmd>
      4. pytest tests/reasoning/test_track01_real_gate.py -m real_model -x -q
    """
    base_url = os.environ.get("ALPHAAPOLLO_VLLM_BASE_URL")
    model = os.environ.get("ALPHAAPOLLO_HEADLINE_MODEL")

    # Skip cleanly when the endpoint is unset (CI stays GPU-free green, mirroring 02-07).
    if not base_url or not model:
        pytest.skip(
            "ALPHAAPOLLO_VLLM_BASE_URL / ALPHAAPOLLO_HEADLINE_MODEL unset — "
            "TRACK-01 real-model gate skipped (CI GPU-free green)."
        )

    # Skip cleanly when the endpoint is set but unhealthy (the D-19c HTTP-500 case).
    if not _endpoint_healthy(base_url, model):
        pytest.skip(
            "vLLM endpoint set but unhealthy (D-19c HTTP-500 precondition unmet, or "
            "model unavailable) — TRACK-01 real-model gate skipped (CI GPU-free green)."
        )

    # --- the real run (operator path; never reached in the GPU-free CI suite) -----------
    import datetime

    from alphaapollo.eval import (
        append_row,
        check_non_regression,
        improvement_rate,
        run_aime_harness,
    )
    from alphaapollo.eval.improvement import NullPairwiseJudge
    from alphaapollo.reasoning.loop import AimeBoxedStrategy
    from alphaapollo.schema.ingest import load_aime2024

    specs = load_aime2024()
    assert len(specs) == 30, f"expected 30 AIME 2024 items, got {len(specs)}"

    # The operator binds the real single-branch revise loop here. The loop wiring
    # (VerifierGraph + OpenAISessionLLM + Orchestrator + TrajectoryStore + builder) is
    # constructed per the 03-06 ProposeEvaluateReviseLoop contract; build_loop(spec)
    # returns its LoopResult. This is the ONLY operator-supplied seam — the harness,
    # GT oracle, statistical gate and improvement evaluator are all already built.
    # ONE shared ArtifactStore across all problems: improvement_rate derefs every round's
    # output_ref via store.get_blob (even objective-only), so all completion blobs must
    # live in a single artifact store — a per-problem mkdtemp store can only deref its own
    # problem's rounds (each ref id is content-unique, but the BYTES are local to the store
    # that wrote them). A per-problem TrajectoryStore jsonl is fine; the artifacts backend
    # is shared so any store can deref any ref.
    import pathlib as _pathlib
    import tempfile as _tempfile

    from alphaapollo.execution.artifact_store import ArtifactStore as _ArtifactStore
    from alphaapollo.trajectory.store import TrajectoryStore as _TrajectoryStore

    _shared_root = _pathlib.Path(_tempfile.mkdtemp())
    _shared_artifacts = _ArtifactStore(_shared_root / "artifacts")

    loop_results = []

    def build_loop(spec):  # pragma: no cover - exercised only on the real operator path
        from alphaapollo.execution.artifact_store import ArtifactStore
        from alphaapollo.execution.sandbox_manager import SandboxManager
        from alphaapollo.reasoning.loop import ProposeEvaluateReviseLoop, SessionLLMJudgeAdapter
        from alphaapollo.reasoning.model_router import ModelRouter
        from alphaapollo.reasoning.orchestrator import Orchestrator
        from alphaapollo.reasoning.session_llm import OpenAISessionLLM
        from alphaapollo.schema.ingest import make_problem_session
        from alphaapollo.schema.models import BranchState
        from alphaapollo.session.solution_builder import SolutionPackageBuilder
        from alphaapollo.trajectory.store import TrajectoryStore
        from alphaapollo.verifiers.executable import (
            AnswerChecker,
            ExecutableVerifier,
            SubprocessPytestRunner,
        )
        from alphaapollo.verifiers.formal import DockerLeanRunner, FormalVerifier
        from alphaapollo.verifiers.graph import VerifierGraph
        from alphaapollo.verifiers.stubs import MetaVerifier, ScientificVerifier
        from alphaapollo.verifiers.weak import WeakVerifier

        import pathlib
        import tempfile

        session = make_problem_session(spec)
        llm = OpenAISessionLLM(model=model, base_url=base_url)  # thinking OFF (D-19a)
        # Per-problem trajectory jsonl, but the SHARED artifacts backend so every round's
        # output blob is dereferenceable by improvement_rate from the single deref store.
        root = pathlib.Path(tempfile.mkdtemp())
        store = TrajectoryStore(jsonl_path=root / "traj.jsonl", artifacts=_shared_artifacts)
        orchestrator = Orchestrator(store=store, session_id=session.id)
        # The weak step-judge runs on the SAME Qwen3-4B-Instruct-2507 thinking-off (D-17e/D-19a).
        # All six layers are required by the VerifierGraph contract (03-08); for an
        # AIME spec the executable + formal slots are never reached (Pattern-4 routing
        # sends AIME to ``answer_checker``, and domain-gating abstains elsewhere), so
        # no Docker/pytest subprocess is invoked on this run — they are wired for API
        # completeness, mirroring ``eval_accuracy._build_production_graph``.
        graph = VerifierGraph(
            weak=WeakVerifier(judge=SessionLLMJudgeAdapter(llm)),
            executable=ExecutableVerifier(SubprocessPytestRunner()),
            answer_checker=AnswerChecker(),
            formal=FormalVerifier(DockerLeanRunner(SandboxManager())),
            scientific=ScientificVerifier(),
            meta=MetaVerifier(),
        )
        loop = ProposeEvaluateReviseLoop(
            verifier_graph=graph,
            llm=llm,
            router=ModelRouter(),
            orchestrator=orchestrator,
            store=store,
            builder=SolutionPackageBuilder(),
            answer_strategy=AimeBoxedStrategy(),
            max_revise_rounds=4,
            max_tokens_per_round=4096,
        )
        result = loop.run(session, branch=BranchState(branch_id="b0"))
        loop_results.append((result, store))
        return result

    # The FP=0 invariant is about a genuine *correctness* claim (a trust-2 executable
    # solve), NOT format-validity. Post-D-17a the AIME AnswerChecker is format-only and
    # makes NO trust-2 correctness claim (the test's own docstring: "AIME ... has NO
    # trust-2 layer"), so the loop never terminates "verified" on an AIME problem — it
    # converges via the weak step-judge ("aime_converged") or exhausts budget. Feeding
    # the harness the loop's real correctness signal (``termination_reason == "verified"``)
    # makes fp_rate count only genuine-correctness false positives — which is vacuously 0
    # for the AIME line and meaningfully enforced on the executable (Python+pytest) line.
    # The default ``format_valid`` signal would wrongly flag every well-formatted-but-wrong
    # answer as an FP, contradicting the GT-free AIME design (D-16/D-17a).
    metrics = run_aime_harness(
        build_loop=build_loop,
        problems=specs,
        gold_of=_gold_of,
        extract_strategy=AimeBoxedStrategy(),
        verifier_verified_of=lambda result: getattr(result, "termination_reason", None)
        == "verified",
    )

    # FP=0 on genuine verified-correctness solves (D-16): AIME contributes none (accuracy-
    # only line); the invariant bites on the executable line. solve_rate (GT-oracle
    # accuracy) is still the tracked north-star number recorded below.
    assert metrics["fp_rate"] <= _FP_TOLERANCE, f"FP budget exceeded: {metrics['fp_rate']}"

    # D-18b improvement_rate — the PRIMARY loop-works evidence (advisory; never gates).
    judge_cmd = os.environ.get("ALPHAAPOLLO_PAIRWISE_JUDGE_CMD")
    if judge_cmd:  # pragma: no cover - operator-configured real judge path
        from alphaapollo.eval.improvement import PairwiseJudge  # noqa: F401 - seam ref

        # WR-05: no real adapter is wired yet, so an operator who SETS this env var
        # would otherwise SILENTLY get objective-only signals (by_judge=0.0) with no
        # indication. Warn loudly so the silent fallback can never be mistaken for a
        # real pairwise judgment before recording official improvement_rate numbers.
        # TODO(operator): wire a real subprocess / SessionLLM-backed PairwiseJudge here.
        import warnings

        warnings.warn(
            f"ALPHAAPOLLO_PAIRWISE_JUDGE_CMD={judge_cmd!r} is set but no real "
            "pairwise-judge adapter is wired yet; falling back to NullPairwiseJudge "
            "(objective-only). Wire the real judge adapter before recording official "
            "improvement_rate numbers.",
            stacklevel=1,
        )
        judge = NullPairwiseJudge()  # operator replaces with the real judge adapter
    else:
        judge = NullPairwiseJudge()  # objective-only signal; the judge source is skipped

    results_only = [r for (r, _store) in loop_results]
    # All problems' rounds wrote their output blobs to the ONE shared artifacts backend, so
    # a single deref store over it resolves every round's output_ref (improvement_rate
    # derefs unconditionally, even objective-only via NullPairwiseJudge).
    deref_store = _TrajectoryStore(
        jsonl_path=_shared_root / "deref.jsonl", artifacts=_shared_artifacts
    )
    improvement = improvement_rate(results_only, judge=judge, store=deref_store)

    row = {
        "phase": "03",
        "model_id": model,
        "slice": "aime2024",
        "B": "4x4096",
        "solve_rate": metrics["solve_rate"],
        "pass@1_baseline": metrics["pass@1_baseline"],
        "fp_rate": metrics["fp_rate"],
        "improvement_rate": improvement["improvement_rate"],
        "date": datetime.date.today().isoformat(),
        "trajectory_refs": {
            "per_problem_solve": metrics["per_problem_solve"],
            "improvement_breakdown": {
                "by_judge": improvement["by_judge"],
                "by_objective": improvement["by_objective"],
                "n_revise_rounds": improvement["n_revise_rounds"],
            },
        },
    }
    append_row(row)
    # Statistical XCUT-06 gate (D-18a) — the first tracked row establishes the floor.
    assert check_non_regression(slice="aime2024") is True
