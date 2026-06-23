> [!CAUTION]
> ## $\color{red}{\textbf{MANDATORY REVIEW RULES — READ FIRST}}$
>
> ### $\color{red}{\textbf{Rule 1 — Review and fix workflow (all AlphaApollo v3 phases from now on)}}$
>
> Reviewer finds an issue **→** open a GitHub issue (reproduction + module + severity) **→** the Reviewer (or that module's owner) fixes it **→** open a PR that links the issue and ships a regression test (**RED** before the fix **→ GREEN** after) **→** the Sub-coordinator reviews & merges.
>
> **Issue template / example:** https://github.com/tmlr-group/AlphaApollo/issues/4
>
> ### $\color{red}{\textbf{Rule 2 — No AI-only reviews or experiments}}$
>
> Do **NOT** simply run **cc / codex** (Claude Code / Codex) to scan the code, paste the report, and open issues — and do **NOT** simply use **cc / codex** to run the experiments.
>
> ### $\color{red}{\textbf{Manual code review AND manual experiment runs are REQUIRED.}}$

---

# Phase 2 (GSD Phase 3) — Session Loop (Propose-Evaluate-Revise) + Trajectory — Review & Test Plan

> Internal team working document (not published with the `docs/` site). Scope: **review and testing of Phase 2 / GSD Phase 3 "Session Loop (Propose-Evaluate-Revise) + Trajectory" only.**
> The project ships **one phase at a time** (Phase 0 → 1 → … → 5, PHASES numbering). The review/testing inside this plan runs **in parallel**; the coordination layer then consolidates the results, and the lead coordinator decides whether the exit gate passes.
> Date: 2026-06-20 ｜ Authoritative spec: `docs/design/HLD.md` (§3 data contracts, §5.6–5.8 lifecycle, §10 invariants) and `docs/design/PHASES.md` (Phase 2 exit gate) + the locked decisions **D-01..D-19**. Implementation summaries: `.planning/phases/03-session-loop-propose-evaluate-revise-trajectory/03-0{1..8}-SUMMARY.md` (local-only — `.planning/` is gitignored, `commit_docs=false`).

---

## TL;DR — what this round is and what landed (read this first)

**What this round is.** Phase 2 (GSD Phase 3) builds the **engine** of AlphaApollo v3: the closed, single-branch **propose → evaluate → revise** loop that turns a fixed compute budget `B` into verifier-confirmed `SolutionPackage`s, the **append-only typed-event trajectory log** that records every step in causal order and **replays bit-identically without re-calling the model**, and the **D-17 rework that makes the verifier kernel ground-truth-free at the source** (the WEAK layer becomes a real `Qwen3-4B-Instruct-2507` LLM step-judge whose feedback drives revise). It is also the phase where the **north-star number is first put on the board**: the **verified solve rate @ fixed budget `B`**, which must be **non-decreasing (within statistical tolerance) every phase thereafter**. This document is the **review & test plan** for that phase: a light independent pass over each new artifact, independent red→green re-verification of the 6 bugs (F1–F6) execution + the real headline run surfaced, and one reproduced end-to-end headline run on a real `Qwen3-4B-Instruct-2507`-on-vLLM endpoint.

**What this round is *not*.** It is **NOT** another "no-GPU" phase. Phase 2 is where the **first real model run** enters the project: the TRACK-01 headline gate serves `Qwen/Qwen3-4B-Instruct-2507` on vLLM and runs 30 real AIME 2024 problems through the live loop. **Everything else stays GPU-free** behind injected fakes / recorded doubles (the `FakeSessionLLM` is the D-05 record/replay source). No training, no multi-branch scheduling (that is Phase 3 / GSD Phase 4 — the `RunManager`). `third_party/verl/` is untouched.

**The two load-bearing invariants of this phase:**
1. **GT-isolation (D-15/D-16/D-17a)** — ground truth (`gold` / `expected`) must **NEVER** reach the loop, the verifier, or any trajectory payload. The eval-layer GT oracle is the *only* place gold is read.
2. **FP = 0** (carried over from Phase 1) — a **trust-bearing (trust ≥ 2) verified solve must be genuinely correct**. Post-D-17a the AIME line is **format-only (no trust-2 correctness layer)**, so FP=0 is enforced on the **executable (Python + pytest) line**; the AIME line records **GT-oracle accuracy**, not a verified-solve claim.

**New files this round** (all `A`-added on `phase-2/session-loop-trajectory`, except the `verifiers/` files which are `M`-modified by D-17; `*.pyc` / `__pycache__` omitted):

```
alphaapollo/
├── trajectory/                         # TRAJ-01/02, XCUT-04 — the replayable causal log
│   ├── __init__.py
│   └── store.py                        # TrajectoryStore: append-only JSONL (one event/line, causal order),
│                                       #   ArtifactStore blob offload (payload holds only an ArtifactRef, D-06),
│                                       #   read_events() replay (derefs refs, never re-calls the LLM — D-05),
│                                       #   single stamp_payload choke point (D-07 stamping + D-15 GT-strip)
├── session/                            # SESSION-01..04, D-12/D-13 — single-branch mechanics + assembly
│   ├── __init__.py
│   ├── program_graph.py                # ProgramGraph add_node/next/fork + BranchState transitions (SESSION-02)
│   ├── workspace.py                    # 4-file Workspace: PROBLEM.md/TOOLS.md (prompt-injected) + AGENTS.md/SOUL.md (SESSION-03, D-12)
│   ├── problem_session.py              # ProblemSession open/snapshot/restore — bit-identical via the Phase-1 snapshotter (SESSION-01, XCUT-04)
│   └── solution_builder.py             # SolutionPackageBuilder.build() — pure assembly, confidence = base × (1 − fp_risk) (SESSION-04, D-13)
├── reasoning/                          # REASON-01/02, LIFECYCLE-01 — the model seam, the dispatcher, the loop
│   ├── __init__.py
│   ├── session_llm.py                  # SessionLLM seam (lazy openai import; thinking OFF by default, D-19a) + recorded FakeSessionLLM (D-05)
│   ├── model_router.py                 # static single-model ModelRouter → the one pinned Qwen3-4B-Instruct-2507 (D-09)
│   ├── orchestrator.py                 # live emit() dispatcher: §5.7 map → TrajectoryEvent, runtime verdict typing,
│   │                                   #   §5.8 EventRegistry Veto/Patch/Override in registration order (LIFECYCLE-01, TRAJ-02)
│   └── loop.py                         # ProposeEvaluateReviseLoop.run() — the closed loop (REASON-01) + replay_session() (D-05)
├── verifiers/                          # D-17 (user-authorized 2026-06-18) — EDITS to the Phase-1 kernel, executed as Phase-2 tasks
│   ├── base.py                         #   M — JudgeClient seam surface (mirrors the Phase-1 Scorer seam)
│   ├── executable.py                   #   M — AnswerChecker is now GT-FREE / format-only (no gold read), trust-1 (D-17a)
│   ├── weak.py                         #   M — WeakVerifier is a Qwen3-4B-Instruct-2507 LLM step-judge over an injected JudgeClient (D-17b/D-19a)
│   ├── graph.py                        #   M — weak step-feedback routed into repairable_failures (D-17c)
│   ├── eval_accuracy.py                #   M — call-sites updated to the new JudgeClient/WeakVerifier signatures
│   └── __init__.py                     #   M — barrel re-exports
└── eval/                               # TRACK-01, XCUT-06 (now ACTIVE), D-18 — the committed ledger + improvement signal
    ├── __init__.py
    ├── headline.py                     # HEADLINE ledger + statistical XCUT-06 non-regression gate (D-18a) + eval-layer GT oracle (D-16) + AIME revise-vs-pass@1 harness
    ├── improvement.py                  # D-18b pairwise feedback-driven improvement evaluator (injected judge seam + objective trajectory signals)
    └── HEADLINE.json                   # ← the committed in-repo ledger (D-10); now holds the first phase-03 row

tests/                                  # ~213 new cases (full suite is GPU-free; the one real gate skips cleanly w/o an endpoint)
├── trajectory/  (test_store_append.py · test_store_replay.py · conftest.py)
├── session/     (test_program_graph.py · test_workspace.py · test_problem_session.py · test_solution_builder.py · conftest.py)
├── reasoning/   (test_session_llm.py · test_model_router.py · test_orchestrator_emit.py · test_orchestrator_order.py ·
│                 test_loop_revise.py · test_loop_lifecycle_order.py · test_loop_replay.py · test_loop_no_gt_leak.py ·
│                 test_headline_ledger.py · test_improvement_signal.py · test_track01_real_gate.py · conftest.py)
└── verifiers/   (test_executable.py · test_weak.py · test_weak_judge.py · test_graph_ordering.py · conftest.py — updated in lockstep with D-17)

.github/reviews/
└── phase-2-review-plan.md              # ← this document
```

**The job, in one line:** independently confirm this engine is honest — that **no ground truth ever leaks into the loop / verifier / trajectory**, that **replay is bit-identical and never re-calls the model**, that **a trust-2 "verified solve" is genuinely correct (FP=0 on the executable line)** — re-derive each of F1–F6 from first principles (revert the one-line fix, watch its regression test go red, restore it, watch it go green), then reproduce the TRACK-01 real headline run once on a clean checkout (the first tracked **verified solve rate @ B**) — before the project advances to Phase 3 (the `RunManager`).

---

## Glossary (read this first)

- **HLD** — High-Level Design (`docs/design/HLD.md`). `§3` = the frozen data contracts (`ProgramGraph`/`BranchState`, `ProblemSession`, `SolutionPackage`, `TrajectoryEvent`, `CostProgressRecord`); `§5.6` = the per-step lifecycle order; `§5.7` = the `LIFECYCLE_EMITS_TRAJECTORY` map; `§5.8` = the `EventRegistry` handler effects. The engine this phase builds *interprets* these contracts; it must not change them.
- **The loop** — `ProposeEvaluateReviseLoop.run()` (REASON-01): a single-branch `propose → VerifierGraph.verify → revise` cycle. On a *repairable* fail it injects the **white-listed, GT-free** `repairable_failures` into a token-capped transcript and re-verifies (D-01, bounded by D-02/D-15); it terminates per D-04 / D-17c/d.
- **Trust level** — the layer a verdict came from: weak = 1, executable/answer = 2, formal = 3. A "verified solve" needs **trust ≥ 2**. **Post-D-17a the AIME AnswerChecker is FORMAT-ONLY at trust 1** — AIME has **no trust-2 correctness layer**, so an AIME `is_solve` is structurally impossible (this is intended, not a bug).
- **Dual termination (D-04 / D-17c/d)** — the **executable (pytest) line** stops on the first PASS clearing the solve bar (trust ≥ 2). The **AIME line** (no trust-2 layer) stops on **weak-judge convergence** (the step-judge reports no more actionable step issues **and** the format check is valid) OR per-problem budget `B` consumed (≤ 4 revise rounds × 4k tokens). A non-repairable fail stops the branch early as FAILED (D-03). The in-process `LoopResult.termination_reason` (`"verified" | "aime_converged" | "non_repairable" | "budget_exhausted"`) disambiguates the two FAILED meanings **without adding a frozen `BranchStatus` field** (XCUT-03).
- **GT-isolation (D-15 / D-16 / D-17a)** — ground truth (`gold` / `expected`) is read **only** at the eval-layer GT oracle (`score_aime`). It must **never** reach the loop, the verifier kernel, the pairwise judge, or any trajectory payload. `stamp_payload` strips `gold`/`expected` recursively from every event before write as **belt-and-suspenders** (D-17a removes it at the source verifier; the trajectory-side strip is retained defense-in-depth).
- **Deterministic replay (D-05 / XCUT-04)** — `read_events()` / `replay_session()` reconstruct the run from the recorded JSONL by **dereferencing `ArtifactRef`s — never re-calling the LLM**, and **never mutating the recorded log**. A re-run yields a byte-identical `SolutionPackage` (`model_dump()`) carrying the original `TrajectoryRef`.
- **FP = 0 / solve rate** — **FP (false-positive)** = a trust-bearing (trust ≥ 2) layer marked a WRONG solution VERIFIED (must be exactly 0; enforced on the executable line). **solve_rate** = the GT-oracle accuracy over the model's `</think>`-robust extracted answers (the tracked north-star number per slice).
- **improvement_rate (D-18b)** — the **primary early-phase loop-works signal**: per problem per revise round, is round k+1 better than round k given the feedback, via (i) an injected pairwise judge and (ii) objective trajectory signals. **Advisory / diagnostic — it NEVER certifies correctness** (FP≈0 stays the GT oracle's job, D-16/D-18c).
- **XCUT (Cross-Cutting gate)** — a standing invariant in *every* phase (XCUT-01..06). **XCUT-06 (no headline regression) is FIRST ACTIVE this phase** — the first tracked row establishes the floor; thereafter the **statistical** non-regression gate (paired McNemar / bootstrap CI on Δsolve_rate, D-18a) must not fire.
- **SC (Success Criterion)** — a concrete testable bar; five (SC1–SC5).
- **Finding** — an issue surfaced during this phase that must be independently re-verified red→green. Six are listed (F1–F6, all fixed): three correctness bugs the manual code review caught on this phase's own invariants, plus three operator-seam bugs the **real** headline run surfaced (invisible to the GPU-free suites, which `pragma: no cover` the real path). Plus standing **carryovers**.
- **Coordinator / sub-coordinator** — Zhanke Zhou is the lead coordinator; each group (A/B/C) has its own sub-coordinator.
- **Author / Reviewer** — "Author" is whoever opened the PR under review; "Reviewer" is the in-group cross-review partner (or the sub-coordinator for GT-isolation / FP=0-critical / frozen-contract changes).
- **Owns** — for this phase, "owns module X" means: review X's contracts/code **and** own (write / re-verify) **X's tests**. Tests are not a separate person's job — they travel with the module.

---

## Assignment principles

1. **Continuity — module ownership carries over from Phase 1.** Whoever owned a module in Phase 1 owns its Phase-2 descendant, so the prior context is reused instead of re-learned:
   - **`verifiers/graph.py` + `verifiers/weak.py` stay with Jiaxuan Wang** (he owned them in Phase 1 — D-17 only *edits* them: graph routes the weak step-feedback, weak becomes the LLM step-judge).
   - **`verifiers/executable.py` (+ `base.py`) + the model-call seam (`session_llm.py`/`model_router.py`) stay with Jiang Liu** (his Phase-1 trust-2 layer; D-17 makes `AnswerChecker` GT-free, and the model seam backs his weak step-judge via the `JudgeClient` seam — the descendant of his Phase-1 `Scorer` seam).
   - **`session/problem_session.py` (+ `workspace.py`) goes to Tian Cheng** (problem_session reuses *his* Phase-1 `WorkspaceSnapshotter` for the bit-identical round-trip).
   - **`session/solution_builder.py` + the contamination-provenance wiring go to Jinbo Hu** (`confidence = base × (1 − fp_risk)` and the contamination/eligibility logic both reuse *his* Phase-1 `fp_risk`).
   - **The trajectory log + the deterministic-replay guarantee go to Zongze Li** (his Phase-1 truth-oracle rigor — `store.py` plus the replay path through `read_events()`/`replay_session()`); the **ArtifactStore offload** is cross-reviewed by Jiang Liu (his Phase-1 `artifact_store.py`).
   - **Group C is role-divided** (per the coordinator's call): **Zongze, Weikai, Ruiqiu run the experiments** (replay run / the TRACK-01 GPU headline / the GPU-free harness + statistical-gate verification respectively), **Jinbo does the detailed correctness analysis** (the assembly + `stamp_payload` stamping/strip + contamination + the statistical-gate methodology), and **Yiming covers the rest** (the codebase-spanning GT-isolation audit + the module-contract & test-coverage review). The **north-star ledger** stays with Ruiqiu (his Phase-1 labeled-eval discipline).
   - **`session/program_graph.py` (the BranchState state machine) + the integration/regression/contract-drift backbone go to Xiangyu Lu** — the global regression gate (X1), the `tests/schema/` drift guard (XCUT-03), the module-top import + `verifiers→reasoning` cycle guards (XCUT-02), and `git diff third_party/verl` (XCUT-01) — i.e. the whole cross-phase safety net.
   - **`loop.py` stays whole with Tangyu Jiang** (the engine is one coherent module). The two findings that physically live in `loop.py` — **F1** (contamination honesty) and **F2** (replay determinism) — are *re-verified* by the people who own that invariant on the trust surface (Jinbo, Zongze), with Tangyu as the file-context reviewer; that is normal cross-review, not a hand-off of `loop.py` ownership.
2. **Whole-picture first** — **every group has someone on the reasoning/verifier contracts, someone on session/trajectory, and someone on the eval/headline path** (a flat split by module, not by domain), so all three groups build an end-to-end view of loop → trajectory → verifier → ledger.
3. **Tests travel with the module; experiments are shared.** There is **no dedicated "tests person" and no dedicated "runner."** Each owner reviews their module **and** owns its tests. The three run-heavy experiments (headline run, regression gate, replay run) are **group-shared — anyone runs them as needed**; each just has a named *coordinator* who consolidates the result. (This is the change from Phase 1, where tests/experiments were concentrated on specific people.)
4. **Two people on the load-bearing work** — anything touching **GT-isolation**, **FP=0**, **replay-determinism**, or a **frozen contract** gets a primary owner **plus** a second reviewer (the relevant sub-coordinator; for replay, also Zongze) and **must ship with a red→green test**.

---

## Scope (what this round covers)

- **A light independent pass**: read each artifact once against `HLD §3 / §5.6–5.8 / §10`, the locked decisions `D-01..D-19`, and its plan SUMMARY (not a full re-review from scratch — the phase was executed, self-verified, and code-reviewed; see `03-VERIFICATION.md` + `03-REVIEW.md`, both local-only).
- **Independently re-verify the 6 findings (F1–F6)** and that each is already fixed. For each: ① reproduce the original failure mode from first principles → ② confirm the fix holds → ③ confirm the shipped regression test actually fails without the fix.
- **Re-confirm the TRACK-01 headline run** end-to-end on a real `Qwen3-4B-Instruct-2507`-on-vLLM endpoint: the first phase-03 row appended to `HEADLINE.json` with **FP = 0** on the correctness line, the statistical XCUT-06 gate green, and `solve_rate` recorded reproducibly.

**Artifacts under review**
- Trajectory `alphaapollo/trajectory/`: `store.py` `__init__.py`
- Session `alphaapollo/session/`: `program_graph.py` `workspace.py` `problem_session.py` `solution_builder.py` `__init__.py`
- Reasoning `alphaapollo/reasoning/`: `session_llm.py` `model_router.py` `orchestrator.py` `loop.py` `__init__.py`
- Verifiers (D-17 edits) `alphaapollo/verifiers/`: `base.py` `executable.py` `weak.py` `graph.py` `eval_accuracy.py` `__init__.py`
- Eval `alphaapollo/eval/`: `headline.py` `improvement.py` `HEADLINE.json` `__init__.py`
- Tests `tests/trajectory/` + `tests/session/` + `tests/reasoning/` + the updated `tests/verifiers/` — ~213 cases

---

## Acceptance baseline (exit gate)

**The 5 Success Criteria (all must be green)**
- **SC1 — Trajectory (TRAJ-01/02, XCUT-04).** `TrajectoryStore` appends **one `TrajectoryEvent` per JSONL line in causal order**; bulky completions/witnesses go to the injected Phase-1 `ArtifactStore` and the payload holds only an `ArtifactRef` (D-06); `read_events()` reconstructs in causal order by **dereferencing refs, never re-calling the LLM** (D-05) and **never mutating the log**; the single `stamp_payload` choke point does honest contamination/eligibility stamping (D-07) **and strips `gold`/`expected` recursively** (D-15).
- **SC2 — Session mechanics + assembly (SESSION-01..04, D-12/D-13).** `ProgramGraph` `add_node`/`next`/`fork` + `BranchState` status transitions over the frozen §3.3 contracts; the 4-file `Workspace` (functional `PROBLEM/TOOLS` + scaffold `AGENTS/SOUL`); `ProblemSession` open/snapshot/restore **round-trips bit-identically** via the Phase-1 `WorkspaceSnapshotter` (XCUT-04); `SolutionPackageBuilder.build()` is a **pure deterministic assembly** (trust = highest passed layer; `confidence = base(trust) × (1 − fp_risk)` clamped) with **ZERO fields added** to the frozen contract.
- **SC3 — The closed loop (REASON-01, D-01..D-04, D-17c/d).** `ProposeEvaluateReviseLoop.run()` drives propose → verify → revise; injects only the **white-listed GT-free** `repairable_failures`; **dual-terminates** correctly (executable trust-2 PASS → VERIFIED; AIME weak-judge convergence → FAILED w/ `termination_reason="aime_converged"`; non-repairable → FAILED early; budget exhausted); emits every per-step lifecycle event through the `Orchestrator` in **§5.6 order**; records completions so **`replay_session()` re-feeds them byte-identically** without re-calling the model; meters `B` into `CostProgressRecord` per `budget_charge` (XCUT-05).
- **SC4 — Model seam + emit dispatcher + GT-free verifier kernel (REASON-02, LIFECYCLE-01, D-17).** The lazy-import `SessionLLM` (thinking OFF by default, D-19a) + static `ModelRouter` pin the one `Qwen3-4B-Instruct-2507`; importing `reasoning/` pulls **no torch/ray/vllm/openai at module top**. `emit()` interprets the static §5.7 map (`tool_result → ToolCalled|ToolFailed`; `verifier_result → VerifierPassed|VerifierFailed|ClaimVerified`) and dispatches §5.8 `Veto`/`Patch`/`Override` in registration order. The **verifier kernel is GT-free at the source** (`AnswerChecker` never reads gold; format-only trust-1) and the **WEAK layer is a `Qwen3-4B-Instruct-2507` LLM step-judge** whose `weak_step_feedback` reaches `repairable_failures` (D-17a/b/c) — **without ever being able to certify a solve or short-circuit a trust-bearing layer**.
- **SC5 — TRACK-01 first headline (XCUT-06 now ACTIVE, D-10/D-18).** The real `Qwen3-4B-Instruct-2507`-on-vLLM run records **one phase-03 row** `{phase, model_id, slice, B, solve_rate, pass@1_baseline, fp_rate, improvement_rate, date, trajectory_refs}` into the committed `HEADLINE.json`; **`fp_rate = 0`** (no genuine-correctness false positive); the statistical non-regression gate establishes the floor and passes; the D-18b `improvement_rate` (+ `by_judge`/`by_objective` breakdown) is recorded as advisory loop-works evidence.

**The 6 Cross-Cutting Gates (XCUT)**
- **XCUT-01** `git diff third_party/verl` is empty (verl untouched).
- **XCUT-02** No `import verl`/`from verl`; **no `torch`/`ray`/`vllm`/`openai` at `alphaapollo/reasoning/` module top** (lazy-import only); **no `verifiers → reasoning` import cycle**.
- **XCUT-03** §3 schemas + §5.7 lifecycle unchanged (the `tests/schema/` drift guard enforces this — **zero fields added** to any frozen model; the two FAILED meanings, the loop's session result, etc. all ride on in-process dataclasses, not the bus).
- **XCUT-04** Determinism / replay: `read_events()`/`replay_session()` are byte-identical, **never re-call the LLM, never mutate the recorded log**; `stamp_payload` GT-strip is order-stable.
- **XCUT-05** Budget honesty — `B` is metered into `CostProgressRecord` per `budget_charge` (the per-round token cap is real, ≤ 4 × 4k).
- **XCUT-06** **No headline-metric regression — FIRST ACTIVE.** The first tracked row establishes the floor; the gate is the **statistical** non-regression check (paired test / CI on Δsolve_rate, D-18a), **not** a strict point gate.

**Standard commands (each person runs these within their own area — experiments are shared, run them as needed)**

> **Environment:** run every command below inside the project's provisioned Python environment — the conda/venv that has the declared deps installed (`pytest`, `omegaconf`, `openai`, `fire`, …). The bare `python` below assumes that environment is **active** (`conda activate <your-alphaapollo-env>`); a stock interpreter without the deps will fail to even import `alphaapollo` (top-level `omegaconf`) or collect `tests/execution` (`fire`). See carryovers C-01/C-03 — those are environment-provisioning preconditions, not repo defects.

```bash
# Full GPU-free suite, run PER-DIRECTORY (the supported mode) — counts vary slightly by env
# (deps like openai/fire present ⇒ a few "skip-if-missing" cases run instead of skipping)
for d in tests/trajectory tests/session tests/reasoning tests/verifiers tests/schema; do python -m pytest "$d" -q; done
python -m pytest tests/schema -q                                                # XCUT-03 frozen-contract drift guard
git diff third_party/verl                                                       # XCUT-01: empty
grep -rnE '^[[:space:]]*(import|from)[[:space:]]+(torch|ray|vllm|openai)' alphaapollo/reasoning   # XCUT-02: nothing at module top
grep -rnE 'import alphaapollo\.reasoning|from alphaapollo\.reasoning' alphaapollo/verifiers        # XCUT-02: no verifiers→reasoning cycle
grep -rnE '\bgold\b|\bexpected\b' alphaapollo/reasoning alphaapollo/trajectory                     # GT-isolation: only at the eval GT oracle
ruff check alphaapollo/trajectory alphaapollo/session alphaapollo/reasoning alphaapollo/eval tests # lint gate
```
TRACK-01 real headline run (coordinated by Shiyang, run jointly with Group C; needs a GPU + the provisioned `alphaapollo` env + a served `Qwen3-4B-Instruct-2507`):
```bash
# Set these per host (the literal values below are EXAMPLES from one operator's box — adjust to yours):
export GPU=2                                              # an IDLE GPU id
export VLLM_BIN="$(command -v vllm)"                      # vllm from your active alphaapollo env
export PY="$(command -v python)"                          # python from your active alphaapollo env
export QWEN3_4B_SNAPSHOT=/path/to/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/<hash>   # your local snapshot

# 1) serve on the IDLE GPU — native `vllm serve` (sidesteps the D-19c Ray-path prometheus_fastapi_instrumentator×starlette 500)
CUDA_VISIBLE_DEVICES="$GPU" "$VLLM_BIN" serve \
  "$QWEN3_4B_SNAPSHOT" \
  --served-model-name Qwen/Qwen3-4B-Instruct-2507 --port 8001 --gpu-memory-utilization 0.85 --max-model-len 16384
# 2) run — bypass the host SOCKS proxy for localhost (httpx does NOT honour curl's bypass)
env -u ALL_PROXY -u HTTP_PROXY -u HTTPS_PROXY NO_PROXY=localhost,127.0.0.1 \
  ALPHAAPOLLO_VLLM_BASE_URL=http://localhost:8001/v1 ALPHAAPOLLO_HEADLINE_MODEL=Qwen/Qwen3-4B-Instruct-2507 \
  "$PY" -m pytest tests/reasoning/test_track01_real_gate.py -m real_model -x -q
# → appends the phase-03 row to alphaapollo/eval/HEADLINE.json (COMMIT it — the row is the XCUT-06 source of truth)
# (the gate SKIPS CLEANLY when the endpoint is unset/unhealthy, so the GPU-free CI stays green)
```

---

## How the work is split: flat, by Phase 2 module (tests travel with the module)

Groups own three **co-equal domains** (not a heavy/light split, and no group does the others' leftovers): **A owns the engine** (the propose-evaluate-revise loop + emit + the GT-free verifier-composition), **B owns the kernel + model seam + mechanics** (the D-17 executable verifier, the model-call seam that backs its step-judge, the session machinery + the integration backbone), **C owns the trust surface** (the guarantees that make the engine's output reproducible and honest — deterministic replay, the SolutionPackage assembly + GT-strip stamping, the north-star ledger + its statistical gate, the improvement signal, the end-to-end GT-isolation audit). **Every member owns one coherent subsystem (~2.5 module-equivalents) plus its tests** — there is no separate tester and no separate runner. The three run-heavy experiments are **group-shared**: each has a coordinator, but anyone can run it. Ownership **carries over from Phase 1** (graph/weak → Jiaxuan, executable → Jiang, snapshotter → Tian, fp_risk → Jinbo, truth-oracle rigor → Zongze, provenance/GT-isolation → Yiming, headline-run → Shiyang).

---

## Team overview

| Group | Sub-coordinator | Members | Module focus (each owns module **+ its tests**) | Shared experiment it coordinates |
|-------|-----------------|---------|--------------------------------------------------|----------------------------------|
| **A** | Chentao Cao | Tangyu Jiang · Jiaxuan Wang · Shiyang Liu | **The engine** — the propose-evaluate-revise loop + the emit dispatcher + the GT-free verifier-composition (graph/weak) (REASON-01, LIFECYCLE-01, D-17 graph/weak) | **TRACK-01 real headline run** *(joint with C)* |
| **B** | Xiao Feng | Tian Cheng · Jiang Liu · Xiangyu Lu | **The kernel + model seam + mechanics + the integration backbone** — the D-17 executable verifier (executable/base) + the model-call seam that backs its step-judge + the session machinery (program_graph / workspace / problem_session) + the cross-phase regression/contract-drift safety net (D-17a, REASON-02, SESSION-01..03, XCUT-01/02/03) | **X1** global regression gate |
| **C** | Xuan Li | Zongze Li · Yiming Zheng · Weikai Huang · Jinbo Hu · Ruiqiu Wang | **The trust surface** — replay, assembly + GT-strip stamping, the north-star ledger + statistical gate, the improvement signal, the GT-isolation audit (TRAJ-01/02, SESSION-04, TRACK-01, XCUT-04/06, D-15/16/18). | replay-determinism run (Zongze) · harness + stat-gate (Ruiqiu) · TRACK-01 GPU run (Weikai+Shiyang) |

**Lead coordinator: Zhanke Zhou** — coordinates across groups, consolidates each group's section into the final report, and makes the SC × XCUT exit-gate call.

> **Three co-equal domains, balanced at ~3 module-equivalents per person — not a heavy/light or busywork split.** **A owns the engine** (the loop that turns budget `B` into verified solves + the verifier-composition + the emit dispatcher), **B owns the kernel + model seam + mechanics + the cross-phase integration backbone** (the GT-free verifier, the model-call seam that backs its step-judge, the session machinery, and the regression/contract-drift safety net that keeps every prior phase green), **C owns the trust surface** — the guarantees that decide whether the engine's output is *reproducible and honest*. C has **five** because that trust surface is the most consequential review target of the whole phase: it is what **every later phase's headline number rests on**, and it decomposes into five genuinely independent, judgment-heavy checks — deterministic replay, the assembly + confidence math, the GT-strip enforcement + audit, the statistical north-star gate, and the improvement signal. (This mirrors Phase 1, where the 5-person Group C owned the FP=0-critical formal + dataset path.) Per-person review load is substantive and comparable across all eleven members — see the **balance table** below the group sections.

---

## Group A ｜ sub-coord: Chentao Cao — The engine: the loop + emit dispatcher + verifier-composition (graph/weak)

| Member | Owns (module **+ its tests**) | Findings to close |
|---|---|---|
| **Tangyu Jiang** | **`reasoning/loop.py` — the whole closed loop**: `ProposeEvaluateReviseLoop.run()` GT-free `repairable_failures` injection, **dual termination** (D-04/D-17c/d), `termination_reason` disambiguation (no frozen field, XCUT-03), `replay_session()`, budget metering (XCUT-05). Tests: `test_loop_revise.py`, `test_loop_lifecycle_order.py`, `test_loop_replay.py`, `test_loop_no_gt_leak.py`. *(The loop is the engine; he re-derived its verify-composition in Phase 1. He is the file-context reviewer when Jinbo/Zongze re-verify F1/F2.)* | **F3** |
| **Jiaxuan Wang** | **`verifiers/graph.py` + `verifiers/weak.py`** (D-17 edits to *his* Phase-1 files): graph routes `weak_step_feedback` into `repairable_failures` (D-17c); `weak.py` is now a `Qwen3-4B-Instruct-2507` LLM step-judge over an injected `JudgeClient` — never certifies, never short-circuits a trust-bearing layer (D-17b). Tests: `test_graph_ordering.py`, `test_weak.py`, `test_weak_judge.py`. *Continuity: graph.py / weak.py.* | **F4-cross** (graph signature) |
| **Shiyang Liu** | **`reasoning/orchestrator.py`** — the emit() dispatcher: §5.7 map → runtime `TrajectoryEvent` typing (`tool_result → ToolCalled\|ToolFailed`; `verifier_result → VerifierPassed\|VerifierFailed\|ClaimVerified`, TRAJ-02), §5.8 `Veto`/`Patch`/`Override` in registration order, the §5.6 `STEP_EVENT_ORDER` (LIFECYCLE-01). Tests: `test_orchestrator_emit.py`, `test_orchestrator_order.py`. *Coordinates the TRACK-01 headline run (he ran the Phase-1 eval_accuracy gate).* | **F4**, **F5** |

**Cross-review**: Jiaxuan ↔ Tangyu (the graph/weak verdicts ↔ the loop that drives them — each re-derives the verify→revise seam independently); **Jiaxuan's D-17 graph/weak (FP=0- & GT-isolation-critical) gets a second review from Chentao Cao**; Shiyang's emit + model-seam reviewed by Tangyu. **Shared experiment**: the TRACK-01 run is run jointly with Group C — anyone may serve + run it; Shiyang consolidates the row before Tangyu signs off the merge.

---

## Group B ｜ sub-coord: Xiao Feng — D-17 executable kernel + model seam + session mechanics + the integration backbone  *(Xiao Feng = sandbox / execution-kernel owner)*

| Member | Owns (module **+ its tests**) | Findings to close |
|---|---|---|
| **Jiang Liu** | **`verifiers/executable.py` + `verifiers/base.py`** (D-17): `AnswerChecker` now **GT-FREE / format-only** — never reads `gold`/`_parse_gold_answer`; format-valid PASS at trust **1 < SOLVE_TRUST_BAR=2** ⇒ AIME `is_solve` structurally impossible (D-17a); the `JudgeClient` seam mirrors his Phase-1 `Scorer` seam. **+ the model-call seam `reasoning/session_llm.py` + `reasoning/model_router.py`** — the lazy-import `SessionLLM` (thinking-off D-19a) + static `ModelRouter` → pinned `Qwen3-4B-Instruct-2507` (D-09) that backs both the loop's propose/revise **and**, via the `SessionLLMJudgeAdapter → JudgeClient`, his D-17 weak step-judge (REASON-02). Tests: `test_executable.py`, `test_weak_judge.py`, `test_session_llm.py`, `test_model_router.py`. *Continuity: executable.py + the Scorer→JudgeClient seam are his; also cross-reviews the trajectory `ArtifactStore` offload (his Phase-1 `artifact_store.py`).* | GT-isolation at the source verifier |
| **Tian Cheng** | **`session/problem_session.py` + `session/workspace.py`** — `ProblemSession` open/snapshot/restore round-tripping **bit-identically via his Phase-1 `WorkspaceSnapshotter`** (SESSION-01, XCUT-04) + the 4-file `Workspace` generator (PROBLEM/TOOLS/AGENTS/SOUL, SESSION-03/D-12). Tests: `test_problem_session.py`, `test_workspace.py`. *Continuity: the snapshotter path.* | **F3-cross** (session-mutation integrity) |
| **Xiangyu Lu** | **`session/program_graph.py`** — the `ProgramGraph` (`add_node`/`next`/`fork`) + the `BranchState` status state-machine over the frozen §3.3 contracts incl. the CHECKPOINTED-resume guard (SESSION-02, WR-01); tests `test_program_graph.py`. **+ owns the whole cross-phase integration & contract-drift backbone**: the **X1 global regression gate**, the per-directory full suite, the `tests/schema/` drift guard (XCUT-03), the reasoning module-top import guard + the `verifiers→reasoning` cycle check (XCUT-02), and `git diff third_party/verl` (XCUT-01) — the safety net that keeps every prior phase green. | **C-01**, **C-02**, **C-03** |

**Cross-review**: Jiang ↔ Tian (kernel ↔ session contracts); **Jiang's GT-free `executable.py` (FP=0- & GT-isolation-critical) gets a second review from Xiao Feng**; **Tian's `problem_session.py` snapshot integrity gets a second review from Xiao Feng**; **Xiangyu's `program_graph.py` BranchState guard + the integration/contract-drift backbone get a second review from Xiao Feng** (the safety net gates every later phase). **Shared experiment**: the regression gate is group-shared — anyone runs it before a merge; Xiangyu owns + consolidates it.

---

## Group C ｜ sub-coord: Xuan Li — The trust surface  *(Zongze · Weikai · Ruiqiu run the experiments — Jinbo does the detailed correctness analysis — Yiming covers the rest)*

| Member | Owns (module **+ its tests**) | Findings to close |
|---|---|---|
| **Zongze Li** | `trajectory/store.py` + the deterministic-replay guarantee, and **runs the replay-determinism + no-GT-leak experiment**: a 2nd `replay_session()` is byte-identical, never re-calls the LLM (D-05), never grows the recorded log (XCUT-04). Tests: `test_store_append.py`, `test_store_replay.py`, `test_loop_replay.py`. *Continuity: his Phase-1 truth-oracle rigor.* | **F2**, **C-02** |
| **Weikai Huang** | `eval/improvement.py` (the D-18b loop-works signal — pairwise judge seam + objective signals; advisory) + the operator-seam real gate `tests/reasoning/test_track01_real_gate.py`, and **runs the TRACK-01 real headline GPU run** (joint SC5 with Shiyang). Tests: `test_improvement_signal.py`. | **F6** |
| **Ruiqiu Wang** | `eval/headline.py` — the north-star ledger (statistical XCUT-06 gate D-18a + GT oracle `score_aime` D-16 + the `</think>`-robust AIME harness D-19b) + `HEADLINE.json`, and **runs the GPU-free fake-backed harness + the statistical-gate / `HEADLINE.json` byte-repro verification** (and co-runs the real headline). Tests: `test_headline_ledger.py`. *Continuity: his Phase-1 labeled-eval discipline.* | **F5** (GT oracle) |
| **Jinbo Hu** | the deep correctness analysis of the assembly + stamping path: `session/solution_builder.py` (trust = highest passed layer; `confidence = base(trust) × (1 − fp_risk)` clamped; zero fields added, SESSION-04), the `stamp_payload` D-07 stamping + D-15 GT-strip, the `_contamination_flags()` provenance (`ComponentSpec.contamination_policy` + `Artifact.contamination_flags`), **and the statistical XCUT-06 gate methodology** (is the paired McNemar / bootstrap CI on Δsolve_rate applied correctly, D-18a). He scrutinises correctness & methodology — he does not run. Tests: `test_solution_builder.py` + the stamp/contamination cases. *Continuity: his Phase-1 `fp_risk`.* | **F1** (contamination honesty) |
| **Yiming Zheng** | the codebase-spanning **GT-isolation audit** (`gold`/`expected` reaches **only** the eval GT oracle — never the loop / verifier / pairwise judge / trajectory payload, D-15/16/17a) **+** the module-contract & test-coverage review across Group C's subsystems (the store / ledger / improvement / assembly contracts) + the **`test_loop_no_gt_leak.py`** red-line + the replay / future-`export()` GT-free guarantee + the Group C sign-off glue. *Continuity: his Phase-1 provenance role.* | **GT-isolation sign-off** (load-bearing) |

**Cross-review**: **Ruiqiu ↔ Weikai** (the ledger ↔ the loop-works signal ↔ the real run feed the same row); **Zongze ↔ Yiming** (the replay run ↔ the no-GT-leak red-line); **Jinbo's correctness/methodology analysis is reviewed by Xuan Li** (the statistical gate gates the north-star number) and feeds back to the three runners. The two findings inside `loop.py` are re-verified by their invariant owners — **F1** by Jinbo (contamination honesty), **F2** by Zongze (replay) — with Tangyu (A) as the file-context reviewer. Any change touching `store.py` replay / `stamp_payload` / the statistical gate takes a **second review from Zongze** (replay), **Jinbo** (stamping/stats), or Xuan Li. **Shared experiments (Group C):** replay-determinism + no-GT-leak run → **Zongze**; the GPU-free harness + statistical-gate / byte-repro → **Ruiqiu**; the **TRACK-01 SC5 GPU run → Weikai + Shiyang (A)**.

**Cross-review**: **Zongze ↔ Yiming** (the recorded log ↔ its GT-strip stamping are one write→strip path); **Jinbo ↔ Yiming** (the contamination provenance ↔ the stamp that consumes it); **Ruiqiu ↔ Weikai** (the ledger ↔ the loop-works signal feed the same row). The two findings inside `loop.py` are re-verified by their invariant owners — **F1** by Jinbo (contamination provenance), **F2** by Zongze (replay) — with Tangyu (A) as the file-context reviewer. Any change touching `store.py` replay / `stamp_payload` / the statistical gate takes a **second review from Zongze** (replay) or **Yiming** (GT-strip), or Xuan Li. **Shared experiment**: the replay-determinism + no-GT-leak run is group-shared (Zongze consolidates); the **TRACK-01 SC5 run is run jointly by Weikai + Shiyang** on a real endpoint.

---

## Coverage & balance check

- **Each member owns a coherent piece + its tests:** A = the loop (Tangyu) / graph+weak (Jiaxuan) / emit dispatcher (Shiyang); B = executable+base+model seam (Jiang) / problem_session+workspace (Tian) / program_graph + the integration backbone (Xiangyu); **C is role-divided** — Zongze (replay run), Weikai (TRACK-01 GPU run), Ruiqiu (ledger harness + stat-gate run) **run the experiments**; Jinbo **analyses** (assembly + stamping + contamination + the stat-gate methodology); Yiming **covers the rest** (the GT-isolation audit + the module-contract & test-coverage review).
- **Continuity holds**: graph/weak→Jiaxuan, executable→Jiang, snapshotter→Tian, fp_risk→Jinbo, replay-rigor→Zongze, provenance/GT-isolation→Yiming, headline-run→Shiyang, data/labeling→Ruiqiu — each Phase-1 owner keeps their line.
- **Experiment runners**: B → global regression gate (Xiangyu); C → three runners — replay-determinism + no-GT-leak run (Zongze), the GPU-free harness + statistical-gate / byte-repro (Ruiqiu), the TRACK-01 GPU headline run (Weikai, joint with Shiyang/A). Jinbo analyses what they produce; Yiming covers the rest.
- **Three co-equal domains, every member at ~3 module-equivalents** — A owns the engine, B the kernel+mechanics+integration backbone, C the trust surface; each person owns a distinct, substantive subsystem (no one is doing fragments of someone else's module, and no one is left with a thin slice). See the balance table below.
- **The two load-bearing invariants are double-covered**: **GT-isolation** at the source verifier (B / Jiang), in the assembly + `stamp_payload` analysis (C / Jinbo), and in the end-to-end audit (C / Yiming); **FP=0 / replay-determinism** in the loop (A / Tangyu), in the trajectory + replay run (C / Zongze), and exercised once in the real run (Weikai×Shiyang).
- **SC1–SC5 fold into domains**: SC1 → trajectory + replay + stamp_payload (C); SC2 → session (B) + assembly (C); SC3 → the loop (A); SC4 → graph/weak + emit (A) + executable + model seam (B); SC5 → north-star ledger (C) × the real run (C+A). Zhanke rolls them up.

**Balance table (per-person ~module-equivalents — ~3 each; coherent subsystems, not fragments):**

| Group | Member | Owns (subsystem) | ~Load |
|---|---|---|---|
| A | Tangyu Jiang | `loop.py` — the whole propose-evaluate-revise engine + its 4 tests + F3 | ~3 |
| A | Jiaxuan Wang | the GT-free verifier-composition: graph.py + weak.py (D-17) + 3 tests + F4-cross | ~2.5 |
| A | Shiyang Liu | orchestrator.py (the emit dispatcher) + 2 tests + co-runs the GPU headline run + F4/F5 | ~2.5 |
| B | Jiang Liu | the D-17 GT-free executable verifier (executable.py + base.py) + the model-call seam (session_llm + model_router) + 4 tests + ArtifactStore cross-review | ~3 |
| B | Tian Cheng | the session machinery: problem_session.py + workspace.py + 2 tests + F3-cross | ~2.5 |
| B | Xiangyu Lu | program_graph.py (BranchState state-machine, WR-01) + **the whole integration/regression/contract-drift backbone (X1 + XCUT-01/02/03)** + C-01/C-02/C-03 | ~3 |
| C | Zongze Li | trajectory/store.py + the replay guarantee + 3 tests + **runs the replay-determinism + no-GT-leak experiment** + F2/C-02 | ~3 |
| C | Weikai Huang | eval/improvement.py + the operator-seam real gate + **runs the TRACK-01 GPU headline** (joint w/ Shiyang) + F6 | ~3 |
| C | Ruiqiu Wang | eval/headline.py (ledger + stat-gate + GT oracle + harness) + HEADLINE.json + **runs the GPU-free harness + stat-gate / byte-repro** + F5 | ~3 |
| C | Jinbo Hu | detailed correctness analysis: solution_builder.py + stamp_payload (stamping + GT-strip) + contamination provenance + the statistical-gate methodology + F1 | ~3 |
| C | Yiming Zheng | the codebase-spanning GT-isolation audit + the module-contract & test-coverage review across Group C + the no-GT-leak red-line | ~2.5 |

---

## Coordination layer

| Role | Person | Responsibilities |
|---|---|---|
| **Lead coordinator** | Zhanke Zhou | Coordinates across groups; **consolidates each group's section into the final Phase 2 test report**; makes the SC × XCUT exit-gate call; owns the joint SC5 sign-off (A×C) and the **first XCUT-06 floor** acceptance |
| Sub-coordinator A | Chentao Cao | Coordinates Group A; **signs off the loop (GT-isolation- & D-05-critical) + the D-17 graph/weak + the TRACK-01 headline run**; writes Group A's section |
| Sub-coordinator B | Xiao Feng | Coordinates Group B; **second review of the D-17 GT-free `executable.py` + the session-snapshot integrity + the regression-gate roll-up + the carryovers**; writes Group B's section |
| Sub-coordinator C | Xuan Li | Coordinates Group C; **signs off the trajectory replay-determinism + the `stamp_payload` GT-strip + the statistical XCUT-06 gate + the GT-isolation provenance**; writes Group C's section |

> **The final report is a coordination-layer deliverable** (the 5 SCs span all three groups): each sub-coordinator writes their group's section → Zhanke consolidates and decides.

---

## Review feedback & escalation (lightweight rules for this plan)

- **Severity prefixes** (prefix every comment): `[Blocker]` must fix before merge; `[Should]` fix or state a deliberate reason not to; `[Nit]` optional.
- **Author responses**: reply to every comment; accepted → "done + commit link"; not → reason + @ the reviewer; **do not self-resolve an open `[Blocker]`.**
- **Escalation path**: reviewer ↔ author can't agree → group sub-coordinator → still unresolved → Zhanke.
- **Hard rule — GT-isolation / FP=0-critical & frozen-contract changes**: any change to (a) `loop.py` termination / `repairable_failures` injection, (b) the `stamp_payload` GT-strip or any trajectory payload shape, (c) the D-17 verifier kernel (`executable.py`/`weak.py`/`graph.py`), (d) the statistical XCUT-06 gate / GT oracle, or (e) a §3 schema / §5.7 map, **must get an explicit second review** (the relevant sub-coordinator; for replay, also Zongze) and **must ship with a test that fails without the change**. A change that could **leak ground truth**, **let a wrong solution be marked a trust-2 verified solve**, or **make replay re-call the model / mutate the log** is treated as a `[Blocker]` by default.

---

## Workflow (serial project, parallel review)

1. **Primary review (parallel)**: each member does their independent pass over **their module + its tests**, and re-derives whether their assigned finding's failure mode is real.
2. **Re-verify findings (parallel)**: for F1–F6, reproduce the bug from first principles (e.g. revert the one-line fix locally and watch the regression test fail), then confirm the fix; **no finding is "closed" without its regression test demonstrated red→green.**
3. **In-group cross-review (parallel)**: cross-review pairs verify each other independently — derive the conclusion yourself before reading the primary's, then diff. Agreement → both sign off; disagreement → escalate.
4. **Shared experiments (as needed)**: the regression gate (B) and the replay-determinism + no-GT-leak run (C) are run by **anyone in the group** before their PRs merge; the **joint SC5 run** (A headline run × C trajectory/GT oracle/ledger) is done together once on a clean checkout → confirm the phase-03 row appends with **`fp_rate = 0`**, the statistical XCUT-06 gate is green, `improvement_rate` records, and a 2nd `replay_session()` is byte-identical without growing the log or re-calling the model.
5. **Consolidation**: each sub-coordinator merges their group's PRs, re-runs the full per-directory suite, writes their section → Zhanke consolidates.
6. **Gate**: all 5 SCs + 6 XCUTs green (XCUT-06 floor established), F1–F6 independently re-verified (red→green tests), the joint SC5 reproduced, every group's cross-review signed off → Phase 2 is marked done, and the project advances to **Phase 3 (GSD Phase 4) — `RunManager`: Scheduling, Budget, Checkpoint** (which *schedules* the branches this phase built).

---

## Appendix: findings & carryovers at a glance

**Findings — bugs surfaced during execution + the real headline run (all FIXED; independently re-verify red→green)**

*Correctness bugs the manual code review caught on this phase's own invariants:*
- **F1** *(CR-01)* **D-07 contamination propagation was dead code.** `loop.py` computed contamination flags as `list(getattr(spec, "constraints", []) and [] or [])`, which **always evaluates to `[]`** — so `contamination_flags` was permanently empty and `stamp_payload` could mark a VERIFIED-branch payload `training_eligibility=True` even from a contaminated spec. Fix: a `_contamination_flags()` helper reading the **real §3 provenance** (`ComponentSpec.contamination_policy` + workspace `Artifact.contamination_flags`); any flag forces `training_eligibility=False`. No new schema field. (`loop.py`; commit `f112e7c`) — **owner Jinbo Hu** (he owns the `_contamination_flags()` provenance source), GT-strip consumer cross-check **Yiming Zheng** (`stamp_payload`), file-context review **Tangyu Jiang** (`loop.py` primary). *Invisible because no test asserted `contamination_flags` non-empty.*
- **F2** *(CR-02)* **`replay_session` mutated the recorded log → broke D-05/XCUT-04.** The docstring promised a fresh store, but the implementation passed the **original** `store` to the new `Orchestrator`, so each replay **appended new events to the recorded JSONL**; a 2nd replay read 2× completions. Fix: layer a fresh throw-away `_ReplayTrajectoryStore` over the **read-only** `ArtifactStore` and report the original `trajectory_ref` so the rebuilt package stays byte-identical. (`loop.py`; `55f7f85`) — **owner Zongze Li** (trajectory replay), loop-side cross-check **Tangyu Jiang**. *Invisible because `replay_session` was never called twice in a test.*
- **F3** *(CR-03)* **`run()` mutated the caller's `ProblemSession` in place.** `session.solution_package = …` / `session.trajectory_ref = …` mutated the input object (the model is not `frozen`), so a snapshot taken before `run()` went stale and the replay path diverged. Fix: return a fresh `model_copy(update=…)` on the new `LoopResult.session` field (a dataclass, not a schema). (`loop.py`; `923211f`) — **owner Tangyu Jiang** (loop), session-integrity cross-check **Tian Cheng**.

*Operator-seam bugs the REAL headline run surfaced (all `# pragma: no cover`, so only the live path exercised them — fixed in `31eb0aa`):*
- **F4** **`build_loop` used a stale `VerifierGraph` signature.** The headline gate constructed `VerifierGraph(weak=…, answer_checker=…, scientific=…, meta=…)`, but D-17's `VerifierGraph.__init__` requires the full 6-layer contract (`executable=` + `formal=` are required keyword-only). The real run crashed at construction. Fix: wire all six layers (for AIME the executable/formal slots are never *reached* — Pattern-4 routing sends AIME to `answer_checker` — but they are required for API completeness, mirroring `eval_accuracy._build_production_graph`). — **owner Shiyang Liu** (headline run), graph cross-check **Jiaxuan Wang** (graph.py owner).
- **F5** **`fp_rate` conflated format-validity with a correctness claim.** The harness defaulted its "verified" signal to `final_round.format_valid`; post-D-17a the AIME `AnswerChecker` is **format-only**, so every well-formatted-but-wrong answer counted as a false positive → the real run reported `fp_rate = 0.4` and the `fp_rate ≤ 0` gate red-failed. Fix: feed the loop's **genuine correctness signal** (`termination_reason == "verified"`, never set for the format-only AIME line) so FP=0 enforces the **correctness** invariant — vacuous for the accuracy-only AIME line, binding on the executable line (D-16/D-17a). — **owner Shiyang Liu** (headline run), GT-oracle cross-check **Ruiqiu Wang** (headline.py owner).
- **F6** **`improvement_rate` could not deref across problems.** Each of the 30 problems got its own `mkdtemp` `ArtifactStore`, but only problem-1's store was passed to `improvement_rate`, which **derefs every round's `output_ref` unconditionally** (even objective-only) → `ValueError: No stored content for artifact hash …`. Fix: share **one** `ArtifactStore` across all problems (a per-problem trajectory JSONL is fine; the blob backend is shared) so any store derefs any ref. (`eval/improvement.py` is correct; the fix is operator-seam wiring in `test_track01_real_gate.py`.) — **owner Weikai Huang** (improvement.py + the real-gate test), eval cross-check **Ruiqiu Wang**.

*The first headline number this produced (joint SC5, 2026-06-20):* `Qwen/Qwen3-4B-Instruct-2507`, slice `aime2024`, `B=4x4096` → **`solve_rate = 0.367` (11/30), `pass@1_baseline = 0.30`, `fp_rate = 0.0`, `improvement_rate = 0.0`** over 22 revise rounds; recorded in `alphaapollo/eval/HEADLINE.json`; the statistical XCUT-06 gate establishes the floor. *(The earlier 2026-06-19 run on the larger `Qwen/Qwen3-8B` scored `solve_rate = 0.30` over 43 revise rounds; the harness was switched to the PHASES.md-sanctioned `Qwen3-4B` fallback, which re-establishes the floor — kept in git history.)*

> The 5 code-review **warnings** (WR-01 CHECKPOINTED transition guard `3b4d865`; WR-02/WR-04 single public `SOLVE_TRUST_BAR` `844a9dd`; WR-03 `_CONFIDENCE_BASE` out-of-table clamp `d5a5611`; WR-05 loud warn when `ALPHAAPOLLO_PAIRWISE_JUDGE_CMD` is set-but-unwired `1524017`) and 2 **info** items (IN-01 1-indexed judge step labels `8b80ed5`; IN-02 docstring fix `2003b79`) are also fixed — re-verify by spot-check, no red→green required. Each is owned by the module owner above (e.g. WR-01 → Tangyu/loop-status; WR-03/WR-04 → Jinbo/solution_builder + Jiaxuan/graph).

**Carryovers — standing items (tracked in `STATE.md` / surfaced this phase, not introduced by the loop)**
- **C-01** *(environment-provisioning precondition, not a repo defect)* `tests/execution/test_tool_registry.py` **fails to collect** — `ModuleNotFoundError: No module named 'fire'` via the Phase-1 `alphaapollo.core.tools.core` transitive import. Note `fire` is a **declared dependency** (`pyproject.toml`) imported by *production* modules (`alphaapollo/core/**`), so the missing-dep breaks production import, not just this test — the test is only the trip-wire. Satisfied by provisioning the env (`pip install fire`, or just use the provisioned `alphaapollo` env, which has it). Does **not** reproduce once the declared deps are installed. — **owner Xiangyu Lu**.
- **C-02** **Test-isolation pollution**: `tests/trajectory/test_store_append.py::test_import_is_gpu_docker_free` can see `openai` in `sys.modules` when run **after** a reasoning gate test in one combined process; it **passes per-directory** (the supported run mode). Harden the guard to assert the *module's own* imports rather than global `sys.modules` cleanliness. — **owner Zongze Li** (the trajectory test is his).
- **C-03** *(was Phase-1 C-01; environment-provisioning precondition, not a repo defect)* `tests/poc-scaffold/` fails to collect on a host where the active `verl` resolves to an **external install** (e.g. some operators have a `WorldLoop/verl` on `PYTHONPATH`) instead of the repo submodule (which is untouched — `git diff third_party/verl` empty). In a correctly provisioned env `verl` already resolves to `third_party/verl/verl` and the scaffold collects/passes. Phase 2 has zero verl coupling so it is not blocked, but each host **must ensure `verl` resolves to the submodule before any later phase relies on the verl parity gates**. — **owner Xiangyu Lu**.
- **C-04** *(operator precondition, recorded — not a code task)* the **D-19c** vLLM-HTTP-500 (`prometheus_fastapi_instrumentator × starlette`) only affects the **Ray-Serve** path (`ray_serve_llm.py`, `log_engine_metrics=True`); **native `vllm serve` sidesteps it entirely**, which is the supported way to serve the TRACK-01 endpoint. The host SOCKS proxy must be bypassed for `localhost` (`NO_PROXY=localhost,127.0.0.1`). — recorded by the coordination layer for whoever runs SC5.
