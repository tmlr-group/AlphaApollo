# AlphaApollo v3 — Implementation Phases & Test Cases

> **Status**: Draft v0.2 · 2026-06-08 · Companion to `HLD.md` (Draft v0.2)
> **Purpose**: An agent-executable breakdown for auto-implementing the v3 codebase. Each phase has a goal, the modules it builds, dependencies, an exit gate, text-only **unit/integration test cases**, a **real-model evaluation** (e.g. Qwen + AIME) with explicit settings + metrics, and an **estimated duration**. Section references (`§`) point into `HLD.md`.
> **Audience**: implementation agents (build phase by phase) + module owners (review against the exit gate).

---

## North-Star Objective (read first)

> **Maximize verified solves under a fixed compute budget.** Given a fixed compute budget `B`, solve as many user problems *correctly* (verifier-confirmed) as possible. `B` is a hard constraint; verified solve count/rate is the objective. We do **not** minimize cost or maximize "progress per dollar" — we maximize correct solutions at a fixed budget.

- **Headline metric**: **verified solve rate @ B** = fraction of problems reaching target trust within budget `B`.
- **Reporting view**: the **solves-vs-budget curve** (verified solve rate as `B` grows). A better system dominates the baseline's curve.
- **Target trust per domain**: math = answer-match (trust 2); Lean/formal = compiler-verified (trust 3); code/terminal = hidden-tests pass (trust 2).

---

## How to Use This Plan

- **Order is a dependency order, not a calendar.** A phase may start once the phases it depends on pass their exit gate.
- **Each phase ends at a gate.** Do not advance until every test bullet AND the real-model evaluation target are green.
- **Phases 0–5 are the MVP (HLD P0).** Phases 6–8 are HLD P1. Phase 9 is HLD P2 (interface-only).
- **`§3` data contracts and the `§5.6–5.7` lifecycle are frozen buses.** Changing them requires review (see Cross-Cutting Gates).
- **Track performance across phases** in the Performance Tracking Ledger (bottom). The same standard slice is re-measured each phase so improvement from RunManager / verifiers / memory / skills is visible.

---

## Standard Real-Model Evaluation Harness

A single fixed harness reused by every phase's "real-model evaluation" so numbers are comparable across phases.

- **Models under test (held FIXED across all phases — we vary the harness, not the model, so solve-rate deltas attribute to AlphaApollo)**:
  - **Primary headline model (Phases 2–7, the tracked number)**: **`Qwen/Qwen3-8B`** — current-generation small reasoner with a thinking mode (enable thinking for math/Lean); serves on a single GPU. If `Qwen3.5` is not yet on Hugging Face when you start, pin the latest **`Qwen/Qwen3-8B`** and keep it fixed for the whole track.
  - **Second family / cross-model robustness (Phase 4 MVP slice + Phase 8)**: **`google/gemma-3-12b-it`** — re-run the MVP slice on a different model family to confirm solve-rate-@-budget gains come from the harness, not from overfitting to Qwen.
  - **Scale-up (Phase 8 benchmark-grade)**: **`Qwen/Qwen3.5-32B`** (or `Qwen/Qwen3-32B`, or MoE `Qwen/Qwen3-30B-A3B`) and **`google/gemma-3-27b-it`**; an optional dedicated reasoning checkpoint for HLE / FrontierMath / ArXivLean.
  - **GPU-free smoke (CI plumbing only, never the headline)**: any hosted API via `core/generation/api_generation.py` — used to test wiring, not to record solve rates.
  - **Reasoning-budget fairness**: for thinking models the fixed budget `B` counts thinking tokens too, so the budget constraint stays comparable across models and modes.
  - **Version note (Jan-2026 knowledge cutoff)**: the ids above reflect Qwen3/Qwen3.5 and Gemma 3 naming at time of writing. The implementing agent should pin the **latest available checkpoint** of each family on Hugging Face, hold it FIXED across phases, and record the exact id in every ledger row — we vary the harness, not the model.
- **Serving**: `python alphaapollo/utils/ray_serve_llm.py --model_path Qwen/Qwen3-8B --gpus "0" --port 8000` (vLLM; enable Qwen3 thinking mode for math/Lean). The exact model id is logged in every ledger row.
- **Standard datasets (by domain)**:
  - Math: **AIME 2024** (30) as the primary tracked slice; **MATH-500** for larger-N runs.
  - Formal (Lean): **miniF2F** test split.
  - Code/terminal: **Terminal-Bench** / **PinchBench** (already integrated) + a **SWE-bench Verified** mini-slice.
- **Fixed compute budget `B`** (the constraint, held identical across all compared conditions): default **`B` = up to 8 branches × 4k generated tokens + ≤ 8 tool/verifier calls per problem**. Report at this `B`; for curves, also sweep `B ∈ {1×, 2×, 4×, 8×}` branches.
- **Sampling**: temperature 0.7, top-p 0.95 for branch diversity; the single-shot baseline uses temperature 0.0 (greedy) or best-of-N at the same `B`.
- **Baseline for comparison**: naive **best-of-N at the same budget `B`** (sample N, pick by the same verifier), with no scheduling/revise.
- **Metrics** (every real-model eval reports all of these):
  1. **verified solve rate @ B** (headline)
  2. pass@1 (greedy single-shot) and best-of-N@B (baseline)
  3. trust-level distribution of produced packages
  4. mean budget consumed per solved problem
  5. **verifier false-positive rate** (package marked solved but actually wrong — checked against gold)
- **Determinism**: fixed seeds; two identical runs must agree within a stated tolerance.

> Early infra phases (0, 1, 5, 9) cannot move the headline solve rate by themselves; their "real-model evaluation" is a real-data correctness/regression check on the same harness, and the headline number is first established at **Phase 2** and must be **non-decreasing** thereafter **within statistical tolerance** (no statistically significant regression — paired test / CI, not a strict point gate; a per-instance feedback-driven improvement rate is the primary early-phase evidence — see Phase-3 D-18).

---

## Cross-Cutting Gates (run on EVERY phase)

Standing regression suite from Phase 0 onward:

- **verl untouched**: `git diff third_party/verl` empty; `tests/poc-scaffold/` (GPU-free verl-0.9 gate) passes; `tests/trainer/` parity passes.
- **Public-API boundary**: no module imports verl internals beyond the public surface; `drift_check.py` reports no new drift.
- **Contract stability**: §3 schemas and §5.7 lifecycle names/order/payloads unchanged unless a review approved the diff.
- **Determinism / replay**: any completed run replays from its `TrajectoryStore` events and reproduces the same final trust and `SolutionPackage`.
- **Budget honesty**: every run records a populated `CostProgressRecord`; reported `B` consumption matches actual model/tool usage (no untracked spend).
- **Lifecycle conformance**: emitted events match the §5.6 order; the documented subset emits the correct `TrajectoryEvent` (§5.7).
- **No headline regression**: the standard-slice **verified solve rate @ B** is ≥ the previous phase's recorded value (within tolerance) unless a regression is explicitly accepted.

---

# Phase 0 — Contracts & Scaffolding  ·  *est. 3–5 days*

**Goal**: Implement all §3 data contracts as Pydantic models with JSON-Schema export, plus the lifecycle event registry skeleton (§5.7–5.8). Defines the cross-module buses before any logic exists.

**Builds**: `alphaapollo/schema/` (all §3 models + derived `*Spec`s); lifecycle event-name enum + hook-registry skeleton.

**Depends on**: nothing.

**Unit / integration test cases**:
- *Contract round-trip*: every model serializes → deserializes with no field loss or type drift.
- *Schema export*: a JSON Schema is produced for every model; required vs optional fields match §3.
- *Enum completeness*: `TrajectoryEvent.type` has exactly the 16 documented types; trust constrained to 0–4; lifecycle enum contains every §5.7 event.
- *Validation*: out-of-range `trust_level` rejected; `verdict` outside `{pass, fail, inconclusive}` rejected; a `Budget` with negative caps rejected.
- *Budget arithmetic*: per-step `CostProgressRecord` deltas sum to the session total; `budget_consumed_fraction` derivable; `B` exhaustion detectable.
- *Hook registry*: handlers register against an event name and list back in registration order; unknown event name rejected.
- *No circular imports*: `import alphaapollo.schema` clean from an empty sibling package.

**Real-model evaluation** (real data, no model inference):
- *Setting*: ingest the **30 real AIME 2024** problems + **10 real miniF2F** items into `ProblemSpec`/`ProblemSession`, each with the standard `B` attached.
- *Metric*: 100% parse + round-trip success; `B` and `success_criteria` fields populated for every item.

**Exit gate**: all schema tests pass; ingestion smoke 100%; cross-cutting gates green.

---

# Phase 1 — Execution & Verification Kernel  ·  *est. 2–3 weeks*

**Goal**: Stand up sandboxes/tools/artifacts and a working layered `VerifierGraph` returning correct trust levels — the "truth oracle". Highest-leverage kernel.

**Builds**: `execution/` (`SandboxManager` over `research/sandbox`, `ToolRegistry` over `core/tools`, `ArtifactStore`, `WorkspaceSnapshotter`); `verifiers/` (`VerifierGraph`, `ExecutableVerifier` trust 2, `FormalVerifier` Lean/SMT trust 3, `WeakVerifier` trust 1 via `reward_model/scalar_rm.py`).

**Depends on**: Phase 0.

**Unit / integration test cases**:
- *Sandbox lifecycle*: acquire → exec → release returns a `ToolCallRecord` with correct exit code + `fs_diff`; two sandboxes are isolated.
- *Lean verifier*: known-good proof → `pass` trust 3; known-bad → `fail`; broken syntax → `fail` (no crash).
- *Executable verifier*: passing pytest suite → `pass` trust 2; failing test → `fail` with the failing case in `details`.
- *Weak verifier*: scalar-RM judge returns score + trust-1 verdict; never raises on malformed text.
- *Layer ordering*: runs weak → executable → scientific → formal → meta; an early non-repairable fail does NOT trigger expensive layers.
- *Trust assignment*: passing executable but failing formal → trust 2; passing formal → trust 3; result trust = highest passed layer.
- *Composition config*: AND / OR / weighted modes produce the documented aggregate on a fixture.
- *Witness + risk*: a pass writes a witness artifact (retrievable, stable hash) and sets `false_positive_risk`.
- *Lifecycle*: `verify_start → before_verifier(per layer) → verifier_result → verify_end`; `verifier_result` emits `VerifierPassed/Failed/ClaimVerified`.

**Real-model evaluation** (verifier accuracy on real labeled data):
- *Setting*: run `FormalVerifier` on **miniF2F gold proofs** (must pass) and corrupted copies (must fail); run `ExecutableVerifier` on **HumanEval/MBPP reference solutions** (pass) and known-wrong solutions (fail). Optionally have **Qwen3-8B** generate 10 AIME candidate answers to confirm answer-extraction + weak-verifier behavior.
- *Metrics*: verifier **true-positive rate ≥ 99%** on gold, **false-positive rate = 0** on corrupted/wrong (formal/executable layers must not pass a wrong solution); weak-verifier precision/recall reported on the labeled set.

**Exit gate**: integration test verifies a Lean proof and a pytest suite at correct trust with stored witnesses; verifier FP rate = 0 on the formal/executable labeled set; cross-cutting gates green.

---

# Phase 2 — Session Loop (Propose-Evaluate-Revise) + Trajectory  ·  *est. 2–3 weeks*

**Goal**: Implement the closed loop that IS AlphaApollo — `ProblemSession` drives `ProgramGraph` branches through propose → `VerifierGraph` → revise, records typed `TrajectoryEvent`s, assembles a `SolutionPackage`. **Establishes the first tracked solve-rate number.**

**Builds**: `session/` (`ProblemSession`, `ProgramGraph`, `BranchState`, `Workspace`, `SolutionPackageBuilder`); `reasoning/` (`ProposeEvaluateReviseLoop`, minimal `Orchestrator`); `trajectory/` (`TrajectoryStore`); basic static `ModelRouter`.

**Depends on**: Phase 1.

**Unit / integration test cases**:
- *Single step*: propose → verify yields candidate + trust; on `fail`, revise generates a verifier-informed repair; re-verification can raise trust.
- *Termination*: stops on target trust reached; also stops when the per-problem budget `B` is consumed.
- *Branch mechanics*: `fork` carries `parent_id` + copied state; `snapshot`/`restore` round-trips a `BranchState`; status follows `active → verified | failed | pruned`.
- *Trajectory ordering*: events appended in causal order; replay reproduces the same final trust + `SolutionPackage`.
- *Trajectory typing*: tool calls emit `ToolCalled/ToolFailed`; forks emit `BranchForked`; each event carries `contamination_flags` + `training_eligibility`.
- *Lifecycle conformance*: per-step sequence matches §5.6 (`branch_before_step → propose_* → verify_* → revise_* → budget_charge → branch_step_end`).
- *SolutionPackage*: `trust_level` = highest passed layer; `confidence` derived from trust + meta; `reproducibility_instructions` + `trajectory_summary` present.

**Real-model evaluation** (FIRST tracked solve rate):
- *Setting*: **Qwen3-8B + AIME 2024 (30 problems)**, single-branch revise loop, budget `B` = ≤ 4 revise rounds × 4k tokens, temp 0.7. Baseline: greedy pass@1 and best-of-4@same-B.
- *Metrics*: **verified solve rate @ B** (headline, recorded in ledger), pass@1, false-positive rate.
- *Target*: revise-against-verifier solve rate **> greedy pass@1** at equal `B`; FP rate ≈ 0 (math answer-match).

**Exit gate**: end-to-end on Python+pytest AND the AIME real-model eval pass; headline solve rate recorded in the ledger; cross-cutting gates green.

---

# Phase 3 — RunManager: Scheduling, Budget, Checkpoint  ·  *est. 2–3 weeks*

**Goal**: Add the optimization brain — allocate the fixed budget `B` across *branches* to maximize expected verified solves; prune/promote; checkpoint/rollback. This is where the north-star objective is actually won.

**Builds**: `runmanager/` (`ScientificRunManager`, `BranchScheduler`, `BudgetAllocator`, heuristic `ProgressEstimator`, `SessionCheckpointManager`, basic `CacheManager`/`LocalityOptimizer`).

**Depends on**: Phase 2.

**Unit / integration test cases**:
- *Allocation order*: given branches with known expected marginal solve probability, the scheduler spends the next budget unit on the highest one.
- *Pruning / promotion*: a stale, low-value branch is pruned (`BranchPruned`); a high-trust branch is promoted.
- *Budget as constraint*: per-step charges accumulate to the exact total; `B` is never exceeded; `budget_exhausted` ends the run with `run_end.reason = "budget"`.
- *Adaptive allocation*: on an easy fixture, fewer branches are spawned for the same solves; on a hard fixture, `B` is respected and the run ends `budget`/`low_marginal_value`.
- *Progress estimator*: a branch with rising verifier trust scores higher continuation value than a stalled one.
- *Checkpoint / rollback*: checkpoint mid-run, roll back → exact session+branch+workspace state restored; resume reaches the same outcome.
- *Lifecycle*: `schedule_tick → branch_fork/prune/promote → session_checkpoint → budget_threshold/exhausted`; a `budget_threshold` veto halts the run.

**Real-model evaluation** (KEY cross-phase improvement test):
- *Setting*: **Qwen3-8B + AIME 2024 (30)** at the **same fixed `B` as Phase 2**, now with multi-branch RunManager allocation. Also sweep `B ∈ {1×,2×,4×,8×}` for the curve.
- *Metrics*: **verified solve rate @ B** vs Phase 2; solves-vs-budget curve vs best-of-N@B baseline.
- *Target*: solve rate @ B **≥ Phase 2** and **≥ best-of-N@B** (adaptive allocation beats single-branch and blind best-of-N at equal budget). Recorded in ledger.

**Exit gate**: multi-branch run terminates by `verified`/`budget`, emits a populated `CostProgressRecord`; checkpoint/rollback determinism passes; AIME solve rate ≥ Phase 2 and ≥ baseline; cross-cutting gates green.

---

# Phase 4 — Evaluation Runtime, Benchmark Adapters, Reporting  ·  *est. 2 weeks*

**Goal**: Frozen, no-memory evaluation over 2–3 adapters producing the `verified-solve-rate @ fixed-budget` report that proves the MVP claim. Wires in the minimal contamination switch.

**Builds**: `eval/` (`EvaluationRuntime` frozen/fixed-budget/no-memory/hidden-tests, 2–3 `BenchmarkAdapter`s, `ValidityChecklist`); minimal `ContaminationPolicyEngine`; minimal `registries/`.

**Depends on**: Phase 3.

**Unit / integration test cases**:
- *Adapter load*: each adapter loads tasks and exposes hidden tests NOT visible to the solver; success criteria are checkable by the runtime.
- *Validity checklist*: flags an adapter that leaks the hidden test or answer into the prompt.
- *Frozen eval*: runs with fixed `B` and frozen config; per task records verdict + trust + cost.
- *Contamination / no-memory zone*: during eval, `memory_retrieve` is denied; a deliberately seeded answer is NOT retrievable (positive control fails to leak).
- *Reporting*: aggregates **verified solve rate @ B** and the solves-vs-budget curve from per-task `CostProgressRecord`s; baseline harness runnable at the same `B`.
- *Reproducibility*: same seed → same per-task verdicts, within-tolerance cost.

**Real-model evaluation** (MVP proof):
- *Setting*: **Qwen3-8B across AIME 2024 (math), miniF2F slice (Lean), Terminal-Bench slice (code)**, frozen/no-memory, fixed `B`. Baseline: best-of-N@B. **Cross-family check**: re-run the same slice with **`google/gemma-3-12b-it`** — the harness must beat its own best-of-N@B baseline on Gemma too (gains are not Qwen-specific).
- *Metrics*: per-benchmark **verified solve rate @ B**; FP rate (must stay ~0 for formal/executable); curve vs baseline.
- *Target*: solve rate @ B ≥ baseline on all three; Lean packages reach trust 3.

**Exit gate (MVP acceptance — HLD §9 Phase 0)**:
- One Lean, one Python, one terminal task each produce an end-to-end `SolutionPackage` (trust ≥ 2; formal = 3).
- The 3-benchmark report shows verified solve rate @ B ≥ the baseline harness at the same `B`.
- Cross-cutting gates green (incl. poc-scaffold + trainer parity).

---

# Phase 5 — Interfaces & Training Export (MVP completion)  ·  *est. 1–2 weeks*

**Goal**: Minimal Terminal UI + Trajectory Inspector, and the `TrajectoryStore → trainer` RL/SFT export interface. Completes the usable P0 loop (run → inspect → export).

**Builds**: `ui/` (minimal Terminal UI, minimal Trajectory Inspector); `trajectory/` `export()` to RL/SFT formats for `trainer/main_ppo` / `main_sft`.

**Depends on**: Phase 4.

**Unit / integration test cases**:
- *Terminal UI*: launching a `ProblemSession` from CLI streams lifecycle events and renders the branch tree with per-branch trust; the final `SolutionPackage` is displayed.
- *Inspector*: loading a trajectory renders the typed-event timeline + fork/prune/promote; `HumanIntervened` and `VerifierFailed` are visible.
- *Export schema*: `export()` emits one SFT and one RL sample accepted by the trainer dataset loaders (GPU-free).
- *Round-trip*: an exported sample loads under `ppo_trainer_smoke.yaml` without error.

**Real-model evaluation** (regression, not improvement):
- *Setting*: re-run the **Phase 4 standard slice** (Qwen3-8B, 3 benchmarks, fixed `B`) through the UI-driven path.
- *Metrics*: **verified solve rate @ B within noise of Phase 4** (UI/export must not change solving); one exported AIME trajectory consumed by trainer smoke.

**Exit gate**: a user can run a task from the terminal, watch it solve, inspect the trajectory, export a training sample consumed by trainer smoke; solve rate unchanged vs Phase 4; cross-cutting gates green. **MVP (HLD P0) complete.**

---

# Phase 6 — Memory, Provenance, Contamination (full) · HLD P1  ·  *est. 2–3 weeks*

**Goal**: Provenance-aware memory + retrievers + full contamination engine — reuse knowledge without leaking benchmark answers.

**Builds**: `memory/` (`ScientificMemory`, `Trajectory/Skill/ArtifactRetriever`, `ProvenanceGraph`, full `ContaminationPolicyEngine`).

**Depends on**: Phase 5.

**Unit / integration test cases**:
- *Provenance*: every entry records source, trust, contamination flags; any retrieved item traces back to origin.
- *Retrieval*: a query returns ranked items with provenance; retrieval cost is recorded.
- *Contamination zones*: no-memory zones + benchmark isolation block disallowed sources; a seeded benchmark answer is retrievable in train mode, blocked in eval mode.
- *Lifecycle*: `memory_retrieve` / `memory_write` fire, are logged to provenance; `memory_retrieve` emits `EvidenceAdded`.
- *Provenance-aware replay*: a memory-using run is still deterministically replayable (retrieved items pinned by ref).

**Real-model evaluation** (memory should help, eval must not leak):
- *Setting*: **Qwen3-8B**, solve **AIME 2024** with memory enabled, then a related set (**AIME 2025** or MATH-500 subset) at fixed `B`; separately run the frozen no-memory eval of Phase 4.
- *Metrics*: **verified solve rate @ B on the second set with vs without memory** (expect improvement); Phase-4 eval-mode solve rate **unchanged** and leak control still 0.
- *Target*: memory raises solve rate @ B on the related set; no eval-mode leakage.

**Exit gate**: memory improves the related-set solve rate while eval-mode contamination stays blocked; cross-cutting gates green.

---

# Phase 7 — Skills + Trajectory Distiller + Skill Extractor · HLD P1  ·  *est. 2–3 weeks*

**Goal**: A reusable skill system + distillation that turns trajectories into training/skill data — the foundation of self-evolution.

**Builds**: `skills/` (`Skill` registry + `SkillOpt`); `trajectory/` (`TrajectoryDistiller`, `SkillExtractor`).

**Depends on**: Phase 6.

**Unit / integration test cases**:
- *Extraction*: `SkillExtractor` turns successful traces into `Skill` objects with preconditions, procedure, attached verifier.
- *Application*: invoking a skill emits `SkillApplied`; a skill with unmet preconditions is not applied.
- *Composition / versioning*: two skills compose; a new version is gated by a promotion test and can be retired.
- *Distillation*: `TrajectoryDistiller` produces clean SFT, RM, and branch-comparison data; failed-but-informative traces retained + labeled.
- *Quality filter*: contaminated / non-eligible trajectories are excluded from distilled datasets.

**Real-model evaluation** (skills should help on held-out):
- *Setting*: **Qwen3-8B**, extract skills from a **MATH training slice**, evaluate on **MATH-500 held-out** (and AIME 2024) at fixed `B`, skills on vs off.
- *Metrics*: **verified solve rate @ B with vs without skills** on held-out; mean budget per solve.
- *Target*: skills raise solve rate @ B or lower budget-per-solve on held-out (no contamination from the training slice).

**Exit gate**: an extracted skill measurably improves held-out solve rate @ B or budget-per-solve; distilled datasets pass schema + eligibility checks; cross-cutting gates green.

---

# Phase 8 — Verification Depth, Benchmark-Grade Integration, Steering · HLD P1  ·  *est. 4–6 weeks*

**Goal**: Deepen verification, integrate headline benchmarks, add learned routing + human steering — reach benchmark-grade reproducible results.

**Builds**: `verifiers/` (`ScientificVerifier`, `MetaVerifier`); `runmanager/` learned `ModelRouter`; `eval/` (`BenchmarkLab`, full HLE/FrontierMath/ArXivLean/Terminal-Bench adapters, `AlphaDianaIntegration`); `ui/` `Human Steering UI`.

**Depends on**: Phase 7.

**Unit / integration test cases**:
- *Scientific verifier*: dimensional / numeric-simulation / statistical checks each catch a seeded-wrong fixture and pass a correct one.
- *Meta verifier*: consistency / provenance / contamination checks raise trust toward 4 where warranted and flag inconsistent claim sets.
- *Learned router*: on a replay of recorded runs, the learned `ModelRouter` reaches equal-or-higher verified solves at the same `B` than the static router.
- *Benchmark-grade*: each full adapter yields reproducible scores across two identical runs.
- *Human steering*: an expert intervention emits `HumanIntervened` with provenance; the run stays replayable; `steer_request` can be vetoed.
- *AlphaDiana*: AlphaApollo runs as one candidate agent inside AlphaDiana and returns a scored result.

**Real-model evaluation** (benchmark-grade, multi-model):
- *Setting*: **Qwen3-8B, Qwen3.5-32B, and `google/gemma-3-27b-it`** across **HLE / FrontierMath / ArXivLean / Terminal-Bench** subsets at fixed `B` (and the curve).
- *Metrics*: per-benchmark **verified solve rate @ B**, reproducibility delta across two runs, **FP rate** (meta/scientific verifiers should reduce it vs Phase 4).
- *Target*: reproducible solve rate @ B on each benchmark subset; FP rate ≤ Phase 4; the 32B model ≥ the 8B at equal `B`; gains hold across both the Qwen and Gemma families.

**Exit gate**: reproducible benchmark-grade solve rate @ B on the selected subsets; FP rate reduced; skill/prompt-optimization loop usable; cross-cutting gates green. **HLD P1 complete.**

---

# Phase 9 — Scientific Discovery & Distributed Runtime (interface-only) · HLD P2  ·  *est. 1–2 weeks*

**Goal**: Reserve the long-term surface without implementing it — scientific object model, independent replication, distributed scheduling as contracts/stubs honoring the lifecycle.

**Builds (interface/stub only)**: `HypothesisManager`/`ClaimGraph`, `ReplicationManager` (trust 4), distributed `RunManager` (`SandboxScheduler`/`ResourceRouter`), `ProblemEnvironmentBuilder`, domain validators.

**Depends on**: Phase 8.

**Unit / integration test cases**:
- *Contract parity*: every stub honors its `*Spec` schema and §5 lifecycle order; a no-op stub does not break an existing run.
- *Distributed parity*: the distributed `RunManager` interface produces identical results to local on a single-node fixture (same schedule, same outcome).
- *Replication path*: `ReplicationManager` independently reproduces a solved fixture and returns a trust-4 verdict (or `inconclusive`) without sharing the original branch state.
- *Guardrail*: autonomous model training stays disabled; enabling a P2 stub does not change P0/P1 results.

**Real-model evaluation** (parity, no new training):
- *Setting*: re-run the **Phase 8 standard slice** through the distributed `RunManager` interface on a single node.
- *Metrics*: **verified solve rate @ B identical to Phase 8** (within tolerance); replication verdict produced for ≥ 1 solved fixture.

**Exit gate**: interface/contract tests pass; all P0/P1 acceptance tests + the Phase-8 solve rate unchanged; cross-cutting gates green.

---

## Performance Tracking Ledger

Fill one row as each phase's real-model evaluation passes. Same standard slice ⇒ numbers are comparable; the headline column must be **non-decreasing** from Phase 2 on **within statistical tolerance** (no significant regression; report a CI on the delta + an `improvement_rate` alongside — Phase-3 D-18). (Values below are placeholders to be filled by the implementing agent.)

| Phase | Model | Benchmark slice | Budget `B` | Verified solve rate @ B | Baseline (pass@1 / best-of-N@B) | FP rate | Notes |
|---|---|---|---|---|---|---|---|
| 0 | — (data only) | AIME24+miniF2F ingest | — | n/a (ingest 100%) | — | — | contracts only |
| 1 | Qwen3-8B (opt.) | miniF2F gold / HumanEval | — | n/a (verifier TP≥99%, FP=0) | — | 0 | verifier accuracy |
| 2 | Qwen3-8B | AIME 2024 (30) | 4 rounds×4k | ____ | ____ (pass@1) | ____ | first tracked number |
| 3 | Qwen3-8B | AIME 2024 (30) | same as P2 | ____ (≥ P2) | ____ (best-of-N@B) | ____ | scheduler must beat single-branch + best-of-N |
| 4 | Qwen3-8B (+ Gemma-3-12B) | AIME + miniF2F + Terminal-Bench | fixed `B` | ____ (≥ baseline) | ____ | ____ | **MVP proof** + cross-family check |
| 5 | Qwen3-8B | = Phase 4 slice | fixed `B` | ____ (≈ P4) | ____ | ____ | regression only |
| 6 | Qwen3-8B | AIME24 → AIME25/MATH-500 | fixed `B` | ____ (mem on > off) | ____ | ____ | memory helps; eval no-leak |
| 7 | Qwen3-8B | MATH-500 held-out | fixed `B` | ____ (skills on > off) | ____ | ____ | skills help held-out |
| 8 | Qwen3-8B/32B + Gemma-3-27B | HLE/FrontierMath/ArXivLean/Terminal-Bench | fixed `B` + curve | ____ | ____ | ____ (≤ P4) | benchmark-grade, reproducible |
| 9 | Qwen3-8B/32B | = Phase 8 slice | fixed `B` | ____ (= P8) | ____ | ____ | distributed parity |

---

## Phase Dependency & Duration Summary

```
P0 (MVP, ~10–14 wks):  0 Contracts(3–5d) ─▶ 1 Exec+Verify(2–3w) ─▶ 2 Session loop(2–3w)
                       ─▶ 3 RunManager(2–3w) ─▶ 4 Eval+Report(2w) ─▶ 5 UI+Export(1–2w)
P1 (~10–14 wks):       6 Memory(2–3w) ─▶ 7 Skills+Distill(2–3w) ─▶ 8 Depth+Benchmarks(4–6w)
P2 (~1–2 wks):         9 Discovery+Distributed(interface-only)
```

- **MVP proof-point** lands at the **Phase 4** exit gate (verified solve rate @ B ≥ baseline); **Phase 5** completes the usable loop.
- **Highest-risk / highest-leverage**: Phases 1–3 (verifier oracle → closed loop → scheduler). Front-load review there; this is the "Control Core".
- **Tracked headline number** (verified solve rate @ B on the standard slice) is established at Phase 2 and must not regress.
- Durations assume agent-assisted implementation with human review; serialize by the dependency arrows, parallelize within a phase by module owner.
