> [!CAUTION]
> ## 🔴 $\color{red}{\textbf{MANDATORY REVIEW RULES — READ FIRST}}$ 🔴
>
> ### $\color{red}{\textbf{Rule 1 — Review \& fix workflow (all AlphaApollo v3 phases from now on)}}$
>
> Reviewer finds an issue **→** open a GitHub issue (reproduction + module + severity) **→** the Reviewer (or that module's owner) fixes it **→** open a PR that links the issue and ships a regression test (**RED** before the fix **→ GREEN** after) **→** the Sub-coordinator reviews & merges.
>
> **Issue template / example:** https://github.com/tmlr-group/AlphaApollo/issues/4
>
> For now, please drive the **Phase 0** review results through this **issue → PR** flow. (Issue #4 is the Phase 0 example — adapt it for the current phase.)
>
> ### $\color{red}{\textbf{Rule 2 — No AI-only reviews or experiments}}$
>
> Do **NOT** simply run **cc / codex** (Claude Code / Codex) to scan the code, paste the report, and open issues — and do **NOT** simply use **cc / codex** to run the experiments.
>
> ### ⚠️ $\color{red}{\textbf{Manual code review AND manual experiment runs are REQUIRED.}}$

---

# Phase 1 (GSD Phase 2) — Execution & Verification Kernel — Review & Test Plan

> Internal team working document (not published with the `docs/` site). Scope: **review and testing of Phase 1 / GSD Phase 2 "Execution & Verification Kernel" only.**
> The project ships **one phase at a time** (Phase 0 → 1 → … → 5, PHASES numbering). The review/testing inside this plan runs **in parallel**; the coordination layer then consolidates the results, and the lead coordinator decides whether the exit gate passes.
> Date: 2026-06-14 ｜ Authoritative spec: `docs/design/HLD.md` (§3 data contracts, §5.6–5.7 lifecycle, §10 invariants) and `docs/design/PHASES.md` (Phase 1 exit gate). Implementation summaries: `.planning/phases/02-execution-verification-kernel/02-0{1..7}-SUMMARY.md`.

---

## TL;DR — what this round is and what landed (read this first)

**What this round is.** Phase 1 (GSD Phase 2) builds the **truth oracle** of AlphaApollo v3: the layered, cheap→expensive **execution + verification kernel** that decides whether a candidate solution is actually *correct* (a "verified solve"), not merely plausible. Everything downstream (session loop, trajectory, training signal) trusts this kernel's verdict, so its one load-bearing invariant is **FP = 0** — a trust-bearing layer must *never* pass a wrong solution. This document is the **review & test plan** for that phase: a light independent pass over each new artifact, plus independent red→green re-verification of the 5 integration bugs (F1–F5) the real-data headline gate surfaced, plus one reproduced end-to-end headline run (**TP = 179/179 = 100 % AND FP = 0/438**).

**What this round is *not*.** No training, no GPU, no model rollouts, no headline-metric tracking yet (that starts Phase 2 / GSD Phase 3). Pure CPU + Docker. `third_party/verl/` is untouched.

**New files this round** (all `A`-added on `phase-1/execution-verification-kernel`; `*.pyc` / `__pycache__` omitted):

```
alphaapollo/
├── execution/                          # EXEC-01..04 — sandboxing + artifacts (SC1)
│   ├── __init__.py
│   ├── sandbox_manager.py              # SandboxManager acquire/exec/release → ToolCallRecord; hardened LocalSubprocessBackend + DockerBackend
│   ├── tool_registry.py                # YAML + ToolSpec over ToolGroup
│   ├── artifact_store.py               # sha256 write-once, digest-derived paths (no traversal)
│   ├── workspace_snapshotter.py        # snapshot → mutate → restore round-trip
│   └── configs/
│       └── tools.yaml
└── verifiers/                          # VERIFY-01..07 — the layered truth oracle (SC2–SC5)
    ├── __init__.py
    ├── base.py                         # VerifierResult contract surface (HLD §3)
    ├── weak.py                         # trust-1 advisory scorer (never raises; D-07)
    ├── executable.py                   # trust-2 pytest / AnswerChecker (timeout→FAIL, entry_point wrapper)
    ├── formal.py                       # trust-3 Lean compile-check (DockerLeanRunner, cd /work)
    ├── stubs.py                        # scientific / meta pass-through (no trust; D-05)
    ├── fp_risk.py                      # per-layer false_positive_risk floors + WitnessWriter
    ├── graph.py                        # VerifierGraph: fixed order, short-circuit, domain-gating, AND/OR/weighted
    ├── eval_accuracy.py                # SC5 headline-gate harness (TP/FP over labeled data, --jobs)
    └── docker/
        └── Dockerfile.lean             # pinned alphaapollo-lean:v4.24.0 (lean4 v4.24.0 + mathlib)

data/verifier_gold/                     # labeled gold / corrupted datasets (SC5)
├── README.md                           # provenance + license note
├── build_datasets.py                   # deterministic curation: genuine-wrong filter (exec 420→393) + formal 3-way (15×3=45)
├── humaneval/                          # source corpus
│   ├── HumanEval.jsonl.gz
│   └── execution.py
├── executable/{gold,corrupted}/        # .gitkeep placeholders → regenerated (164 gold / 393 corrupted)
└── formal/
    ├── gold/                           # 15 committed .lean proofs (DeepSeek-Prover-V2 minif2f test split)
    │   ├── amc12a_2002_p6.lean
    │   ├── mathd_algebra_{113,143,171,304,400,440,478}.lean
    │   └── mathd_numbertheory_{85,254,299,342,345,551,769}.lean
    └── corrupted/                      # .gitkeep → regenerated (45 = 15×3 guaranteed-wrong)

tests/                                  # ~120 cases (quick suite: -m "not lean and not docker")
├── execution/
│   ├── __init__.py · conftest.py
│   ├── test_sandbox_manager.py · test_tool_registry.py
│   └── test_artifact_store.py · test_workspace_snapshotter.py
└── verifiers/
    ├── __init__.py · conftest.py
    ├── test_base.py · test_weak.py · test_executable.py · test_formal.py
    ├── test_graph_ordering.py · test_composition.py · test_witness.py
    ├── test_eval_accuracy.py            # synthetic TP/FP harness test
    └── test_integration_exit_gate.py    # real Lean + real pytest (markers: lean / docker)

.github/reviews/
└── phase-1-review-plan.md              # ← this document
```

**The job, in one line:** independently confirm this kernel is a trustworthy truth oracle — re-derive each of F1–F5 from first principles (revert the one-line fix, watch its regression test go red, restore it, watch it go green), then reproduce the headline gate **TP 100 % / FP 0** once on a clean checkout — before the project advances to Phase 2.

---

## Glossary (read this first)

- **HLD** — High-Level Design (`docs/design/HLD.md`). `§3` = the frozen data contracts (`VerifierResult`, `VerifierGraphConfig`, `ToolCallRecord`, `Artifact`/`ArtifactRef`); `§5.6–5.7` = the lifecycle. The truth oracle this phase builds returns these contracts; it must not change them.
- **Trust level** — the layer a verdict came from: weak = 1, executable/answer = 2, formal (Lean) = 3. A "verified solve" needs trust ≥ 2; **a weak (trust-1) pass can never alone certify a solve (D-07).**
- **VerifierGraph** — the cheap→expensive composition `weak → executable → scientific → formal → meta`. It routes by `ProblemSpec`, short-circuits a structurally-broken (non-repairable) early fail before the expensive layers, aggregates `trust_level = highest passed layer`, and composes AND/OR/weighted.
- **FP=0 / TP** — on a *labeled* dataset, **FP (false-positive) rate = fraction of WRONG solutions a trust-bearing layer wrongly PASSED** (must be exactly 0); **TP (true-positive) rate = fraction of correct gold solutions passed** (must be ≥ 99 %). This is the load-bearing invariant of the whole system.
- **Witness** — the evidence artifact (proof source + compile log, or test + report) stored content-addressed in the `ArtifactStore` on a pass; `VerifierResult.witness` carries a retrievable `ArtifactRef`.
- **Gold / corrupted** — `data/verifier_gold/`: *gold* = correct solutions the verifier must PASS; *corrupted* = genuinely-wrong solutions it must REJECT. A mutation that does **not** break correctness is NOT a corrupted sample (it is a correct solution) and must not be labeled wrong.
- **Lean image** — `alphaapollo-lean:v4.24.0` (pinned `leanprover/lean4:v4.24.0` + mathlib `v4.24.0`), built offline-runnable from `alphaapollo/verifiers/docker/Dockerfile.lean`; the `FormalVerifier` runs `lake env lean` inside it via the Docker backend (`--network=none`).
- **SC (Success Criterion)** — a concrete testable bar; five (SC1–SC5).
- **XCUT (Cross-Cutting gate)** — a standing invariant in *every* phase (XCUT-01..06): verl untouched, zero verl coupling, frozen contracts, determinism, budget honesty, no headline regression.
- **Finding** — an issue surfaced during this phase that must be independently re-verified (the real-data headline gate uncovered five integration bugs invisible to the fake-backed unit suites; all are fixed — F1..F5 below). Plus two standing **carryover** items from Phase 0.
- **Coordinator / sub-coordinator** — Zhanke Zhou is the lead coordinator; each group (A/B/C) has its own sub-coordinator.
- **Author / Reviewer** — "Author" is whoever opened the PR under review; "Reviewer" is the in-group cross-review partner (or the sub-coordinator for frozen-contract / FP=0-critical changes).
- **Run experiments** — for this phase: build/verify the Lean image, run the real headline gate (`eval_accuracy`), the lean/docker integration exit-gate test, the dataset (re)generation, and the global regression gate. (CPU + Docker; no GPU/model runs — the weak scorer is exercised behind the injectable `Scorer` seam with a CPU fake.)

---

## Assignment principles

1. **Whole-picture first** — **every group has people doing all three kinds of work at once: reviewing the verifier/execution contracts, reviewing tests, and running experiments** (a flat split by module, not by domain). All three groups build an end-to-end understanding of the truth oracle.
2. **Cross-review stays local** — independent cross-checks happen **within a group** (members review each other in pairs). Cross-group contact is limited to arbitration and final sign-off — plus one deliberate seam: the **headline gate (A) and the Lean image + formal sets (C) must be run together once**, since SC5 spans both.
3. **Two people on the critical work** — judgment-heavy / FP=0-critical tasks (the VerifierGraph composition, the FormalVerifier + Lean image, the corruption-labeling) get a **primary reviewer plus a second reviewer**; run/re-run tasks get a partner and must be reviewed by that partner before merge.
4. **Match prior expertise** — **Zongze Li has prior Lean4 experience**, so he owns the FormalVerifier + the pinned Lean image + the formal gold/corrupted set (the trust-3 path), and is the second reviewer on any Lean-touching change. By the same principle, **Xiao Feng has prior sandbox experience**, so his group owns the Execution kernel (EXEC-01..04), and he is the second reviewer on the hardened-sandbox change.

---

## Scope (what this round covers)

- **A light independent pass**: read each artifact once against `HLD §3 / §10` and its plan SUMMARY (not a full re-review from scratch — the phase was executed and self-verified; see `02-VERIFICATION.md`).
- **Independently re-verify the 5 findings (F1–F5)** the real headline gate surfaced and that are already fixed. For each: ① reproduce the original failure mode from first principles → ② confirm the fix holds → ③ confirm the shipped regression test actually fails without the fix.
- **Re-confirm the headline gate** end-to-end: TP = 179/179 (100 %) AND FP = 0/438 (exact), reproducibly.

**Artifacts under review**
- Execution `alphaapollo/execution/`: `sandbox_manager.py` `workspace_snapshotter.py` `tool_registry.py` `artifact_store.py` `configs/tools.yaml` `__init__.py`
- Verifiers `alphaapollo/verifiers/`: `base.py` `weak.py` `executable.py` `formal.py` `stubs.py` `fp_risk.py` `graph.py` `eval_accuracy.py` `docker/Dockerfile.lean`
- Data `data/verifier_gold/`: `build_datasets.py` `README.md` `humaneval/*` `formal/gold/*.lean` (15 committed) + the regenerated `{executable,formal}/{gold,corrupted}` + manifests
- Tests `tests/execution/` + `tests/verifiers/` (incl. `test_eval_accuracy.py`, `test_integration_exit_gate.py` (`lean`/`docker`)) — ~120 cases

---

## Acceptance baseline (exit gate)

**The 5 Success Criteria (all must be green)**
- **SC1** `SandboxManager` acquire→exec→release returns a `ToolCallRecord` with the correct `exit_code` + `fs_diff`; two sandboxes are isolated; the hardened local-subprocess backend runs with a clean (non-inherited) env + rlimit + fresh cwd + no network (the known-debt fix). `ToolRegistry`, `ArtifactStore` (stable sha256 + provenance + no path traversal), and `WorkspaceSnapshotter` (snapshot→mutate→restore) all round-trip.
- **SC2** Each layer returns the correct trust: `FormalVerifier` trust 3 passes a known-good Lean proof, fails known-bad and broken-syntax *without crashing*; `ExecutableVerifier` trust 2 passes a green pytest suite and fails a red one with the failing case in `details`; `WeakVerifier` trust 1 returns score + verdict and **never raises** on malformed text.
- **SC3** `VerifierGraph` runs cheap→expensive in the fixed order; an early non-repairable fail does NOT invoke the expensive layers; the advisory weak layer never short-circuits the trust-bearing layers; `trust_level` = highest passed layer; AND/OR/weighted composition matches `VerifierGraphConfig`.
- **SC4** A pass writes a retrievable witness artifact (stable hash) and sets `false_positive_risk` per the per-layer floor (formal pass = 0.0).
- **SC5** On labeled data, **TP ≥ 99 % on gold AND FP = 0 on corrupted** — the formal/executable layers never pass a wrong solution.

**The 6 Cross-Cutting Gates (XCUT)**
- **XCUT-01** `git diff third_party/verl` is empty; `tests/poc-scaffold/` + `tests/trainer/` stay green (see carryover C-01).
- **XCUT-02** No `import verl` / `from verl` under `alphaapollo/execution/` or `alphaapollo/verifiers/`; `scalar_rm` is consumed only via its `score()` text seam.
- **XCUT-03** §3 schemas + §5.7 lifecycle unchanged (the `tests/schema/` drift guard enforces this — no field was added to `VerifierResult`/`VerifierGraphConfig`).
- **XCUT-04** Determinism: per-sample verdicts are stable; `eval_accuracy --jobs` is order-preserving; witness hashes + the corruption generator are byte-reproducible.
- **XCUT-05** Budget honesty — N/A to this phase's packages (no budget accounting here; recorded N/A).
- **XCUT-06** No headline-metric regression — first tracked from Phase 2 (GSD Phase 3); recorded "N/A" this phase.

**Standard commands (each person runs these within their own area)**
```bash
python -m pytest tests/verifiers/ tests/execution/ tests/schema/ -q -m "not lean and not docker"   # quick suite (~195 passed)
python -m pytest tests/verifiers/test_integration_exit_gate.py -m "lean or docker"                  # real Lean + pytest (needs the image)
python -m alphaapollo.verifiers.eval_accuracy --gold data/verifier_gold --corrupted data/verifier_gold --jobs 8   # SC5 headline gate (TP=1.0 / FP=0)
python data/verifier_gold/build_datasets.py                              # regenerate labeled sets (deterministic)
ruff check alphaapollo/execution alphaapollo/verifiers tests             # lint gate
git diff third_party/verl                                               # XCUT-01: empty
grep -rn "import verl\|from verl" alphaapollo/execution alphaapollo/verifiers   # XCUT-02: nothing
```
Lean-image build (Group C / Zongze; this host needs the proxy + `--network=host`, see `02-01-SUMMARY.md`):
```bash
rm -rf /tmp/lean-ctx && mkdir -p /tmp/lean-ctx && cp alphaapollo/verifiers/docker/Dockerfile.lean /tmp/lean-ctx/Dockerfile \
  && cp -r /data1/zongze/text_bo_setup/miniF2F-lean4 /tmp/lean-ctx/minif2f-lean4
docker build --network=host --build-arg https_proxy=$https_proxy --build-arg http_proxy=$http_proxy \
  -f /tmp/lean-ctx/Dockerfile -t alphaapollo-lean:v4.24.0 /tmp/lean-ctx
```

---

## How the work is split: flat, by Phase 1 module

Groups are **not** labelled by domain. Instead, **every group has someone reviewing the execution/verifier contracts, someone reviewing tests, and someone running experiments.** The three run-heavy tasks are spread **one per group** — **A** owns the headline gate (`eval_accuracy` real run + integration test), **B** owns the global regression gate, **C** owns the Lean image build + formal gold/corrupted in-image verification — so no group is purely reading or purely running. All 5 findings + 2 carryovers are assigned to individuals (quick reference at the end).

---

## Team overview

| Group | Sub-coordinator | Members | Module focus | Run-heavy task it owns |
|-------|-----------------|---------|--------------|------------------------|
| **A** | Chentao Cao | Tangyu Jiang · Jiaxuan Wang · Shiyang Liu | VerifierGraph + weak + harness (VERIFY-01/03/05/07) | **Headline gate** (`eval_accuracy` real run + integration test) |
| **B** | Xiao Feng | Tian Cheng · Jiang Liu · Ruxin Wang · Xiangyu Lu | Execution kernel + executable verifier (EXEC-01..04, VERIFY-04) | **X1** global regression gate |
| **C** | Xuan Li | Zongze Li · Yiming Zheng · Weikai Huang · Jinbo Hu · Ruiqiu Wang | Formal/Lean + datasets + witness/fp_risk (VERIFY-02/06) | **Lean image** build + formal gold/corrupted in-image verification |

**Lead coordinator: Zhanke Zhou** — coordinates across groups, consolidates each group's section into the final report, and makes the SC × XCUT exit-gate call.

---

## Group A ｜ sub-coord: Chentao Cao — Composition + weak + harness

| Member | Role | Module / responsibility | Findings to close |
|---|---|---|---|
| **Tangyu Jiang** | Review tests + cross-review | `tests/verifiers/` (graph ordering/composition, weak/executable, `test_eval_accuracy` synthetic) coverage & effectiveness + the SC↔test traceability matrix; **independently re-derives the VerifierGraph composition + layer verdicts to cross-check Jiaxuan**, and is the partner-reviewer on Shiyang's headline-gate run | — |
| **Jiaxuan Wang** | Review contracts | `graph.py` — fixed ordering, **non-repairable short-circuit**, **weak-never-short-circuits**, **verifier domain-gating** (a layer votes INCONCLUSIVE outside its domain), trust = highest passed, AND/OR/weighted composition (SC3 / VERIFY-01/05) **+** `weak.py` (trust 1, **never-raises**, structural FP=0 / D-07) (VERIFY-03) | **F3** |
| **Shiyang Liu** | Run experiments | **Headline gate**: `eval_accuracy --gold … --corrupted … --jobs 8` → confirm **TP ≥ 99 % AND FP = 0** + determinism of `--jobs` (order-preserving) (SC5 / VERIFY-07). Runs the joint SC5 pass **with Zongze (C)** so the real formal layer is exercised; **owns F4** — the `eval_accuracy` entry-point harness bug surfaces in the run he drives | **F4** |

**Cross-review**: Tangyu ↔ Jiaxuan (Tangyu re-derives the composition + layer verdicts independently to cross-check Jiaxuan); **Jiaxuan's graph-composition changes (FP=0-critical) get a second review from Chentao Cao**; Shiyang's headline-gate run is reviewed by Tangyu before merge.

---

## Group B ｜ sub-coord: Xiao Feng — Execution Kernel + executable verifier (EXEC-01..04, VERIFY-04)  *(Xiao Feng = sandbox owner)*

| Member | Role | Module / responsibility | Findings to close |
|---|---|---|---|
| **Tian Cheng** | Review contracts | `sandbox_manager.py` — `SandboxManager` acquire/exec/release → `ToolCallRecord`; the **hardened `LocalSubprocessBackend`** (clean non-inherited env, `rlimit`, fresh temp cwd, no network — the STATE.md known-debt fix); `DockerBackend` wrapping `CLISandboxEnv`; sandbox isolation **+** `workspace_snapshotter.py` snapshot→mutate→restore round-trip (SC1) | — |
| **Jiang Liu** | Review contracts | `tool_registry.py` (YAML+ToolSpec over ToolGroup) + `artifact_store.py` (sha256 **write-once, digest-derived paths → no traversal**) (SC1) **+** `executable.py` (trust 2, green/red `details`, **pytest-timeout → FAIL**, AnswerChecker exact-match, **`entry_point` wrapper**) — the trust-2 layer runs pytest *inside the sandbox*, his prior context (VERIFY-04 / SC2) | **F2** |
| **Ruxin Wang** | Run experiments | **X1 global regression gate**: `git diff third_party/verl`, `tests/poc-scaffold/` + `tests/trainer/`, the full quick suite, the schema drift guard (XCUT-01/02/03) | **C-01** (poc-scaffold verl-env) |
| **Xiangyu Lu** | Review tests | `tests/execution/` (sandbox isolation, registry, artifact-store round-trip, snapshotter) coverage & effectiveness + the SC↔test traceability matrix | — |

**Cross-review**: Tian Cheng ↔ Jiang Liu (execution contracts); **Tian's hardened-sandbox change gets a second review from Xiao Feng** (prior sandbox experience); **Jiang's `executable.py` is trust-bearing (FP=0-relevant) → second review from Xiao Feng**; Ruxin ↔ Xiangyu; **Ruxin's regression-gate roll-up + the C-01 env fix get a second review from Xiao Feng** (it gates every later phase that relies on the verl parity tests).

---

## Group C ｜ sub-coord: Xuan Li — Formal / Lean + datasets + witness  *(Zongze = Lean4 owner)*

| Member | Role | Module / responsibility | Findings to close |
|---|---|---|---|
| **Zongze Li** | Review contracts + run | **`formal.py`** (`FormalVerifier` trust 3 Lean compile-check, **`DockerLeanRunner` `cd /work`**, SMT stub) **+ builds & owns the `alphaapollo-lean:v4.24.0` image + verifies the 15 formal gold compile and the 45 corrupted fail in-image**. *Prior Lean4 experience → also the second reviewer on every Lean-touching change.* (SC2/SC5, VERIFY-02) | **F1** |
| **Yiming Zheng** | Cross-check | Formal gold/corrupted **provenance**: the 15 committed proofs vs DeepSeek-Prover-V2 `minif2f-solutions.zip` (`test/` split); the dropped `mutated_literal` rationale; the 3-way guaranteed-wrong scheme; license note in `README.md` | — |
| **Weikai Huang** | Review tests | `test_formal.py` + `test_witness.py` + **`test_integration_exit_gate.py`** (`lean`/`docker`) coverage & effectiveness; confirms the skip-when-no-image guard | — |
| **Jinbo Hu** | Review contracts | `fp_risk.py` (per-layer `false_positive_risk` floors + bumps; `WitnessWriter` content-addressed storage) + `stubs.py` (scientific/meta pass-through, no trust — D-05); witness round-trip (SC4 / VERIFY-06) | — |
| **Ruiqiu Wang** | Run experiments | **`build_datasets.py` curation**: the executable **genuine-wrong filter** (each mutant run through its check; behaviour-preserving mutants dropped, 420→393) + formal 3-way; the loaders/manifests (counts 164/393 exec, 15/45 formal) + **byte-identical re-generation** (XCUT-04) | **F5** |

**Cross-review**: **Zongze ↔ Jinbo** (the formal verdict + its witness/fp_risk are one path); Yiming's provenance check is reviewed by Weikai; **Ruiqiu's curation re-run is reviewed by Zongze** (the corruption labels feed the FP=0 gate). Any change touching `formal.py` / the Lean image / formal sets takes a **second review from Zongze**.

---

## Coverage & balance check

- **Every group has all roles**: A = contracts (Jiaxuan) / tests + cross-review (Tangyu) / run (Shiyang); B = contracts (Tian, Jiang) / tests (Xiangyu) / run (Ruxin); C = contracts (Zongze, Jinbo) / tests (Weikai) / run (Ruiqiu) / cross-check (Yiming).
- **One run-heavy task per group**: A → headline gate; B → global regression gate; C → Lean image + formal in-image verification.
- **No gaps**: all 9 execution/verifier source files + the Dockerfile + 8 test files + datasets/generator + 5 findings + 2 carryovers have an owner, no overlap.
- **SC1–SC5 fold into modules**: SC1 → execution (B); SC2 → weak (A) + executable (B) + formal (C); SC3 → graph (A); SC4 → fp_risk/witness (C); SC5 → headline gate (A run) × formal sets (C) jointly. Zhanke rolls them up.
- **The load-bearing SC5/FP=0 is double-covered**: the harness + composition (A), the executable layer (B), and the formal layer + corruption labeling (C) are reviewed by different people, then run together once.

---

## Coordination layer

| Role | Person | Responsibilities |
|---|---|---|
| **Lead coordinator** | Zhanke Zhou | Coordinates across groups; **consolidates each group's section into the final Phase 1 test report**; makes the SC × XCUT exit-gate call; owns the joint SC5 sign-off (A×C) |
| Sub-coordinator A | Chentao Cao | Coordinates Group A; **signs off the VerifierGraph composition (FP=0-critical) + the headline-gate run**; writes Group A's section |
| Sub-coordinator B | Xiao Feng | Coordinates Group B; **second review of the hardened-sandbox change + the regression-gate roll-up + the C-01 verl-env fix**; writes Group B's section |
| Sub-coordinator C | Xuan Li | Coordinates Group C; **signs off the FormalVerifier + Lean image + formal/dataset labeling**; owns the license follow-up; writes Group C's section |

> **The final report is a coordination-layer deliverable** (the 5 SCs span all three groups): each sub-coordinator writes their group's section → Zhanke consolidates and decides.

---

## Review feedback & escalation (lightweight rules for this plan)

- **Severity prefixes** (prefix every comment): `[Blocker]` must fix before merge; `[Should]` fix or state a deliberate reason not to; `[Nit]` optional.
- **Author responses**: reply to every comment; accepted → "done + commit link"; not → reason + @ the reviewer; **do not self-resolve an open `[Blocker]`.**
- **Escalation path**: reviewer ↔ author can't agree → group sub-coordinator → still unresolved → Zhanke.
- **Hard rule — FP=0-critical & frozen-contract changes**: any change to (a) the VerifierGraph composition/short-circuit, (b) `formal.py` / the Lean image / the formal sets, (c) the corruption labeling in `build_datasets.py`, or (d) a §3 schema, **must get an explicit second review** (the relevant sub-coordinator; for Lean, also Zongze) and **must ship with a test that fails without the change**. A change that could let one wrong solution pass is treated as a `[Blocker]` by default.

---

## Workflow (serial project, parallel review)

1. **Primary review (parallel)**: each member does their independent pass, re-runs the existing tests for their area, and re-derives whether their assigned finding's failure mode is real.
2. **Re-verify findings (parallel)**: for F1–F5, reproduce the bug from first principles (e.g. revert the one-line fix locally and watch the regression test fail), then confirm the fix; **no finding is "closed" without its regression test demonstrated red→green.**
3. **In-group cross-review (parallel)**: cross-review pairs verify each other independently — derive the conclusion yourself before reading the primary's, then diff. Agreement → both sign off; disagreement → escalate.
4. **Joint SC5 run**: A (headline gate) + C (Lean image + formal sets) run `eval_accuracy` together once on a clean checkout → confirm TP 179/179 = 100 % AND FP 0/438 = 0, and that `build_datasets.py` regenerates byte-identically.
5. **Consolidation**: each sub-coordinator merges their group's PRs, re-runs the full suite, writes their section → Zhanke consolidates.
6. **Gate**: all 5 SCs + 6 XCUTs green, F1–F5 independently re-verified (red→green tests), the joint SC5 reproduced, every group's cross-review signed off → Phase 1 is marked done, and the project advances to **Phase 2 (GSD Phase 3) — Session Loop + Trajectory** (where the verified-solve-rate-@-B headline number is first tracked).

---

## Appendix: findings & carryovers at a glance

**Findings — real-data headline-gate bugs (all FIXED; independently re-verify red→green)**
- **F1** `DockerLeanRunner` ran `lake env lean` from `/` not `/work`, so `lake env` could not resolve the project's mathlib `LEAN_PATH` → *every* real gold proof false-FAILED. Fix: `cd /work && lake env lean …`. (`formal.py`; commit `caf909b`) — **owner Zongze Li.** *Only exercised via `FakeLeanRunner` in 02-05, so it was invisible until the real image ran.*
- **F2** A non-terminating candidate (e.g. a deleted-loop-exit mutant) let `subprocess.TimeoutExpired` crash the whole harness. Fix: catch the timeout → stable FAIL report. (`executable.py`; `4fab6c8`) — **owner Jiang Liu.**
- **F3** The advisory WEAK layer's low-score FAIL short-circuited the trust-bearing layers, and the generic executable layer ran pytest on Lean proofs and FAILed → the formal layer never judged formal problems. Fix: WEAK never short-circuits (D-07) + verifier-level **domain-gating** (a layer votes INCONCLUSIVE outside its domain). (`graph.py` / `executable.py` / `formal.py`; `b4a2b37`) — **owner Jiaxuan Wang.**
- **F4** `eval_accuracy` built the pytest wrapper against the "last public callable in `dir()`", picking a helper for problems with helpers (HumanEval_32/38/50) → gold false-FAILED and a mutated entry point false-PASSED. Fix: use the dataset `entry_point` (TP 0.915 → 1.000). (`eval_accuracy.py`; `b4a2b37`) — **owner Shiyang Liu** (the harness he runs).
- **F5** Mislabeled corruption: behaviour-preserving executable mutants + `mutated_literal` formal mutants that still compile are CORRECT solutions wrongly labeled wrong → spurious FP. Fix: formal drops `mutated_literal` (kept 3 guaranteed-wrong schemes + 3 more gold, 15×3=45); executable filters each mutant through its check, keeping only genuinely-wrong (420→393). (`build_datasets.py`; `cdb55b8`) — **owner Ruiqiu Wang.**

**Carryovers — standing items from Phase 0 (tracked in `STATE.md`, not introduced here)**
- **C-01** `tests/poc-scaffold/` fails to collect because the active `verl` resolves to an external install (`/data1/chentao/sangni/code/WorldLoop/verl`), not the repo submodule (which is untouched — `git diff` empty). Phase 1 has zero verl coupling so it is not blocked, but this **must be fixed (PYTHONPATH → submodule) before any later phase relies on the verl parity gates**. — **owner Ruxin Wang** (note: the same `WorldLoop` path also shadowed the `docker` SDK during this phase; resolved locally by `pip install docker`, since site-packages precedes it on `sys.path`).
- **C-02** Phase-0 advisory contract-hardening warnings **WR-01..05** (bool→int coercion on `trust_level`/Budget caps; `NaN` past `is_exhausted`; unbounded `score`/`false_positive_risk`; AIME `final_answer` range; drift-test snapshot mutation) remain open in `01-REVIEW.md`. WR-02/WR-03 touch this phase's FP=0 / budget invariants → fold into the §3 contract pass. — **tracked by the coordination layer** (deferred; not a Phase-1 blocker).
