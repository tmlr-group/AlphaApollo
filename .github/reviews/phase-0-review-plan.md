# Phase 0 (GSD Phase 1) — Contracts & Scaffolding — Review & Test Plan

> Internal team working document (not published with the `docs/` site). Scope: **review and testing of Phase 0 / GSD Phase 1 "Contracts & Scaffolding" only.**
> The project ships **one phase at a time** (Phase 1 → 2 → … → 6). The review/testing inside this plan runs **in parallel**; the coordination layer then consolidates the results, and the lead coordinator decides whether the exit gate passes.
> Date: 2026-06-08 ｜ Authoritative spec: `docs/design/HLD.md` (§3 data contracts, §5.6–5.7 lifecycle) and `docs/design/PHASES.md` (Phase 0 exit gate).

---

## Glossary (read this first)

- **HLD** — High-Level Design (`docs/design/HLD.md`). `§3` = the data contracts; `§5.6–5.7` = the lifecycle events. This is the source of truth we review against.
- **Frozen bus / frozen contract** — the §3 Pydantic data models and the §5.7 lifecycle event names/order are *frozen*: they must not change without an explicit review, because every later phase depends on them. Tightening a field now is cheap; changing it after freeze is a breaking change.
- **SC (Success Criterion)** — a concrete, testable bar the phase must meet. There are five: SC1–SC5.
- **XCUT (Cross-Cutting gate)** — a standing invariant that must hold in *every* phase (XCUT-01..06), e.g. "the vendored `verl` tree is never modified." Think of these as always-on guardrails, separate from the phase-specific SCs.
- **Finding** — an issue raised by the earlier code review (`phase-0-code-review.md`, in this folder). **WR** = Warning (should fix); **IN** = Info (optional/minor). 12 in total; none are blockers.
- **Round-trip** — serialize an object to JSON and parse it back, checking you get an identical object (loss-less).
- **Drift guard** — a test that re-exports the JSON schemas in memory and diffs them against the committed snapshots, so any unreviewed change to a frozen contract fails loudly.
- **Exit gate** — the bar this phase must clear before the project moves on to the next phase.
- **`verl`** — the upstream training framework vendored under `third_party/verl`; treated as read-only.
- **Coordinator / sub-coordinator** — Zhanke Zhou is the lead coordinator; each group (A/B/C) has its own sub-coordinator.
- **Author / Reviewer** — "Author" is whoever opened the PR under review (the person who made the change); "Reviewer" is whoever reviews it (the in-group cross-review partner, or the sub-coordinator for frozen-contract changes). Everyone is an author on their own PRs and a reviewer on others'.
- **Run experiments** — in Phase 0 this means running the test suites, dataset loaders, and the regression gate (all CPU/offline; there are no model/GPU runs in this phase).

---

## Assignment principles

1. **Whole-picture first** — **every group has people doing all three kinds of work at once: reviewing contracts, reviewing tests, and running experiments** (a flat split by module, not a split by domain). All three groups build an end-to-end understanding of the system.
2. **Cross-review stays local** — independent cross-checks happen **within a group** (members review each other in pairs), to keep coordination cheap. Cross-group contact is limited to arbitration and final sign-off.
3. **Two people on the critical work** — judgment-heavy tasks (such as changing a frozen contract) get a **primary reviewer plus a second reviewer**; cross-check / re-run tasks get a review partner, and their output must be reviewed by that partner before it can merge.

---

## Scope (what this round covers)

- **A light independent pass**: read each artifact once against `docs/design/HLD.md §3 / §5.7` (not a full re-review from scratch — one deep review has already been done; see below).
- **Close the 12 findings from the code review** (`phase-0-code-review.md`, in this folder; 0 Critical / 5 Warning / 7 Info). For each finding: ① confirm it is real → ② fix it (or leave an in-code note explaining a deliberate decision not to fix) → ③ add a regression test that would fail without the fix.

**Artifacts under review**
- Source `alphaapollo/schema/`: `enums.py` `refs.py` `models.py` `events.py` `export.py` `ingest.py` `__init__.py`
- Generated: `schema/json/*.json` (23 JSON-Schema snapshots)
- Data: `schema/snapshots/{aime2024_30,minif2f_lean4_10}.jsonl` + `README.md`
- Tests `tests/schema/`: `conftest.py` `test_round_trip` `test_validation` `test_registry` `test_emission_map` `test_json_schema_drift` `test_ingest` (~50 test cases)

---

## Acceptance baseline (exit gate)

**The 5 Success Criteria (all must be green)**
- **SC1** Every §3 model survives a loss-less `serialize → deserialize` round-trip, and exports a JSON Schema whose required/optional fields match §3.
- **SC2** Validation rejects bad data: `trust_level` ∈ 0–4; `verdict` ∈ {pass, fail, inconclusive}; negative `Budget` caps are rejected; `TrajectoryEventType` has exactly 16 members; `LifecycleEvent` covers every §5.7 event.
- **SC3** The hook registry returns handlers in registration order and rejects unknown event names; `import alphaapollo.schema` has no circular imports.
- **SC4** Budget arithmetic holds: per-step `CostProgressRecord` deltas sum to the session total, `budget_consumed_fraction` is derivable, and budget exhaustion is detectable.
- **SC5** 30 real AIME 2024 + 10 real miniF2F items parse and round-trip at 100%, each carrying the standard `B` (budget) and `success_criteria`.

**The 6 Cross-Cutting Gates (XCUT)**
- **XCUT-01** `git diff third_party/verl` is empty; `tests/poc-scaffold/` + `tests/trainer/` stay green.
- **XCUT-02** No `import verl` / `from verl` anywhere under `alphaapollo/schema/` or `tests/schema/`.
- **XCUT-03** §3 schemas + §5.7 lifecycle are unchanged unless a review approved the change (the JSON-snapshot drift guard enforces this).
- **XCUT-04** Determinism / replay: ingest reproduces offline; the registry isolates per-instance state.
- **XCUT-05** Budget honesty (here: the `CostProgressRecord` arithmetic is correct).
- **XCUT-06** No headline-metric regression (only tracked from Phase 3 on; recorded as "N/A" this phase).

**Standard commands (each person runs these within their own area)**
```bash
python -m pytest tests/schema/ -q                  # full suite (~50 passed, 1 deselected)
python -c "import alphaapollo.schema"              # SC3: no circular imports
python -m alphaapollo.schema.export --write        # regenerate the 23 JSON snapshots (should show no diff)
ruff check alphaapollo/schema tests/schema         # lint gate
git diff third_party/verl                          # XCUT-01: should be empty
grep -rn "verl" alphaapollo/schema/                # XCUT-02: should return nothing
```

---

## How the work is split: flat, by Phase 0 module

Groups are **not** labelled by domain. Instead, **every group has someone reviewing contracts, someone reviewing tests, and someone running experiments.** The three run-heavy tasks (`export` + drift, the global regression gate, and the dataset loaders) are spread **one per group**, so no group is purely reading or purely running. All 12 findings are assigned to individual members below (quick reference at the end).

---

## Team overview

| Group | Sub-coordinator | Members | Run-heavy task it owns |
|-------|-----------------|---------|------------------------|
| **A** | Chentao Cao | Tangyu Jiang · Jiaxuan Wang · Shiyang Liu | `export --write` + drift |
| **B** | Xiao Feng | Tian Cheng · Jiang Liu · Ruxin Wang · Xiangyu Lu | Global regression gate (X1) |
| **C** | Xuan Li | Zongze Li · Yiming Zheng · Weikai Huang · Jinbo Hu · Ruiqiu Wang | Dataset loaders |

**Lead coordinator: Zhanke Zhou** — coordinates across groups, consolidates each group's section into the final report, and makes the SC × XCUT exit-gate call.

---

## Group A ｜ sub-coord: Chentao Cao

| Member | Role | Module / responsibility | Findings to close |
|---|---|---|---|
| **Tangyu Jiang** | Review contracts | `models.py`: field-by-field check against §3 + type boundaries; run `test_round_trip`/`test_validation` (SC1/2/4) | WR-01 / WR-02 / WR-03 / IN-06 |
| **Jiaxuan Wang** | Review tests | `test_round_trip`/`test_validation` coverage & effectiveness + `__init__.py` import hygiene (half of SC3) | — |
| **Shiyang Liu** | Run experiments | `export.py` + `json/*.json`: run `export --write` + drift; check the 23 schemas against §3 | WR-05 |

**Cross-review**: Jiaxuan ↔ Shiyang review each other; **Tangyu's contract-changing PRs and Shiyang's drift/WR-05 changes get a second review from Chentao Cao.**

---

## Group B ｜ sub-coord: Xiao Feng

| Member | Role | Module / responsibility | Findings to close |
|---|---|---|---|
| **Tian Cheng** | Review contracts | `events.py` + `test_registry`/`test_emission_map`: the 43 lifecycle events, registry behavior (SC3) | IN-04 / IN-05 |
| **Jiang Liu** | Review contracts | `enums.py` + `refs.py`: `TrajectoryEventType == 16`, `Verdict`, Ref round-trip | — |
| **Ruxin Wang** | Review tests | `conftest.py` fixtures + full-suite coverage/effectiveness + the SC↔test traceability matrix | IN-01 |
| **Xiangyu Lu** | Run experiments | **X1 global regression gate**: `git diff third_party/verl`, `poc-scaffold`/`trainer`, drift roll-up, offline reproducibility | — |

**Cross-review**: Tian Cheng ↔ Jiang Liu (contracts); Ruxin Wang ↔ Xiangyu Lu.

---

## Group C ｜ sub-coord: Xuan Li

| Member | Role | Module / responsibility | Findings to close |
|---|---|---|---|
| **Zongze Li** | Review contracts | `ingest.py` code quality + AIME data correctness (runs the loader) | WR-04 / IN-02 / IN-03 |
| **Yiming Zheng** | Cross-check | snapshot provenance, item by item (`README` HF id / sha / line counts (30/10) / license ↔ the actual files) | — |
| **Weikai Huang** | Review tests | `test_ingest` coverage & effectiveness + data-side coverage review | — |
| **Jinbo Hu** | Run experiments | AIME/miniF2F round-trip re-run (shared with Ruiqiu) | IN-07 |
| **Ruiqiu Wang** | Run experiments | **SC5**: full 40-item parse + round-trip + miniF2F data correctness | — |

**Cross-review**: Ruiqiu's SC5 re-run and Jinbo's data re-run are both reviewed by Zongze; Yiming's provenance check is reviewed by Weikai; Zongze ↔ Weikai review each other.

---

## Coverage & balance check

- **Every group has all roles**: A = contracts (Tangyu) / tests (Jiaxuan) / run (Shiyang); B = contracts (Tian, Jiang) / tests (Ruxin) / run (Xiangyu); C = contracts (Zongze) / tests (Weikai) / run (Ruiqiu, Jinbo) / cross-check (Yiming).
- **One run-heavy task per group**: A → `export` + drift; B → global regression gate; C → dataset loaders.
- **No gaps**: all 7 source files + 7 test files + 23 schemas + datasets + 12 findings have an owner, with no overlap.
- **SC1–SC5 are folded into the modules**: each is confirmed by the relevant module owner along the way (SC1/2/4 → `models`; SC3 → `__init__` + `registry`; SC5 → `ingest`); Zhanke rolls them up into the report.

---

## Coordination layer

| Role | Person | Responsibilities |
|---|---|---|
| **Lead coordinator** | Zhanke Zhou | Coordinates across groups; **consolidates each group's section into the final Phase 0 test report**; makes the SC × XCUT exit-gate call |
| Sub-coordinator A | Chentao Cao | Coordinates Group A; merges the WR/IN fixes; **second review of Tangyu's contract-changing PRs**; writes Group A's section |
| Sub-coordinator B | Xiao Feng | Coordinates Group B; signs off on the events/enums contracts + the global regression gate; writes Group B's section |
| Sub-coordinator C | Xuan Li | Coordinates Group C; signs off on ingest/data; owns the IN-07 license follow-up; writes Group C's section |

> **The final report is not put on any single member** (the 5 SCs span all three groups, so it is a coordination-layer deliverable): each sub-coordinator writes their group's section → Zhanke consolidates and decides.

---

## Review feedback & escalation (lightweight rules for this plan)

> The full engineering conventions (branch / push / commit / PR / CI gates / CODEOWNERS) will live in a separate doc; here we list only the minimum needed to run this plan.

- **Severity prefixes** (reusing the `phase-0-code-review.md` vocabulary; prefix every comment):
  - `[Blocker]` — must be fixed before merge;
  - `[Should]` — should be fixed, or the PR must state a deliberate reason not to;
  - `[Nit]` — optional.
- **Author responses**: reply to every comment; if accepted → "done + commit link"; if not → give a reason and @ the reviewer; **do not self-resolve an open `[Blocker]`.**
- **Escalation path**: reviewer ↔ author can't agree → the group's sub-coordinator → still unresolved → Zhanke.
- **Hard rule for changing a frozen contract**: any change to a §3 schema or the §5.7 lifecycle (e.g. WR-01/02/03 add constraints to fields = tightening the contract) **must get an explicit review from the relevant sub-coordinator and a regenerated JSON snapshot** (XCUT-03).

---

## Workflow (serial project, parallel review)

1. **Primary review (parallel)**: each member does their independent pass, re-runs the existing tests, and confirms whether their assigned findings are real.
2. **Fixes (parallel)**: close the assigned WR/IN findings; **each fix ships with a regression test that fails without it** (no fix without a test).
3. **In-group cross-review (parallel)**: the cross-review pairs verify each other independently — without reading the primary's conclusions first, derive it yourself, then diff. Agreement → both sign off; disagreement → escalate to the sub-coordinator.
4. **Consolidation**: each sub-coordinator merges their group's PRs, re-runs the full suite, and writes their section → Zhanke consolidates the final report.
5. **Gate**: all 5 SCs + 6 XCUTs green, all 5 Warnings closed or justified, and every group's cross-review signed off → Phase 0 is marked done, and the project advances to Phase 2 (Execution & Verification Kernel).

---

## Appendix: the 12 findings at a glance

**Warnings**
- **WR-01** `trust_level` and integer `Budget` caps silently accept `bool` (`True → 1`) → use `StrictInt` or reject `bool`. (`models.py`)
- **WR-02** `is_exhausted` returns `False` for a `NaN` `budget_consumed_fraction` → reject `inf`/`nan`. (`models.py`)
- **WR-03** `score` / `false_positive_risk` / `confidence` / `priority` are unbounded floats → constrain the probability-like fields to `ge=0, le=1`. (`models.py`)
- **WR-04** AIME `success_criteria` interpolates the raw answer without checking its shape → validate it is an integer in 0..999; reconsider the `"solution"` key. (`ingest.py`)
- **WR-05** The drift test overwrites a committed snapshot and relies on `finally` to restore it (a killed process corrupts the repo) → tamper an in-memory/copied version instead. (`test_json_schema_drift.py`)

**Info**
- **IN-01** `@pytest.mark.network` is not registered in `pyproject.toml`.
- **IN-02** `_STANDARD_BUDGET` is a module-level mutable singleton → make it a factory. (`ingest.py`)
- **IN-03** Local imports inside `make_problem_session` → hoist them to the top. (`ingest.py`)
- **IN-04** The emission map is only spot-checked → snapshot all 43 rows. (`events.py` / `test_emission_map.py`)
- **IN-05** `HandlerFn = Callable[..., ...]` erases the `(event, ctx)` signature → add a TODO; narrow it in Phase 3. (`events.py`)
- **IN-06** `CostProgressRecord.add` sums `budget_consumed_fraction` with no upper bound (delta-vs-total semantics are mixed) → clarify in docs or add a `clamped_fraction`. (`models.py`)
- **IN-07** AIME license is recorded only as research/fair-use → a compliance follow-up before any public release (not a code change). (`snapshots/README.md`)
