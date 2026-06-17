# AlphaApollo v3 — High-Level Design (HLD)

> **Status**: Draft v0.2 · 2026-06-08 · Maintainer: karlchan0321@outlook.com
> **Input**: `context.md` · `AlphaApollo v3 design.md` · `verl-submodule-migration-plan.md` · `AlphaApollo-v3-dev/`
> **Baseline**: The verl submodule migration is **complete** (milestone v1.0, 37/37 requirements audited; branch `migration/verl-submodule`). verl is now the pinned read-only submodule at `third_party/verl`, and the `alphaapollo/trainer/` extension layer (incl. CoDaPO) already exists. This HLD builds on that landed baseline — §2.3, §4.6, and §10 reflect the real post-migration tree.
> **Audience**: implementation agents + module owners responsible for review and follow-up implementation
> **Scope of this document**: This HLD defines module boundaries, public interfaces, data contracts, control flows, and rollout phases. It intentionally avoids low-level implementation details. Data contracts are specified at field level, so modules can be implemented in parallel. Each module is labeled with `Reuse/Extend/New`, corresponding v2 code, `Owner`, and phase.

---

## 0. How to Use This Document

- **Implementation agents**: Pick work from the module catalog in §4. Implement the shared data contracts in §3 first, then implement module-facing APIs. Follow the extension rules in §6 and the verl migration constraints in §10. Phase 0 implementation should follow the Wave 0–4 plan in §9.
- **Module owners**: Claim owner roles from §4. Review against the data contracts in §3 and acceptance criteria in §9.
- **Change management**: Any change to §3 data contracts or the §5.6–5.7 lifecycle event order/payloads requires review because both are cross-module buses. Module internals can evolve independently.

---

## 1. Goals and North Star

### 1.1 North Star Metric
> **Maximize verified solves under a fixed compute budget**: given a fixed compute budget `B`, solve as many user problems *correctly* (verifier-confirmed) as possible. The budget is a hard constraint; the verifier-confirmed solve count/rate is the objective — not tokens/s, number of agents, branches, raw model calls, or cost-minimization.

All scheduling, scaling, and evaluation decisions optimize this objective: spend the fixed budget `B` where it most raises the probability of a verifier-confirmed solution. Cost is still tracked (§3.7), but only to **enforce the budget constraint**, never as the thing to minimize.

Terminology: the headline metric is **verified solve rate @ budget B** = the fraction of problems that reach target trust within `B`. Within one session, the runtime allocates `B` to maximize the expected probability of a verifier-confirmed `SolutionPackage`. The standard reporting view is the **solves-vs-budget curve** (verified solve rate as `B` grows). The concrete model/dataset/budget eval harness lives in `PHASES.md`.

### 1.2 Primary Design Goal
Stable long-horizon **propose-evaluate-revise** reasoning: verifiers, tools, memory, skills, sandboxes, artifacts, and trajectory extraction must work together as one system under large budgets.

### 1.3 MVP Wedge
The Phase 0 MVP is a **benchmark-grade verified reasoning harness** focused on:

- Lean / formal mathematics
- Scientific Python
- Terminal / code tasks

This wedge is narrow, verifiable, benchmarkable, useful for researchers, and able to produce training trajectories. It directly supports the medium-term benchmark goals: HLE, FrontierMath, ArXivLean, and Terminal-Bench.

Phase 0 proves the loop on curated/smoke benchmark slices and reused terminal benchmarks. Full HLE, FrontierMath, ArXivLean, and broader benchmark-grade integrations are Phase 1.

**The MVP must prove one thing**: AlphaApollo achieves a higher **verified solve rate at the same fixed compute budget** than a simpler agent harness on the selected task slice (i.e. it dominates the baseline on the solves-vs-budget curve).

### 1.4 Design Principles
1. **Program-first, not chat-first**: a ProblemSession is an executable scientific program.
2. **Verifier-first, not answer-first**: models generate candidates; verifiers define progress.
3. **Witness-oriented generation**: serious claims should produce checkable artifacts.
4. **Maximize verified solves under a fixed budget**: budget is a hard constraint, verifier-confirmed solve count is the objective; cost, trust, and progress are visible to the runtime so it can allocate the fixed budget well.
5. **Adaptive scaling, not blind best-of-N**: allocate compute using verifier signals and marginal value.
6. **Cheap filters before expensive truth**: LLM critique → executable checks → formal verification → replication.
7. **Exploit redundancy and locality**: cache, batch, deduplicate, and preserve branch locality.
8. **Heterogeneity is normal**: different subtasks use different models, tools, hardware, and sandboxes.
9. **Failure is first-class**: branches, tools, judges, benchmarks, and memory can fail or become contaminated.
10. **Separate reasoning, training, and evaluation**: the three runtimes must remain decoupled.

---

## 2. Architecture Overview

### 2.1 Layered Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Interface Layer        Terminal UI · Trajectory Inspector · Steering UI   │  P0 basic / P1
├─────────────────────────────────────────────────────────────────────────┤
│ ProblemSession Layer   ProblemSpec · ProgramGraph · BranchState ·         │  P0
│                        Workspace · SolutionPackage                        │
├─────────────────────────────────────────────────────────────────────────┤
│ Reasoning Layer        propose-evaluate-revise loop · Orchestration       │  P0
│  (Scientific)          (propose/critique/compare) · SolutionPackageBuilder│
│                        [HypothesisManager · ClaimGraph → P2]              │
├──────────────────────────────┬──────────────────────────────────────────┤
│ Runtime Optimization Layer   │ Verification Layer                         │  P0
│  ScientificRunManager        │  VerifierGraph (layered, 5 trust levels)   │
│  ├ branch scheduler          │  ├ weak (LLM judges)                       │
│  ├ model/tool/sandbox sched  │  ├ executable (tests/code)                 │
│  ├ budget allocator          │  ├ scientific (numeric/dim/stat) [P1]      │
│  ├ cache/locality            │  ├ formal (Lean4/SMT)                      │
│  ├ session checkpoint/recovery│  └ meta (consistency/provenance/contam)   │
│  ├ ModelRouter · ResourceRtr │  [VerifierLab · ReplicationManager → P2]   │
│  └ ProgressEstimator         │                                            │
├──────────────────────────────┴──────────────────────────────────────────┤
│ Execution Layer        SandboxManager · ToolRegistry · WorkspaceSnapshotter│  P0
│                        · ArtifactStore   [ProblemEnvironmentBuilder → P2] │
├─────────────────────────────────────────────────────────────────────────┤
│ Memory & Retrieval     ScientificMemory · Trajectory/Skill/Artifact       │  P1
│                        Retriever · ProvenanceGraph · ContamPolicyEngine   │
├──────────────────────────────┬──────────────────────────────────────────┤
│ Training Layer               │ Evaluation Layer                           │  P0: trajectory
│  TrajectoryStore (typed)     │  BenchmarkAdapter · EvaluationRuntime      │  store+adapters
│  TrajectoryDistiller [P1]    │  PrivateEvalMode · ValidityChecklist       │
│  SkillExtractor [P1]         │  [LiveBenchmarkMode → P2]                  │
│  RL/SFT Export → trainer/    │                                            │
├──────────────────────────────┴──────────────────────────────────────────┤
│ Foundation             alphaapollo/trainer/ (verl extension layer) ·       │  P0
│                        registries · core/ (v2 envs/tools)                 │
└─────────────────────────────────────────────────────────────────────────┘
        ▲ All new layers live under alphaapollo/. third_party/verl/ is read-only. ▲
```

### 2.2 Data-Flow Spine

```
ProblemSpec ──▶ ProblemSession ──▶ ProgramGraph ──▶ Branches
                                                      │  each branch:
                                                      ▼
                          ┌───── propose ──▶ evaluate ──▶ revise ─────┐
                          │   (model+tools)  (VerifierGraph) (repair)  │  loop until
                          │        │              │            │       │  verified / budget
                          ▼        ▼              ▼            ▼        │
                     TrajectoryEvent(typed) ─────────────────────────────▶ TrajectoryStore
                          │        │              │                       (training-ready)
                     ToolCallRecord  VerifierResult  CostProgressRecord
                          │              │              │
                          ▼              ▼              ▼
                     ArtifactStore   trust-level    ScientificRunManager
                                      promotion      (allocates fixed budget B
                                          │           to maximize verified solves)
                                          ▼
                                   SolutionPackage  ──▶ SolutionPackageBuilder
```

`ScientificRunManager` schedules **branches** with cost, progress, cache, checkpoint, and verifier state. It does not schedule stateless model requests. `TrajectoryEvent` is the bus connecting reasoning to training.

### 2.3 Proposed Package Layout

All new packages live under `alphaapollo/`. New v3 packages (to build) sit alongside the packages that already exist post-migration (reuse, do not recreate).

```
alphaapollo/
# ── New v3 packages to build ─────────────────────────────────────────────────────────────────
├── schema/         # Shared Pydantic data contracts and JSON Schema export                         [New, P0]
├── session/        # ProblemSession layer: spec, program_graph, branch_state, workspace, package   [New, P0]
├── reasoning/      # propose-evaluate-revise loop + orchestration hooks                            [New/Extend evo, P0]
├── runmanager/     # ScientificRunManager: schedulers, budget, session checkpoints, router         [New, P0]
├── verifiers/      # VerifierGraph + verifier implementations                                      [New/Extend, P0]
├── execution/      # SandboxManager, ToolRegistry, WorkspaceSnapshotter, ArtifactStore              [Extend, P0]
├── trajectory/     # TrajectoryStore, TrajectoryDistiller, SkillExtractor                           [New/Extend, P0 store→P1 rest]
├── memory/         # ScientificMemory, retrievers, ProvenanceGraph, ContaminationPolicyEngine       [Extend, P1]
├── skills/         # Skill registry + SkillOpt                                                      [New, P1]
├── registries/     # model/dataset/experiment registries                                            [New, P0 minimal]
├── eval/           # BenchmarkLab, BenchmarkAdapter, EvaluationRuntime, ValidityChecklist           [New/Extend, P0 adapters→P1]
├── ui/             # Terminal UI, Trajectory Inspector, Steering UI                                 [New, P0 minimal→P1]
# ── Already exist post-migration (reuse / extend) ─────────────────────────────────────────────
├── trainer/        # EXISTS: AlphaApolloRayPPOTrainer(RayPPOTrainer), task_runner(TaskRunner),      [Reuse/Extend]
│                   #         main_ppo/main_sft/main_generation, codapo.py, metrics, baseline_capture,
│                   #         drift_check, configs/  — verl extension layer, imports `from verl` [PUB] only
├── reward_model/   # EXISTS: ScalarRewardModel (verl-independent) — weak-verifier / RM signal       [Reuse]
├── research/       # EXISTS: CLI-sandbox + benchmark infra (SandboxManager/adapter source)          [Reuse/Extend]
├── workflows/      # EXISTS: thin rl/sft/test/evo CLI wrappers over trainer entry points            [Reuse]
├── data_preprocess/# EXISTS: dataset preparation modules                                            [Reuse]
└── core/           # EXISTS: environments, generation(evolving, multi_turn_rollout, api), tools,    [Reuse]
                    #         reward_manager — embedded verl REMOVED, __init__ monkey-patches CLEARED
```

> **Naming gotcha**: there are two `tools` directories. `alphaapollo/core/tools/` is the **tool framework** (`BaseTool`, `manager.py`, python/rag/verify) — the source for `execution/ToolRegistry` (§4.5). `alphaapollo/tools/` is a small **reward-model shim** (`rm_judge_hook`, `scalar_rm_worker`) and is unrelated to the tool framework. Tests live in the top-level `tests/` tree, not under each package.

---

## 3. Core Data Contracts

> Shared schemas live in `alphaapollo/schema/`. Phase 0 uses **Pydantic BaseModel + JSON Schema export** to prevent cross-module contract drift. Field types below are design-level and can be refined during implementation.

Identifier convention: `XxxId` is a stable opaque identifier string. `XxxRef` is a resolvable reference object that contains at least `id: XxxId` plus optional location/version/hash metadata. Cross-object fields should use `XxxRef` when the consumer needs to load, inspect, or verify the referenced object.

### 3.1 ComponentSpec

All major components, including agents, tools, verifiers, routers, memory, skills, benchmark adapters, and environments, derive from a common spec.

```
ComponentSpec
├── id: str
├── input_schema: JSONSchema
├── output_schema: JSONSchema
├── allowed_tools: list[str]
├── required_sandbox: SandboxSpec | None
├── cost_model: CostModel
├── latency_model: LatencyModel
├── trust_level: int (0..4)
├── failure_modes: list[str]
├── logging_policy: enum
├── verifier_relationship: str
├── contamination_policy: enum
└── reproducibility_requirements: dict
```

Derived specs: `ToolSpec`, `VerifierSpec`, `AgentSpec`, `RouterSpec`, `MemorySpec`, `SkillSpec`, `BenchmarkAdapterSpec`, and `EnvironmentSpec`.

### 3.2 ProblemSpec and ProblemSession

```
ProblemSpec
├── problem_statement: str
├── domain: enum(math/physics/bio/code/...)
├── constraints: list[str]
├── assumptions: list[str]
├── allowed_tools: list[str]
├── budget: Budget
├── success_criteria: list[str]
└── verifier_config: VerifierGraphConfig

ProblemSession
├── id: str
├── created_at: datetime
├── spec: ProblemSpec
├── program_graph: ProgramGraph
├── branches: list[BranchState]
├── workspace: Workspace
├── memory_context: MemoryContext
├── checkpoints: list[Checkpoint]
├── cost: CostProgressRecord
├── trajectory_ref: TrajectoryRef
└── solution_package: SolutionPackage | None
```

Runtime decision: `ProblemSession` is a persistable object driven by a `SessionRunner` service. All state is serializable to support checkpoint, rollback, resume, and replay. Phase 0 runs in a local process; distributed execution is an interface-only concern until P2.

### 3.3 ProgramGraph and BranchState

```
ProgramGraph
├── nodes: list[ProgramNode]
│   # node types: propose / tool_call / verify / critique / compare /
│   #             human_steer / decompose
├── edges: list[Edge]
└── entry_node_id / exit_node_ids

BranchState
├── branch_id: str
├── parent_id: str | None
├── current_context_ref: str | None
├── active_sandbox: SandboxHandle | None
├── pending_tool_call: ToolCall | None
├── expected_next: NodeId
├── verifier_dependency: VerifierId | None
├── artifact_deps: list[ArtifactRef]
├── priority: float
├── cost_so_far: CostProgressRecord
├── est_value_of_continuation: float   # ProgressEstimator: expected marginal solve probability per unit budget
├── trust_level: int (0..4)
└── status: enum(active/checkpointed/pruned/verified/failed)
```

`RunManager` reads `BranchState` to implement KV/cache preservation, prefix reuse, branch batching, checkpointing, verifier-aware promotion, stale-branch pruning, and locality-aware scheduling.

### 3.4 VerifierGraph and VerifierResult

```
VerifierGraph (layered, cheap→expensive)
├── weak        : LLM judges / critique / rubric             → trust 1
├── executable  : unit/hidden/terminal tests, code execution → trust 2
├── scientific  : numeric simulation / dimensional / stats   → trust 2-3 [P1]
├── formal      : Lean4 compiler / SMT / symbolic equivalence→ trust 3
└── meta        : consistency / provenance / contamination /
                  independent reproduction                   → trust 4 [P2 for reproduction]

VerifierResult
├── verifier_id: str
├── layer: enum
├── trust_level: int
├── verdict: enum(pass/fail/inconclusive)
├── score: float
├── witness: ArtifactRef | None
├── cost: CostProgressRecord
├── false_positive_risk: float
└── details: dict
```

Trust levels:

- `0`: unverified
- `1`: LLM critique
- `2`: executable verification
- `3`: formal or symbolic verification
- `4`: independently reproduced

Composition semantics: `VerifierGraph` executes cheap-to-expensive. A branch's `trust_level` is the highest layer it passes. `SolutionPackage.confidence` is derived from the highest trust level plus meta-verifier signals. `VerifierGraphConfig` supports AND, OR, and weighted composition.

### 3.5 SolutionPackage

```
SolutionPackage
├── final_answer: str
├── reasoning_summary: str
├── proof_or_derivation: str | None
├── executable_evidence: list[ArtifactRef]
├── code: ArtifactRef | None
├── formal_proof: ArtifactRef | None
├── experiment: ArtifactRef | None
├── verifier_results: list[VerifierResult]
├── trust_level: int (0..4)
├── assumptions: list[str]
├── limitations: list[str]
├── artifacts: list[ArtifactRef]
├── reproducibility_instructions: str
├── trajectory_summary: TrajectoryRef
└── confidence: float
```

### 3.6 TrajectoryEvent

`TrajectoryEvent` is a typed learning object, not a chat log.

```
TrajectoryEvent
├── type: enum(
│     ProblemUnderstood, ProblemDecomposed, HypothesisCreated, EvidenceAdded,
│     ClaimVerified, ToolCalled, ToolFailed, BranchForked, BranchPruned,
│     VerifierPassed, VerifierFailed, AssumptionChanged, SkillApplied,
│     ArtifactGenerated, HumanIntervened, SolutionPackaged
│   )
├── event_id: str
├── session_id: str
├── branch_id: str | None
├── timestamp: datetime
├── payload: dict
├── cost_delta: CostProgressRecord
└── provenance: ProvenanceRef
```

`TrajectoryStore` responsibilities:

- normalize
- filter
- label failures
- deduplicate
- attach contamination flags
- mark training eligibility
- export to SFT, process supervision, RL, skill extraction, reward-model training, and benchmark-candidate formats

### 3.7 CostProgressRecord

```
CostProgressRecord
├── tokens: int
├── reasoning_tokens: int
├── wall_clock_s: float
├── gpu_s: float
├── cpu_s: float
├── tool_calls: int
├── verifier_calls: int
├── sandbox_time_s: float
├── cache_hits: int
├── artifacts_produced: int
├── trust_level_improvement: int
├── branch_progress_score: float
└── budget_consumed_fraction: float    # spend against the session's fixed budget B (constraint tracking)
```

### 3.8 Supporting Records

```
ToolCallRecord {
  tool_id, args, sandbox, stdout, stderr, exit_code, fs_diff, artifacts, cost
}

Artifact {
  id, type, content_ref, hash, provenance, contamination_flags, created_by
}

Skill {
  name, domain, description, preconditions, tool_requirements, procedure,
  examples, verifier, failure_modes, performance_stats, version, update_history
}

Budget {
  max_dollars, max_wall_clock, max_gpu_s, max_tool_calls, per_branch_caps
}

Checkpoint {
  session_snapshot_ref, branch_snapshots, workspace_snapshot, timestamp
}
```

---

## 4. Module Catalog

Each row lists module, responsibility, public interface, status, v2 mapping, owner, and phase. Owners are placeholders until the team assigns concrete people.

### 4.1 ProblemSession Layer `alphaapollo/session/`

| Module | Responsibility | Public Interface | Status | v2 Mapping | Owner | Phase |
|---|---|---|---|---|---|---|
| `ProblemSpec/Session` | Top-level abstraction; aggregates all session state; serializable | `Session.create(spec)`, `.checkpoint()`, `.resume()`, `.to_solution_package()` | New | — | _TBD_ | P0 |
| `ProgramGraph` | Executable graph of nodes, edges, and control flow | `.add_node()`, `.next(branch)`, `.fork()` | New | — | _TBD_ | P0 |
| `BranchState` | Branch runtime state: cache, cost, trust, value | `.snapshot()`, `.restore()` | New | — | _TBD_ | P0 |
| `Workspace` | Persistent workspace plus standard files: `PROBLEM.md`, `AGENTS.md`, `SOUL.md`, `TOOLS.md` | `.path()`, `.write_std_files()` | Extend | `.agent-context/`, sandbox cwd | _TBD_ | P0 |
| `SolutionPackageBuilder` | Builds final package from trajectory and verifier outputs | `.build(session) -> SolutionPackage` | New | — | _TBD_ | P0 |

### 4.2 Reasoning Layer `alphaapollo/reasoning/`

| Module | Responsibility | Public Interface | Status | v2 Mapping | Owner | Phase |
|---|---|---|---|---|---|---|
| `ProposeEvaluateReviseLoop` | Primary control loop: generate → verify → repair | `.run(branch, budget) -> BranchResult` | New/Extend | `generation/evolving/` | _TBD_ | P0 |
| `Orchestrator` | propose/critique/compare agent graph | `.step(graph_node, branches)` | New/Extend | evolving policy-verifier loop | _TBD_ | P0 single-loop hooks / P1 multi-agent |
| `HypothesisManager` / `ClaimGraph` | Scientific object model | — | New | — | _TBD_ | P2 |

### 4.3 Runtime Optimization Layer `alphaapollo/runmanager/`

| Module | Responsibility | Public Interface | Status | v2 Mapping | Owner | Phase |
|---|---|---|---|---|---|---|
| `ScientificRunManager` | Central scheduler; allocates the fixed budget B to maximize expected verified solves | `.submit(session)`, `.schedule()`, `.tick()` | New | partial reuse from Ray serving | _TBD_ | P0 |
| `BranchScheduler` | Schedules branches, not requests; adaptive branching | `.pick_next()`, `.prune_stale()`, `.promote()` | New | — | _TBD_ | P0 |
| `BudgetAllocator` | Budget accounting and allocation | `.charge()`, `.remaining()`, `.allocate(branch)` | New | — | _TBD_ | P0 |
| `ProgressEstimator` | Estimates branch marginal value and difficulty | `.estimate(branch) -> float` | New | — | _TBD_ | P0 heuristic / P1 |
| `ModelRouter` | Routes subtasks to heterogeneous models | `.route(task) -> ModelHandle` | New | `utils/ray_serve_llm`, `api_generation` | _TBD_ | P0 basic |
| `CacheManager` / `LocalityOptimizer` | KV/prefix reuse and branch locality | `.retain()`, `.lookup()` | New | — | _TBD_ | P0 basic / P1 |
| `SessionCheckpointManager` / `FailureRecovery` | Checkpoint, rollback, and recovery for ProblemSession and BranchState | `.checkpoint_session()`, `.restore_session()`, `.rollback_branch()` | New | — | _TBD_ | P0 |

### 4.4 Verification Layer `alphaapollo/verifiers/`

| Module | Responsibility | Public Interface | Status | v2 Mapping | Owner | Phase |
|---|---|---|---|---|---|---|
| `VerifierGraph` | Layered cheap-to-expensive verification | `.verify(candidate, config) -> list[VerifierResult]` | New | — | _TBD_ | P0 |
| `FormalVerifier (Lean4/SMT)` | Trust 3 formal verification | `VerifierSpec` implementation | New/Extend | `tools/informalmath_verify` | _TBD_ | P0 |
| `ExecutableVerifier` | Trust 2 tests and code execution | `VerifierSpec` implementation | Extend | sandbox tests | _TBD_ | P0 |
| `WeakVerifier (LLM judge)` | Trust 1 critique or rubric judge | `VerifierSpec` implementation | New | `reward_model/scalar_rm.py`, `tools/rm_judge_hook.py` (scalar RM signal) | _TBD_ | P0 |
| `ScientificVerifier` | Numeric, dimensional, statistical checks | `VerifierSpec` implementation | New | — | _TBD_ | P1 |
| `MetaVerifier` | Consistency, provenance, contamination checks | `.check(session)` | New | — | _TBD_ | P1 |
| `ReplicationManager` | Trust 4 independent reproduction | — | New | — | _TBD_ | P2 |

### 4.5 Execution Layer `alphaapollo/execution/`

| Module | Responsibility | Public Interface | Status | v2 Mapping | Owner | Phase |
|---|---|---|---|---|---|---|
| `SandboxManager` | Unified CLI sandbox for Docker, Python, Lean | `.acquire(spec) -> SandboxHandle`, `.exec()` | Extend | `research/sandbox/CLISandboxEnv` | _TBD_ | P0 |
| `ToolRegistry` | Tool registration and discovery through YAML + ToolSpec | `.register()`, `.get(id)`, `.list()` | Extend | `core/tools/manager.py`, registry YAML | _TBD_ | P0 |
| `ArtifactStore` | Artifact storage, hash, and provenance | `.put()`, `.get()`, `.ref()` | New | — | _TBD_ | P0 |
| `WorkspaceSnapshotter` | Filesystem/workspace snapshots used by session checkpoints | `.snapshot_workspace()`, `.restore_workspace()` | New | — | _TBD_ | P0 |

### 4.6 Trajectory / Training Layer `alphaapollo/trajectory/` + `alphaapollo/trainer/`

| Module | Responsibility | Public Interface | Status | v2 Mapping | Owner | Phase |
|---|---|---|---|---|---|---|
| `TrajectoryStore` | Persist typed events and mark training eligibility | `.append(event)`, `.export(format)` | New/Extend | RL rollout structures | _TBD_ | P0 |
| `TrajectoryDistiller` | Clean, deduplicate, label failures, produce RM data | `.distill() -> Dataset` | New | — | _TBD_ | P1 |
| `SkillExtractor` | Extract skills from successful trajectories | `.extract() -> list[Skill]` | New | — | _TBD_ | P1 |
| `RL/SFT Export → trainer/` | Feed the training layer | `.to_rl_dataset()`, `.to_sft_dataset()` | New (Extend) | consumed by `trainer/main_ppo`, `main_sft`; `workflows/{rl,sft}` wrappers | _TBD_ | P0 interface / P1 |
| `AlphaApolloRayPPOTrainer` and related classes | verl extension training (already landed) | `trainer/main_ppo`, `main_sft`, `main_generation` (Hydra entries) | **Exists** (Reuse/Extend) | `alphaapollo/trainer/` — `trainer.py`, `task_runner.py`, `algos.py`, `codapo.py`, `metrics.py` | _TBD_ | done; extend in P1 |

### 4.7 Memory & Retrieval `alphaapollo/memory/`

| Module | Responsibility | Status | v2 Mapping | Phase |
|---|---|---|---|---|
| `ScientificMemory` | Provenance-aware memory using local DB / mem0-style backend | Extend | `core/environments/memory/`, `tools/rag` | P1 |
| `Trajectory/Skill/ArtifactRetriever` | Retrieval over trajectories, skills, artifacts | Extend | RAG | P1 |
| `ProvenanceGraph` | Source, trust, and contamination tracking | New | — | P1 |
| `ContaminationPolicyEngine` | no-memory zones and benchmark isolation; P0 is a minimal policy switch, P1 adds provenance-aware checks | New | — | P0 minimal switch / P1 |

### 4.8 Evaluation Layer `alphaapollo/eval/`

| Module | Responsibility | Status | v2 Mapping | Phase |
|---|---|---|---|---|
| `BenchmarkAdapter` + `ValidityChecklist` | 2–3 adapters; prefer TerminalBench/PinchBench reuse plus curated Lean/Python smoke sets; full HLE/FrontierMath/ArXivLean integration moves to P1 | New/Extend | `research/sandbox/benchmarks/`, `api_generation` | P0 |
| `EvaluationRuntime` | frozen agent, fixed budget, no memory, hidden tests | New/Extend | `workflows/test` | P0 |
| `BenchmarkLab` / `LiveBenchmarkMode` | Benchmark laboratory | New | — | P1/P2 |
| `AlphaDianaIntegration` | Evaluate AlphaApollo as one candidate agent inside AlphaDiana | New | — | P1 |

### 4.9 Interface Layer `alphaapollo/ui/`

| Module | Responsibility | Status | Phase |
|---|---|---|---|
| `Terminal UI` | Claude Code / Codex-like CLI for driving ProblemSession | New | P0 minimal / P1 |
| `Trajectory Inspector` | Inspect typed trajectory and branch tree | New | P0 minimal / P1 |
| `Human Steering UI` | Expert intervention recorded in trajectory and provenance | New | P1 |

### 4.10 Foundation `alphaapollo/registries/` + `core/`

| Module | Responsibility | Status | Phase |
|---|---|---|---|
| `Model/Dataset/Experiment Registry` | Minimal registry: path, metadata, hash | New | P0 minimal |
| `core/` | Existing v2 environments, tools, generation, reward_manager | Reuse | — |

### 4.11 Recommended Owner Boundaries

The HLD does not know concrete team member names. Before implementation, assign owner roles using the table below.

| Owner Role | Modules | Review Focus |
|---|---|---|
| Schema owner | `alphaapollo/schema/` | Field compatibility, JSON serialization, cross-module import boundaries |
| Session/runtime owner | `session/`, `reasoning/` | ProblemSession lifecycle, ProgramGraph/BranchState state machine, resume/replay |
| Execution owner | `execution/`, v2 sandbox/tool adaptation | Docker/Python/Lean sandbox, ToolRegistry, workspace/fs diff, security boundaries |
| Verification owner | `verifiers/` | VerifierSpec, VerifierGraph composition, trust levels, witness artifacts |
| RunManager owner | `runmanager/` | Branch scheduling, budget/cost, session checkpoint/rollback, progress estimator |
| Trajectory/training owner | `trajectory/`, `trainer/` export | Typed events, training eligibility, RL/SFT export, verl boundary |
| Evaluation owner | `eval/`, adapters | Frozen/no-memory eval, benchmark validity, baseline comparison |
| UI/inspection owner | `ui/` | Terminal flow, trajectory inspector, human steering audit trail |

---

## 5. Control Flows and Lifecycle

> §5.1–5.5 describe the control flows in prose. §5.6–5.8 give a concrete, hookable **ProblemSession lifecycle**: one ordered event diagram (§5.6), categorized event tables (§5.7), and handler semantics plus the lifecycle→TrajectoryEvent mapping (§5.8). The lifecycle events are the runtime extension surface — every `*Spec` component in §6 can subscribe to them, and a defined subset emits the immutable `TrajectoryEvent` records from §3.6.

### 5.1 Long-Horizon Propose-Evaluate-Revise

```
1. SessionRunner reads the ProgramGraph entry node and creates initial branches.
2. loop until target trust level is reached or budget is exhausted:
   a. RunManager.schedule():
      spend the remaining budget on the branch(es) with the highest expected
      marginal probability of reaching a verifier-confirmed solution.
   b. PROPOSE:
      ModelRouter chooses model; candidate generation may call tools through SandboxManager.
      Every action emits TrajectoryEvent and updates CostProgressRecord.
   c. EVALUATE:
      VerifierGraph.verify() runs cheap-to-expensive.
      VerifierResult and trust_level are returned.
      Witness artifacts are written to ArtifactStore.
   d. REVISE:
      If target trust is not reached, generate a repair from verifier feedback.
      The repair may fork a new branch.
   e. RunManager updates branch priority/value, prunes stale branches,
      promotes high-trust branches, and checkpoints when needed.
3. SolutionPackageBuilder.build() creates SolutionPackage with trust level,
   confidence, verifier results, artifacts, and reproduction instructions.
```

Termination conditions:

- target trust level reached
- budget exhausted
- ProgressEstimator reports marginal value below threshold

The loop is adaptive, not fixed best-of-N.

### 5.2 Branch Scheduling

Each RunManager tick reads `BranchState.{cost_so_far, est_value, trust_level, cache_state}` and solves a practical scheduling objective:

```
maximize   E[# problems solved correctly (verifier-confirmed)]
subject to total compute ≤ fixed budget B   (+ fairness, latency)
```

In practice the scheduler allocates each next unit of budget to the branch with the highest expected marginal solve probability, stopping when `B` is consumed. It may preserve KV/prefix caches, batch branches with shared prefixes, and prune stale branches.

### 5.3 Layered Verification

Verification runs from cheap to expensive:

```
weak(LLM) → executable(tests) → scientific(numeric) → formal(Lean/SMT) → meta(provenance/contamination)
```

If a layer fails and the failure is not repairable, the candidate should not proceed to more expensive layers. Higher verified layers produce higher trust levels.

### 5.4 Trajectory Capture

Every action, verifier call, branch fork/prune, artifact generation, and human intervention emits a `TrajectoryEvent` into `TrajectoryStore`. Events carry contamination flags and training eligibility. This is the only reasoning-to-training bus.

### 5.5 Human Steering

Expert intervention through the Steering UI emits a `HumanIntervened` event with provenance. The event is injected into the ProgramGraph as a node. Replay can audit or reproduce the intervention.

### 5.6 ProblemSession Lifecycle Diagram

A `ProblemSession` is an executable program (§3.2). Its run is a fixed sequence of **lifecycle events** that extensions hook into. The diagram below is the authoritative ordering; `{...}` shows the event payload, and inline notes show what a handler may do.

```
ProblemSession opens
  │
  ├─► session_open { reason: "new" | "resume" | "fork", spec: ProblemSpec }
  └─► registry_discover { reason: "open" }     # tools, verifiers, skills, adapters via *Spec / YAML
      │
      ▼
run_start { session_id, budget: Budget }
  │
  ├─► program_graph entry → branch_create (one or more initial branches)
  │
  │   ┌─── schedule loop · RunManager · repeats until verified@target OR budget exhausted ───┐
  │   │                                                                                       │
  │   ├─► schedule_tick { active_branches, budget_remaining }   # BranchScheduler picks branch(es)
  │   │                                                                                       │
  │   │   ┌─── per scheduled branch: PROPOSE → EVALUATE → REVISE ───┐                         │
  │   │   │                                                          │                        │
  │   │   ├─► branch_before_step { branch: BranchState }   (can skip / pause / prune)         │
  │   │   │                                                          │                        │
  │   │   │   PROPOSE                                                │                        │
  │   │   │     ├─► memory_retrieve { query, zone }        (can modify / deny context)        │
  │   │   │     ├─► propose_start { branch, context }                │                        │
  │   │   │     ├─► model_route { task } → ModelHandle     (can override model)               │
  │   │   │     ├─► before_model_request { payload }       (inspect / replace)                │
  │   │   │     ├─► after_model_response { status, usage }           │                        │
  │   │   │     │     candidate may call tools:                      │                        │
  │   │   │     │       ├─► tool_before { call: ToolCall }  (can BLOCK)                        │
  │   │   │     │       ├─► tool_exec_start / _update / _end          │                       │
  │   │   │     │       └─► tool_result { record: ToolCallRecord } (can modify)               │
  │   │   │     └─► propose_end { candidate }                        │                        │
  │   │   │                                                          │                        │
  │   │   │   EVALUATE · VerifierGraph cheap→expensive               │                        │
  │   │   │     ├─► verify_start { candidate, config: VerifierGraphConfig }                    │
  │   │   │     │     for each layer weak→executable→scientific→formal→meta:                   │
  │   │   │     │       ├─► before_verifier { layer }      (can skip / reorder)               │
  │   │   │     │       └─► verifier_result { result: VerifierResult }  (can annotate)        │
  │   │   │     ├─► trust_promote { old_level, new_level } # branch trust raised               │
  │   │   │     └─► verify_end { verdict, trust_level, witness: ArtifactRef }                  │
  │   │   │                                                          │                        │
  │   │   │   REVISE · only if trust < target AND repairable          │                       │
  │   │   │     ├─► revise_start { failure: VerifierResult }         │                        │
  │   │   │     ├─► revise_plan { strategy }               (can modify; may fork)             │
  │   │   │     └─► revise_end { next_action | fork }                │                        │
  │   │   │                                                          │                        │
  │   │   ├─► budget_charge { cost_delta: CostProgressRecord }   # session/branch cost updated │
  │   │   └─► branch_step_end { branch, progress_score }            │                         │
  │   │                                                                                        │
  │   ├─► branch_fork / branch_prune / branch_promote          # scheduler decisions           │
  │   ├─► session_checkpoint { checkpoint: Checkpoint }        (periodic / on demand)          │
  │   └─► budget_threshold / budget_exhausted                  (can HALT run)                  │
  │                                                                                            │
  └─► run_end { reason: "verified" | "budget" | "low_marginal_value" }
      │
      ├─► solution_build { session } → SolutionPackage         # SolutionPackageBuilder
      └─► solution_finalize { package: SolutionPackage }       (can attach repro / sign)

resume / fork ────────────────────────────────────────────────────────────────
  ├─► session_before_fork { entry_id, position: "before" | "at" }   (can CANCEL)
  ├─► session_checkpoint
  └─► session_open { reason: "fork", previous_session_file }

rollback to a checkpoint ──────────────────────────────────────────────────────
  ├─► session_before_rollback { checkpoint }                        (can CANCEL)
  └─► session_rollback { checkpoint }

human steering · may fire at any point during the schedule loop ────────────────
  ├─► steer_request { intent, target_branch }                       (can CANCEL)
  └─► steer_apply { intervention }     # emits HumanIntervened, written to ProvenanceGraph

close / exit ──────────────────────────────────────────────────────────────────
  └─► session_close { reason }         # flush TrajectoryStore, release sandboxes
```

### 5.7 Lifecycle Event Reference

Events are grouped by domain. `Handler` column: **observe** = no return / read-only; **veto** = may cancel/block/skip; **patch** = may mutate named payload fields; **override** = may replace the payload wholesale. The last column marks events that emit an immutable `TrajectoryEvent` (§3.6) into `TrajectoryStore`.

#### Session & checkpoint events
| Event | Fires | Payload | Handler | Emits TrajectoryEvent |
|---|---|---|---|---|
| `session_open` | Session loaded for new / resume / fork | `{ reason, spec }` | observe | — |
| `session_checkpoint` | Periodically or on demand during a run | `{ checkpoint }` | observe | — |
| `session_before_fork` | Before `/fork` or `/clone` | `{ entry_id, position }` | veto | — |
| `session_before_rollback` | Before rolling back to a checkpoint | `{ checkpoint }` | veto | — |
| `session_rollback` | After rollback applied | `{ checkpoint }` | observe | — |
| `session_close` | Before teardown (flush + release) | `{ reason }` | observe | `SolutionPackaged` if finalized |

#### Discovery events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `registry_discover` | After `session_open`; components advertise themselves | `{ reason }` → contributes `ToolSpec[] / VerifierSpec[] / SkillSpec[] / BenchmarkAdapterSpec[]` | override (returns spec lists) | — |

#### Run & schedule events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `run_start` | A ProblemSpec begins execution | `{ session_id, budget }` | observe | `ProblemUnderstood` |
| `schedule_tick` | Each RunManager scheduling decision | `{ active_branches, budget_remaining }` | patch (priorities) | — |
| `run_end` | Run terminates | `{ reason }` | observe | — |

#### Branch events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `branch_create` | A branch is instantiated | `{ branch }` | observe | `ProblemDecomposed` (on split) |
| `branch_before_step` | Before a branch is advanced | `{ branch }` | veto (skip/pause/prune) | — |
| `branch_step_end` | After one propose-evaluate-revise step | `{ branch, progress_score }` | observe | — |
| `branch_fork` | Scheduler/revise forks a branch | `{ parent, child }` | observe | `BranchForked` |
| `branch_prune` | Stale/low-value branch dropped | `{ branch, reason }` | veto | `BranchPruned` |
| `branch_promote` | High-trust branch prioritized | `{ branch, old, new }` | observe | — |

#### Propose & model events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `memory_retrieve` | Before generation, fetch context | `{ query, zone }` | patch / veto (contamination) | `EvidenceAdded` |
| `propose_start` | Candidate generation begins | `{ branch, context }` | patch (context) | — |
| `model_route` | ModelRouter picks a model | `{ task }` → `ModelHandle` | override | — |
| `before_model_request` | Payload built, before send | `{ payload }` | override | — |
| `after_model_response` | Response received | `{ status, usage }` | observe | — |
| `propose_end` | Candidate produced | `{ candidate }` | patch | `HypothesisCreated` (optional) |

#### Tool events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `tool_before` | After a tool call is requested, before execute | `{ call }` (mutable) | **veto (block)** / patch | — |
| `tool_exec_start` / `_update` / `_end` | Sandbox execution lifecycle | `{ tool_id, args, partial / result }` | observe | — |
| `tool_result` | Tool finished, before recording | `{ record }` | patch | `ToolCalled` / `ToolFailed` |

#### Verify events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `verify_start` | VerifierGraph invoked on a candidate | `{ candidate, config }` | patch (config) | — |
| `before_verifier` | Before each layer runs | `{ layer }` | veto (skip) / patch (reorder) | — |
| `verifier_result` | A layer returns | `{ result }` | patch (annotate) | `VerifierPassed` / `VerifierFailed` / `ClaimVerified` |
| `trust_promote` | Branch trust level raised | `{ old_level, new_level }` | observe | — |
| `verify_end` | All applicable layers done | `{ verdict, trust_level, witness }` | observe | `ArtifactGenerated` (witness) |

#### Revise events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `revise_start` | Target trust not reached, failure repairable | `{ failure }` | observe | — |
| `revise_plan` | Repair strategy chosen | `{ strategy }` | patch (may fork) | `AssumptionChanged` (optional) |
| `revise_end` | Next action decided | `{ next_action }` | observe | — |

#### Budget events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `budget_charge` | After any cost-incurring step | `{ cost_delta }` | observe | — |
| `budget_threshold` | A budget fraction is crossed | `{ fraction, remaining }` | veto (halt) | — |
| `budget_exhausted` | Budget fully consumed | `{}` | observe | — |

#### Memory, steering & solution events
| Event | Fires | Payload | Handler | Emits |
|---|---|---|---|---|
| `memory_write` | A result is persisted to memory | `{ entry, provenance }` | patch / veto (no-memory zone) | — |
| `steer_request` | Expert requests intervention | `{ intent, target_branch }` | veto | — |
| `steer_apply` | Intervention applied | `{ intervention }` | observe | `HumanIntervened` |
| `solution_build` | Run ended, assembling package | `{ session }` → `SolutionPackage` | patch | — |
| `solution_finalize` | Package sealed | `{ package }` | patch (repro / sign) | `SolutionPackaged` |

> `SkillApplied` is emitted by `propose_start` / `revise_plan` when a `Skill` (§3.8) is invoked; it is not a separate lifecycle event.

### 5.8 Handler Semantics and Skill/Spec Subscription

Handlers are Python callables registered by a `*Spec` component (§6) against an event name. Return value selects the effect:

```python
# observe — read-only; the common case (recording, metrics, inspection)
@hook("verifier_result")
def log_fp_risk(event, ctx):
    ctx.metrics.record(event.result.false_positive_risk)
    return None

# veto — cancel/block/skip; only for events whose Handler column allows it
@hook("tool_before")
def offline_guard(event, ctx):
    if event.call.tool_id == "http_get" and ctx.session.spec.domain != "web":
        return Veto(reason="offline benchmark mode")

# patch — mutate named payload fields (validated against the event schema)
@hook("verify_start")
def force_formal_for_proofs(event, ctx):
    if ctx.session.spec.domain == "math":
        return Patch(config=event.config.with_required_layer("formal"))

# override — replace the payload wholesale; only model_route / before_model_request / registry_discover
@hook("model_route")
def cheap_model_for_critique(event, ctx):
    if event.task.kind == "critique":
        return Override(ctx.models.get("haiku"))
```

Rules:
- **Ordering**: handlers for one event run in registration order; the first `Veto` short-circuits the rest. `Patch`es compose; `Override`s are last-writer-wins and logged.
- **Determinism / replay**: every `veto`/`patch`/`override` that changes execution is recorded in the trajectory provenance so a session replays identically (§1.4 principle 9, §5.5).
- **Failure isolation**: a handler that raises is caught, logged as a `ToolFailed`-style provenance note, and treated as `observe` (it cannot crash the run).
- **`ctx`** exposes read-only `session`, `budget`, `metrics`, `models`, and an abort-aware `ctx.signal` for long async handlers.
- **Phasing**: P0 ships the bold-path events (`run_start`, `schedule_tick`, `branch_*`, `propose_*`, `tool_*`, `verify_*`, `revise_*`, `budget_*`, `solution_*`, `session_open/close/checkpoint`). `memory_*`, `steer_*`, fork/rollback events arrive with their owning modules in P1 (§4.7, §4.9).

---

## 6. Extension Points

Unified extension pattern:

> Write a `*Spec` derived from `ComponentSpec`, implement the required interface, register it through YAML, and optionally subscribe to lifecycle events (§5.7) for cross-cutting behavior (gating, routing, annotation).

| Extension | Steps | Registration Location |
|---|---|---|
| New **Tool** | Implement `BaseTool` + `ToolSpec`, then register in `ToolRegistry` YAML | `core/tools/` + registry YAML |
| New **Verifier** | Implement `VerifierSpec.verify()`, then attach it to a VerifierGraph layer | `verifiers/` + graph config |
| New **Environment/Benchmark** | Implement `BenchmarkAdapter` + `EnvironmentSpec`; follow ValidityChecklist | `eval/` + `core/environments/` |
| New **Skill** | Write a `Skill` object or generate one through SkillExtractor | `skills/` |
| New **Algorithm** | Add algorithm in the `trainer/` extension layer; register via public knob `algorithm.adv_estimator=<name>`; do not modify verl | `alphaapollo/trainer/algos.py` (pattern proven by `codapo.py` → `adv_estimator=codapo`) |
| New **Model** | Register in Model Registry and add ModelRouter rule | `registries/` |

---

## 7. Design Decisions

This section answers the open design questions from `context.md`.

| # | Question | HLD Decision |
|---|---|---|
| 1 | ProblemSession runtime shape | Serializable object + SessionRunner service; Phase 0 local process; all state supports checkpoint/resume |
| 2 | Reasoning/training/evaluation boundaries | `TrajectoryEvent` is the data bus; reasoning produces trajectories, training consumes eligible trajectories, evaluation runs frozen/no-memory; runtimes interact only through stores/registries |
| 3 | VerifierGraph semantics | Layered cheap-to-expensive; trust_level equals highest passed layer; confidence derives from highest trust + meta-verifier; config supports AND/OR/weighted composition |
| 4 | Long-horizon loop | §5.1 state machine; BudgetAllocator tracks spend; ProgressEstimator controls adaptive termination; memory/skills enter through retrievers during propose |
| 5 | Distributed RunManager | MVP supports local/single-cluster branch scheduling; `SandboxScheduler`/`ResourceRouter` abstractions are reserved; distributed execution is P2 |
| 6 | ProgramGraph/BranchState | Explicit graph and branch state in §3.3; checkpoint, rollback, and human steering are node types |
| 7 | Extension contracts | §6: ComponentSpec + YAML registration |
| 8 | Trainer interface | `TrajectoryStore.export()` produces RL/SFT datasets for `trainer/`; no verl modification |
| 9 | MVP scope | §8 |
| 10 | Module assignability | §4 provides module boundaries, owner roles, interfaces, and phases |
| 11 | Acceptance metrics | §9 |

---

## 8. MVP Scope Guardrail

### MVP Must Include

ProblemSession, ProgramGraph, SolutionPackage, Docker/Python/Lean sandbox, ToolSpec/ToolCallRecord, layered VerifierGraph, ScientificRunManager + branch scheduler, CostProgressRecord, session checkpoint/rollback, workspace snapshots, ArtifactStore, typed TrajectoryStore, minimal Terminal UI, minimal Trajectory Inspector, 2–3 benchmark adapters, basic ModelRouter, basic cache hierarchy, and basic contamination control via `ContaminationPolicyEngine`.

### MVP Must Not Include Yet

Full multi-agent society, full distributed cluster runtime, full autonomous model training, open-ended scientific discovery, all scientific domains, complex memory marketplace, large-scale benchmark generation, or general-purpose GUI environment.

### MVP Proof Point

On curated/smoke slices for Lean/formal math and scientific Python, plus reused terminal benchmark adapters, AlphaApollo should achieve a higher **verified solve rate at the same fixed compute budget** than a simpler baseline agent harness (i.e. dominate it on the solves-vs-budget curve). Full benchmark integrations move to Phase 1.

---

## 9. Roadmap and Acceptance

> The detailed per-wave breakdown, the **standard real-model evaluation harness** (e.g. Qwen2.5-7B + AIME / miniF2F / Terminal-Bench at a fixed budget), per-phase test settings + metrics, the **performance-tracking ledger**, and per-phase duration estimates live in `PHASES.md`. The summary below is the design-level roadmap.

### Phase 0 — MVP Harness  ·  *est. 10–14 weeks (Waves 0–4)*

**Goal**: Run a ProblemSession end-to-end on three task types through a verified propose-evaluate-revise loop, then report the verified solve rate at a fixed compute budget.

**Dependency graph**:

```
schema(3)
  → session(4.1) + execution(4.5) + verifiers(4.4)
  → reasoning(4.2) + runmanager(4.3)
  → trajectory store(4.6) + eval adapters(4.8)
  → ui(4.9)
```

The `trainer/` extension layer already exists post-migration, so Phase 0 only adds the `TrajectoryStore.export()` → trainer dataset interface; no training-layer migration work is on the Phase 0 critical path.

**Implementation waves for coding agents**:

- **Wave 0 — Contracts**: `alphaapollo/schema/`, Pydantic models, JSON Schema export, schema unit tests.
- **Wave 1 — Execution/verification kernel**: Workspace, SandboxManager, ToolRegistry, ArtifactStore, ExecutableVerifier, FormalVerifier smoke.
- **Wave 2 — Session loop**: ProblemSession, ProgramGraph, BranchState, ProposeEvaluateReviseLoop, TrajectoryStore.
- **Wave 3 — Scheduling/eval**: simple heuristic ScientificRunManager, BudgetAllocator, SessionCheckpointManager, WorkspaceSnapshotter, EvaluationRuntime, 2–3 adapters.
- **Wave 4 — Interfaces/export**: minimal Terminal UI, minimal Trajectory Inspector, SolutionPackage export, RL/SFT export sample.

**Acceptance criteria**:

- [ ] One Lean/math task, one Python task, and one terminal task produce end-to-end SolutionPackages. Trust level is at least 2; formal tasks reach trust level 3.
- [ ] TrajectoryStore emits typed events and exports sample SFT/RL datasets.
- [ ] RunManager allocates the fixed budget to maximize verified solves and supports checkpoint/rollback.
- [ ] 2–3 benchmark adapters plus EvaluationRuntime produce a `verified-solve-rate @ fixed-budget` report (plus the solves-vs-budget curve).
- [ ] Report shows a verified solve rate at the same fixed budget at least as high as the selected baseline harness.
- [ ] All new code lives under `alphaapollo/`; `third_party/verl/` is not modified; the `tests/poc-scaffold/` verl-0.9 regression gate and `tests/trainer/` parity tests pass.

### Phase 1 — Benchmark-Grade Harness + Self-Evolution Foundation  ·  *est. 10–14 weeks*

Scope:

- TrajectoryDistiller
- SkillExtractor and skill system
- full Memory / Provenance / Contamination stack
- ScientificVerifier and MetaVerifier
- BenchmarkLab
- AlphaDiana integration
- Human Steering UI
- learned ModelRouter
- full UI

**Acceptance**: produce reproducible SOTA-track results on selected subsets of HLE, FrontierMath, ArXivLean, and Terminal-Bench. Skill and prompt optimization loops are usable.

### Phase 2 — Scientific Discovery and Distributed Runtime  ·  *est. 2–4 weeks (interface-only)*

Scope is interface-only until long-term work begins:

- HypothesisManager / ClaimGraph
- ReplicationManager for trust level 4
- distributed RunManager
- ProblemEnvironmentBuilder
- domain validators
- autonomous training

---

## 10. Alignment with verl Submodule Baseline

The migration is **landed** (milestone v1.0). The rules below are now invariants every v3 module must preserve, not future work.

- **Read-only submodule**: verl is the pinned submodule at `third_party/verl` (`.gitmodules`). **Never modify it.** It is installed editable *before* AlphaApollo (`pip install -e third_party/verl --no-deps`) so `import verl` resolves to the submodule, never the unrelated PyPI `verl` (pyproject deliberately does not list `verl` as a dependency).
- **Public API only**: AlphaApollo imports verl through its public surface only — `from verl import DataProto`, `verl.trainer.ppo.ray_trainer`, `verl.trainer.main_ppo.TaskRunner`, etc. (each call site is tagged `[PUB]` in `trainer/`). New modules must not reach into verl internals. Drift against the pinned version is tracked by `alphaapollo/trainer/drift_check.py` (+ `DRIFT.md`).
- **Training already integrated**: `alphaapollo/trainer/` extends verl via inheritance/override — `AlphaApolloRayPPOTrainer(RayPPOTrainer)`, `AlphaApolloTaskRunner(TaskRunner)`, `episode.py` reward manager, and CoDaPO as a registered `adv_estimator`. v3 reasoning feeds it only through `TrajectoryStore.export()`; it does not subclass verl further.
- **Upgrading verl** = `git submodule update` + the `tests/poc-scaffold/` GPU-free regression gate (the canonical post-update check) + `tests/trainer/` parity tests. This HLD must not introduce new dependencies on verl internals that would break that gate.

---

## 11. Risks and Tradeoffs

| Risk | Mitigation |
|---|---|
| Scope is too large | Enforce the MVP guardrail in §8; P2 is interface-only |
| Self-evolution remains vague | Start with trajectory cleaning and skill extraction in P1; delay autonomous training to P2 |
| Memory contaminates benchmarks | ContaminationPolicyEngine minimal switch + no-memory zone in P0; EvaluationRuntime isolation; provenance-aware checks move to P1 |
| Multi-agent orchestration adds complexity without gains | MVP uses a single propose-evaluate-revise loop; multi-agent orchestration is added incrementally and must improve the north-star metric |
| UX becomes too complex | Minimal Terminal UI first; steering moves to P1 |
| Scientific discovery is a long-term vision, not an MVP | Keep scientific discovery in P2; MVP is a verified reasoning harness |
| RunManager is a new central component | P0 uses a heuristic ProgressEstimator and simple scheduling; keep interfaces stable before optimizing |

---

## 12. Open for Review

1. Assign concrete owners to the owner roles in §4.11.
2. Choose the exact 2–3 P0 benchmark adapters. Recommendation: reuse TerminalBench/PinchBench for terminal tasks; use curated smoke sets for Lean and Python; integrate full HLE/FrontierMath/ArXivLean in P1.
3. Choose the baseline harness for the verified-solve-rate-at-fixed-budget comparison (e.g. naive best-of-N at the same budget).
4. Decide the P0 ModelRouter strategy: static rules or learned routing.

---

*Derived from `context.md`, `AlphaApollo v3 design.md`, and `verl-submodule-migration-plan.md`. Draft for agent implementation and per-module human review.*
