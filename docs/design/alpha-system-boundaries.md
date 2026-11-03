# RFC: Product Direction and Responsibility Boundaries for AlphaApollo, AlphaDiana, AlphaHebe, and AlphaCore

Status: Proposed, pending discussion and agreement. Created: 2026-10-28. Updated: 2026-11-03.

This document proposes target boundaries for the four systems and a phased migration plan. The proposal has not been implemented. If adopted, Apollo's formal evaluation responsibilities move to Diana and reusable execution mechanisms and generic training infrastructure move to Core. Hebe owns all concrete training algorithms, including SFT, DPO, pretraining, and reinforcement learning (RL), as well as adaptive improvement campaigns. Apollo retains inference and the bindings needed to train or modify an Apollo target. A fixed model-training job uses a Hebe algorithm without starting an adaptive campaign. Publishing this document does not approve every interface change; existing interfaces retain their semantics until compatibility decisions are made.

**Boundary decisions recorded from the 2026-10-29 afternoon discussion:**

1. Interfaces for public/open training and test datasets belong in **Diana**.
2. Apollo's **running data** belongs in **Apollo**: sessions, messages, trajectories, execution observations, tool outputs, and recovery state.
3. Shared **environment, tool, and memory mechanisms** are implemented in **Core**.
4. **Workflow configurations and application-specific required data** stay in their respective systems.

These decisions supersede the earlier proposal to place dataset interfaces in Core. They distinguish mechanism implementation from application policy and data ownership; they do not mark the whole RFC Accepted or any migration complete. Ownership identifies the responsible code/API and lifecycle, not a requirement to commit datasets or runtime artifacts into Git.

**Benchmark ownership clarification:** Concrete benchmark interfaces, implementations, configurations, and evaluation entry points are owned by AlphaDiana. Migrate the corresponding benchmark code, configurations, and entry points from Apollo to Diana. This extends beyond moving dataset access or scoring alone; section 3.8 defines the complete boundary.

**Direction recorded on 2026-10-30:** Develop one personal research product with independently usable Apollo execution, Diana system assessment/diagnosis and research-artifact verification, Hebe adaptive improvement, and Core mechanisms. All four repositories must provide useful, tested MacBook/Mac mini operation with resource-aware configurations; Mac model training is a staged integration target. The immediate priority through **Friday, 2026-11-13** is scoped refactoring across the four repositories, testing/debugging, and Mac adaptation (section 10.1). These requirements do not claim that the capabilities already work or that the full one-to-three-year vision is due in two weeks.

**Interaction ownership decision recorded on 2026-11-02:** All user-facing CLI, GUI, and TUI implementations, including Run/Evaluate/Improve views and the workbench shell, belong in AlphaCore. Separate the application-independent Core foundation from optional interaction applications that compose public backend APIs/providers. Apollo, Diana, and Hebe retain their business logic, programmatic APIs, workflow configurations, and data. This replaces the earlier split of business UI modules across the three systems and the temporary Apollo-hosted shell; sections 7 and 8 define the new layering.

**Training ownership decision expanded on 2026-11-02:** All concrete training algorithms belong in AlphaHebe, including SFT, DPO and other preference optimization, pretraining, distillation, and RL methods such as PPO/GRPO. They call AlphaCore's generic training infrastructure. Hebe owns method semantics, objectives/losses, supervision/admission rules, configuration, and algorithm-specific extensions and tests; Core owns reusable execution and backend adaptation. Every fixed model-training job uses a Hebe algorithm provider without requiring its adaptive campaign. This replaces the earlier RL-only boundary and its SFT/non-RL exceptions. It does not reassign all non-training harness optimization, task-solving search, or generic numerical primitives to Hebe.

## 1. Product direction, responsibilities, and eight usage scenarios

> **Open agents bring frontier science to everyone**

The product is an open-source personal research agent system, with open models as the preferred starting point and useful operation on personal computers as a design requirement. The initial users are individual researchers and technical practitioners working in **math, biology, and robotics**. The long-term ambition is an excellent personal AI system for research and everyday work; the first delivery focuses on research workflows rather than every category of personal automation.

### 1.1 Personal research as the initial product focus

Prioritize a complete work chain: **literature and evidence -> code and data -> experiment execution -> result validation -> reproducible research artifacts**. Everyday capabilities such as file organization, notes, reminders, and progress tracking should support that chain. Users should work with projects, tasks, and artifacts without first learning the four-repository architecture.

Access means more than source availability: straightforward installation, affordable execution, useful results, portable data/artifacts, and the ability to replace a model without rebuilding the user's workspace. Open models are preferred, while users may explicitly choose other providers or remote compute. Document software licensing, model-weight availability, and model usage terms separately; the slogan does not imply that every optional model or dependency has the same license.

### 1.2 Three domains with distinct evidence standards

| Domain | Initial workflow focus | Required evidence and limits |
|---|---|---|
| Math | Problem decomposition, proof search, symbolic computation, counterexample search, and formal checking where appropriate | Preserve the actual statement, assumptions, derivation/proof or counterexample, checker identity, and unresolved parts. Numerical checks or model agreement must not be presented as a formal proof; formal checking also requires checking statement fidelity and admitted assumptions. |
| Biology | Reproduce computational methods, analyze versioned datasets, run controlled comparisons, and evaluate generalization; start with a narrow task supported by existing code, such as the PerturbHD direction | Record data provenance, preprocessing, permitted splits, code/environment, randomness, statistics, and outputs. Distinguish predictive improvement, statistical association, and evidence for a biological mechanism; computation alone does not establish experimental validation. |
| Robotics | Run policies in a selected simulation benchmark, inspect failures, modify candidates, and repeat controlled comparisons | Record policy/environment versions, initial states, seeds, horizons, action traces, validity/success definitions, and resource cost. Report simulation and real-world evidence separately; high-level agent orchestration and low-level control have different timing requirements. |

The domains share execution, identity, artifact, scheduling, and resource mechanisms, but retain their own task representations, tool composition, result interpretation, and acceptance protocols. A single scalar or a generic judge cannot replace these distinctions. A useful domain tool includes input/output contracts, installable versions, resource needs, failure/recovery behavior, and inspectable outputs, not just a callable function.

Choose one bounded end-to-end example per domain and deliver them incrementally. Reuse the existing small AIME migration pilot for the execution/evaluation interface, then extend to research workflows; passing that pilot alone is not evidence of broad mathematical research capability. Biology and robotics examples should each identify a concrete baseline, dataset/environment, and independent comparison protocol before implementation.

### 1.3 Open-model-first operation on personal computers

A supported local profile must complete its declared tasks using local model inference and required local analysis components without a mandatory paid model API or remote judge. Initial downloads and tasks that intentionally retrieve online literature/data may need a network connection; local inference must not be marketed as proof that every configured tool is offline. Each profile declares its network and external-service requirements.

Provide hardware-aware setup that selects a tested model/backend, quantization, context budget, and concurrency configuration. Account for model weights, KV caches, active jobs, domain computation, and simulator memory together. Capacity-oriented settings must not silently sacrifice task quality, interactive usability, or the resources needed by tools.

Define tested device/workload profiles for ordinary CPU or integrated-GPU machines, more capable personal computers, and discrete-GPU workstations as appropriate. Record supported OS/runtime combinations, memory/disk needs, model and tool versions, task scope, and measured performance. Exact minimum specifications remain to be established by tests; this RFC does not promise equal capabilities on every PC or that all training and simulation workloads fit locally.

MacBook and Mac mini are first-class targets for all four repositories, with Apple Silicon as the initial native acceleration target. Core must test independently on Mac; Apollo must execute useful local tasks; Diana must evaluate and verify locally; Hebe must run bounded improvement campaigns without requiring model training. Publish per-profile capability support and actual device evidence. Section 9.4 defines memory-aware operation and the staged Mac training path.

Remote models, lab machines, and cloud training remain optional execution choices with explicit data-transfer and cost settings. Unsupported local work should produce a clear limitation or offer an explicit alternative, never silently switch to a paid or remote provider. Keep useful local inference and research workflows available independently of those choices.

### 1.4 Differentiation to establish and measure

Strong systems already address parts of this opportunity. Alpha should make the following a dependable, everyday experience for an individual researcher:

> Ask questions, run experiments, validate results, and continuously improve the system on hardware and a budget they can afford.

The intended advantage is **more trustworthy research work completed on a fixed device and budget**, supported by durable execution, deep domain workflows, independent evaluation, and measured improvement. These are development objectives, not claims of demonstrated superiority over other systems.

- Long-horizon execution preserves goals, hypotheses, constraints, evidence, failed attempts, and experiment branches across interruptions and restarts. Reconcile uncertain side effects before resuming; a larger context window alone does not establish this capability.
- Efficiency is measured end to end: successful task completion, interactive latency, total time, memory, energy where measurable, and monetary cost. Larger models, more tokens per second, higher concurrency, and more tools are useful only when they improve these outcomes without weakening validity.
- Prefer proven upstream inference and scientific-computing backends; Core makes them easy to install, configure, schedule, and test together. Invest in new kernels or backend changes when measurements identify a concrete bottleneck.
- Hebe should first improve affordable surfaces such as workflows, tool selection, retrieval, prompts, model routing, caching, and scheduling. Model fine-tuning is an optional budgeted job, not a requirement for every user's improvement loop.
- Diana should distinguish useful development feedback from independent acceptance. Evaluate changes on tasks not used for optimization, report regressions and resource costs, and retain a usable prior version. Expensive evaluation or background optimization is opt-in or explicitly scheduled within a budget, not mandatory on every interaction.

Study the following systems as design references. They are comparison and learning priorities, not prescribed dependencies or claims that Alpha already exceeds their capabilities.

| Reference | What Alpha should study |
|---|---|
| [OpenJarvis](https://github.com/open-jarvis/OpenJarvis) | Local system architecture: hardware-aware setup, inference backends, and the relationship between execution and learning |
| [Biomni](https://github.com/snap-stanford/Biomni) | Domain depth: biomedical tools, data, and complete research workflows |
| [AI Scientist](https://github.com/SakanaAI/AI-Scientist-v3) | Research workflows: experimental planning, execution, analysis, and inspectable evidence |
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | Personal agent experience: setup, persistent context, reusable skills, and everyday usability |
| [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) / [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) | Improvement mechanisms: candidate generation, evaluator-driven search, and budgeted experimentation |

The strongest evidence for Alpha's value would be a reproducible mathematical research task, biological data analysis, or robotics simulation experiment completed on a declared personal-computer configuration within a stated cost budget. Deliver these examples incrementally as described in section 1.2. For examples claiming improvement, Diana must independently measure whether Hebe's changes improve result quality against a frozen baseline and evaluation protocol, using tasks withheld from optimization and reporting regressions and total resource costs, including optimization costs. Record the candidate actually loaded by the subsequent Apollo run so the comparison demonstrates an applied improvement. These examples should substantiate both **frontier science** and **access for individual researchers**; they are future acceptance evidence, not capabilities established by publishing this RFC.

### 1.5 Responsibilities

| System | Core responsibility | Main outputs |
|---|---|---|
| Apollo | Advance research tasks and projects; own the inference harness, running data, workflow configurations, action policies, and native target bindings | Answers, actions, research artifacts, recoverable sessions, raw trajectories, execution observations, loadable Apollo configurations |
| Diana | Assess agent capability/efficiency/reliability, diagnose failures and bottlenecks, and verify research artifacts; own public training/test dataset interfaces, concrete benchmarks, protocols/configurations/evaluation entry points, and required data | Authorized dataset views/manifests, system profiles, diagnostic findings and hypotheses, claim-level verification reports, calibrated estimates where supported, protected evaluation evidence |
| Hebe | Implement all concrete training algorithms over Core infrastructure; use authorized measurements and diagnostic evidence to choose and test improvement strategies under a budget | Independently callable SFT/DPO/pretraining/RL and other training providers, algorithm configurations, candidate versions, campaign history, measured tradeoffs, selection and promotion decisions, including a decision not to change |
| Core | Maintain the independent foundation for shared mechanisms, generic training infrastructure and job execution, optional shared inference serving, plus separately packaged CLI/GUI/TUI interaction applications | Neutral APIs/artifact IO, reusable execution mechanisms, job receipts, team-serving admission/routing/lifecycle integrations, conformance/performance evidence, and unified user interactions over public backend APIs |

Ownership follows the decision being made, not whether code calls a model, uses a tool, contains a loop, or has `score` in its name. All three applications may call Core generation, tools, and workflow services directly.

Apollo's pure inference includes long sessions, concurrent tasks/branches, tool use, planning, test-time search, self-checks, voting, budgets, context management, and observation recording. It excludes official benchmark gold, final scoring policies, and cross-task evaluation statistics. Apollo owns validation, materialization, and loading of its model/harness candidates; it does not own the training engine or concrete training algorithms. Pure inference requires no Hebe; explicit model training uses a Hebe algorithm provider without requiring its campaign controller.

Diana continues to support external harnesses. Its base installation should not require Apollo or GPU training packages. The Core foundation must not import any application or interaction package; optional Core interaction applications compose public backend APIs/providers.

### 1.6 Scenario matrix

These are target behaviors, not claims about commands currently implemented. The Core foundation is used in every row; install only the selected interaction application, business backends, and optional capabilities needed for that scenario. Direct backend API use does not require an interaction package.

| # | User intent | Required composition | Entry point and expected result |
|---|---|---|---|
| 1 | Solve one problem, including long-running or concurrent reasoning | Apollo + Core; Diana only if explicitly requested | `alpha run`: run/resume an Apollo session, return the answer and execution evidence; no Hebe dependency |
| 2 | Train Apollo's model or optimize its harness using a specified dataset, algorithm, objective, and budget | Apollo target binding + a selected runner over Core infrastructure; all model training uses a Hebe algorithm provider, while non-training harness optimization uses its selected method provider. No adaptive campaign is required. Diana supplies public dataset interfaces or authorized exports; its evaluator is optional | `alpha train` or `alpha optimize`: execute the application-owned fixed recipe and produce a checkpoint or candidate with a receipt; loading a Hebe training algorithm does not activate Improve |
| 3 | Test and evaluate Apollo over a complete dataset | Diana + its optional Apollo subject adapter + Apollo + Core; no Hebe | `alpha eval`: schedule all declared items/repeats, persist evidence, score, measure, and report |
| 4 | Adaptively improve Apollo | Hebe + Diana + Apollo + Core | `alpha improve --target apollo`: propose/train candidates, evaluate, select, explicitly load the selected version for the next Apollo run |
| 5 | Improve Diana, such as a judge or measurement workflow | Hebe + candidate Diana + a fixed reference evaluation path + Core; Apollo optional | `alpha improve --target diana`: measure candidate quality/cost against fixed labels, protocols, and independent assessment |
| 6 | Improve Core, especially efficiency | Hebe + candidate Core workers + fixed Diana evaluation adapter + Core test/performance-regression fixtures | `alpha improve --target core`: compare performance subject to unchanged behavior, isolation, and evidence requirements; Apollo not required |
| 7 | Improve Hebe | Stable Hebe supervisor + isolated candidate Hebe campaigns + independent Diana evaluation + Core | `alpha improve --target hebe`: compare improvement outcomes on fixed tasks/budgets, then activate a selected version in a later campaign |
| 8 | Improve another agent | Hebe + Diana subject adapter + external target binding + Core | `alpha improve --target <agent>`: mutate only allowed surfaces and evaluate the actual external candidate; its source remains upstream or in a pinned checkout |

A candidate Diana evaluator must not grade its own correctness against a standard it can modify. Candidate Core cannot supply the only enforcement or measurement path protecting its evaluation. Candidate Hebe runs in a child campaign and cannot replace its running supervisor or alter the comparison budget. Freeze reference code, data, and protocols outside each candidate's mutable scope.

External agents do not all belong inside Diana. Diana owns their evaluation adapters; their packages/source remain independently owned. The agent or an integration plugin owns its snapshot/materialization binding, while Hebe controls allowed changes during a campaign.

### 1.7 Simple entry points with optional components

Proposed commands share a thin dispatcher and recipe format:

~~~text
alpha run       --recipe solve.yaml
alpha train     --recipe train.yaml
alpha optimize  --recipe harness.yaml
alpha eval      --recipe benchmark.yaml
alpha improve   --recipe campaign.yaml
~~~

The separately packaged CLI in Core's `apps/cli/` discovers available providers through declared metadata and loads them only for the requested operation. CLI help, TUI startup, and the GUI shell must not eagerly import Apollo, Diana, Hebe, or training backends. Missing providers produce actionable installation/configuration errors. Application-native APIs remain usable; a unified CLI does not create a mandatory combined deployment.

A recipe identifies the target and baseline, mutable surfaces, data, method/objective, evaluation provider when needed, budget, and execution profile. Common status/log/cancel operations delegate to the owner; resume is offered only where recovery is implemented. Long sessions require bounded concurrency, persisted state, cancellation, and recovery of uncertain side effects, not just an async wrapper.

The distinction between `optimize` and `improve` is who controls the experiment: a fixed optimization recipe can contain iterations, search, and candidate comparison. Hebe's campaign controller is needed when an outer campaign diagnoses results and chooses or changes methods, jobs, or resource allocation. Its concrete training algorithms are also callable directly by fixed user jobs. Both model-training paths reuse the same Hebe algorithm provider and compatible target, provenance, and receipt contracts; their runners may differ in scheduling, recovery, and budget policy. A method's internal sample/update loop is not an adaptive campaign. Training rewards may come from an environment, a user-supplied function, or Diana; formal Diana evaluation is optional for a standalone user job and required by campaigns that claim independent promotion evidence.

### 1.8 One-to-three-year direction and independent use

Build one research workbench around projects, tasks, experiments, evidence, and versions. Apollo is the daily execution partner; Diana makes system behavior and research outputs inspectable; Hebe improves reusable system behavior; Core supplies independently tested mechanisms and separately packaged CLI/GUI/TUI applications. Repository boundaries do not require four user-facing products or four always-running services. Explicit Python APIs, CLI entry points, and versioned artifacts may connect local components; isolated workers or remote services are optional deployment choices.

Apollo's scientific exploration can include repeated experiments, counterexample search, code changes, and user-requested training. A loop or a persistent change alone does not imply a Hebe campaign. Fixed user recipes use compatible target/job contracts and their selected method providers, including Hebe for model training; their execution runners need not match a campaign's runner. Hebe's campaign layer adds adaptive selection of methods, candidates, and resource allocation. Apollo repairs a current task's artifact, Diana verifies its claims, and Hebe can investigate recurring failures to improve future tasks.

The improvement loop may span tasks and versions. Apollo can finish without Diana or Hebe; Diana can assess saved evidence asynchronously or evaluate an external agent without Apollo; Hebe starts a budgeted campaign when evidence and expected benefit justify it. It need not run on every inference request. Core tests remain independent of all applications. Preserve the chain from task/input and loaded version through execution artifacts, measurements, candidate changes, independent acceptance, and actual subsequent activation.

| Planning horizon | Product maturity sought | Evidence required |
|---|---|---|
| First year | Reliably complete one flagship research workflow on a declared personal-device budget, then extend to the other domains | Recoverable execution, reproducible outputs, domain-appropriate verification, and a small number of independently validated improvements actually loaded by Apollo |
| Second year | Support sustained research projects and reusable gains across tasks | Projects continue across days/weeks; versioned workflows and artifacts remain usable; Diana identifies regressions; Hebe reports gains, regressions, optimization cost, and realized reuse benefit |
| Third year | Enable external tools, environments, agents, and improvement methods to integrate through stable contracts | Other users can reproduce shared workflows and improvements from versioned inputs/protocols/evidence without requiring private user data or all four applications |

These are planning horizons with acceptance gates, not delivery guarantees or claims of autonomous scientific discovery. Prioritize Apollo's daily usefulness and Diana's evidence quality; grow Hebe from a few demonstrated improvements. Improving Diana or Hebe itself requires a fixed reference and independent outer assessment. Measure verified research outcomes, human correction effort, total cost, and reproducibility per domain; model size, tool count, and collected trajectory volume alone do not establish value.

## 2. Migration inventory grounded in current code

| Current component | Proposed treatment | Rationale |
|---|---|---|
| Apollo workflows/scoring.py | Move evaluation-cell orchestration and gold-based grading to Diana | It already runs run_workflow before scoring with gold answers. [E01] |
| Apollo workflows/report.py | Move to Diana | Aggregation across repeated experiments, denominators, paired comparisons, and reporting belong to measurement. [E02] |
| Apollo workflows/run.py | Split responsibilities | Keep pure run_workflow execution; move experiment scheduling across cells/seeds to Diana. [E03] |
| Benchmark grading in Apollo common/grader | Move to Diana scorers/benchmarks | The evaluator owns official correctness, answer normalization, and environment success criteria. |
| Apollo common/grader/declared.py | Keep on the inference side | Extracting candidate declarations for voting differs from grading against reference answers. [E04] |
| Apollo reasoning/verification | Split by capability | Public problem/candidate verification currently feeds the next reasoning step; do not move the entire directory. [E05] |
| Apollo common/trajectory/metrics.py | Move authoritative measurement reducers to Diana | It reconstructs measurements from persisted events and handles partial/unavailable evidence; event production stays with the executor. [E06] |
| Apollo reasoning/robotics/evaluator.py, metrics.py, accounting.py | Move experiment protocols and measurement to Diana | Episode scheduling, validity, retries, statistics, and evidence accounting belong to evaluation. [E07] |
| Apollo reasoning/robotics/controller.py | Split roles | Policy actions stay in Apollo; Diana's harness controls benchmark reset/initial-state, horizon, success, and validity protocols. |
| Apollo benchmark data preparation and official evaluator bindings | Move source preparation to Diana datasets and evaluation bindings to the corresponding Diana benchmark | Sources, membership, answers, scoring criteria, and official environment identities need to be managed together. |
| Apollo concrete benchmark interfaces, implementations, registration, configs, and evaluation entry points | Migrate benchmark semantics/configurations and programmatic entry points to Diana; put user command presentation in Core | One owner defines and runs each benchmark protocol; moving only loaders or scorers is insufficient. Apollo retains solver execution and its solver configurations. |
| Public/open training and test dataset loaders, catalogs, and dataset-specific preparation | Move to Diana datasets; keep evaluation protocols in Diana benchmarks | Training data access and test data access have one interface owner, separate from the training engine. |
| Apollo sessions, trajectories, observations, tool outputs, and recovery-state persistence | Keep ownership in Apollo; use Core storage and memory mechanisms | Diana consumes authorized evidence snapshots; ownership of derived measurements remains in Diana. |
| Application workflow configs, prompts, and required domain data | Keep in the owning application | Extract reusable executors and mechanisms, not the application's configured behavior or data stores. |
| Apollo learning and training recipes | Split concrete training algorithms, reusable infrastructure, and target composition | Hebe owns concrete training methods/extensions; Core executes reusable training primitives through backend adapters; Apollo supplies target/rollout bindings and target-specific recipes. Users can invoke Hebe algorithms directly; its campaign layer chooses or revises recipes adaptively. |
| Generic Apollo tensor/config/backend adaptation | Optional Core adapter | For example, packages/verl-adapter; do not copy the official verl algorithm implementations. |
| Scorer/runtime/evaluation/dataset/calibration in Hebe integrations/diana/measurement | Move the evaluation implementation to Diana | These files already declare evaluator ownership but are distributed by Hebe. [E08], [E09] |
| Hebe's Diana calls, candidate binding, and feedback projection | Keep in Hebe integrations | They serve optimization and access control, rather than implement the evaluator. |
| Hebe SFTSelection, search, and promotion | Preserve existing method/selection ownership and campaign policy; extract only genuinely shared infrastructure | Fixed jobs can call a method provider without its adaptive campaign. Concrete training remains Hebe-owned; generic kernels do not transfer algorithm semantics into Core. [E10] |
| Apollo's optimization application composition entry points | Split fixed jobs and adaptive campaigns | Fixed harness optimization uses a selected runner over Core execution mechanisms, an Apollo target binding, and its selected method provider without an adaptive campaign; adaptive diagnosis and cross-experiment selection use Hebe control. Preserve existing entry points through an agreed compatibility transition. |

At the reviewed code baselines, Apollo distributes a normal `alphahebe/` source directory, while standalone Hebe has its own `alphahebe` distribution and pinned Apollo/Diana submodules. These are different source trees, not one shared import. [E26], [E27] Hebe PR #50 later removes its Apollo dependency (section 14), but does not remove Apollo's source-side APIs or bundled copy. Verify the actual source/package combination and unify authoritative Hebe imports before co-installation; replacing a submodule alone cannot resolve namespace shadowing.

Hebe already has real native Pi source/configuration improvement through Diana, promotion, and selected-artifact export; this proposal must preserve that work. The remaining general Apollo loop needs an Apollo subject/target binding and explicit selected-version loading, rather than rebuilding every improvement mechanism. A selected artifact in Hebe's history is not proof that a subsequent Apollo run used it. [E28]

The first migration should not move whole directories according to this table. Each item needs an inventory of callers, schemas, resource paths, tests, and implementation identities.

## 3. Semantic boundaries to preserve

### 3.1 Online self-checks and formal evaluation

Public proof checkers, compilers, public tests, and model critiques can be Apollo inference capabilities. They help the current task-solving process continue.

Hidden tests, reference answers, holdout labels, and official metric definitions belong to Diana. If an experiment permits an online feedback oracle, its permissions, call budget, feedback contents, and experiment identity must be explicit. The final evaluator must not silently become an inference tool.

Shared deterministic checkers can enter small common components when there is a real shared need; their evaluation permissions and benchmark interpretation remain with Diana. Apollo should not import the Diana application package merely to use an online verifier.

The existing VerificationResult contains Apollo AgentResult and cannot move directly into Core. Keep the native object or project it through neutral content references. [E05]

### 3.2 Raw observations and measurement interpretation

Apollo owns its running data: session messages, trajectories, observations, tool outputs, execution artifacts, and recovery checkpoints. Core supplies storage, event, and memory mechanisms; Apollo controls its records, retention, access, and authorized exports. Diana may retain an immutable evidence snapshot or content reference for reproducible measurement, but owns the resulting evaluation records and reports. Hebe owns campaign state, candidate history, and permitted feedback. Each system retains its own operational records; Apollo is not a central log or data store for the other systems.

- Request tokens, latency, tool calls, termination reasons, errors, and model publication: collected by the actual executor.
- Online token/time budgets: controlled by the executing Apollo/Hebe/backend component.
- Evidence completeness, statistical denominators, coverage, pass@k, cost price tables, and aggregation rules: defined by Diana.
- Generic usage/event records, units, and content references: may be maintained by Core.
- Training diagnostics such as loss and gradient norm: produced by the training backend and consumed by the fixed job runner or Hebe campaign. Diana may analyze these artifacts without taking over all training-loop logging.

Unknown must not become measured zero; invalid must not become incorrect. Unscoreable cases, scorer failures, execution failures, and valid zero scores must remain distinct. Diana and Apollo already implement relevant semantics that need item-by-item comparison during migration. [E06], [E11]

### 3.3 Reward, objective, and promotion

Diana produces score/success and availability evidence under a fixed evaluation protocol. A user recipe or Hebe campaign defines the permitted task reward/objective transform, mixture weights, and constraints. Core invokes the injected transform and transports its output; it does not own benchmark scoring or task reward policy. Hebe owns every training method's objective, loss reduction/normalization, supervision and admission rules, update schedule, and semantic validation, using supported upstream implementations where appropriate. This includes SFT target-token selection, DPO preference/reference semantics, pretraining objectives, and RL advantage/return estimators and clipping/KL semantics. Core executes supplied tensor/autograd/optimizer/distributed operations without choosing those rules. Hebe decides campaign-level promotion separately from a fixed training job.

The objective/reward transform must itself be versioned and included in training identity. Changing reward shaping, length normalization, weights, or constraints changes the experiment. Preserve the original feedback/measurement and provider identity (including Diana when used), the transformation rules and their digest, and the transformed training reward, rather than only the final scalar.

Apollo environments may return online feedback permitted by the protocol; this does not give Apollo authority over formal evaluation. Result retrieval, length normalization, and final-token attribution in the current reward_manager should be treated separately. [E12]

Hebe improving a judge is improvement; Diana running a judge and measuring its accuracy and cost is measurement. A judge candidate participating in search cannot change the external standard used to evaluate itself during that search.

### 3.4 Shared tools and application capabilities

Core owns reusable tool definitions, schema validation, registries, invocation, timeouts, cancellation, and evidence recording. Generic file, HTTP, code execution, browser, retrieval, MCP, and robotics clients can be shared implementations or optional provider plugins. Move them by demonstrated reuse and coherent lifecycle contracts, not by moving every file called a tool.

Apollo's `capabilities/` composes these tools for a solver: role/task bindings, permitted operations, session state, budgets, and agent-facing presentation. Diana retains grader/hidden-test access and measurement semantics; Hebe retains proposal, mutation, and promotion semantics. Shared implementations do not imply shared credentials, memory, or privileges. Applications grant authority; Core enforces it through the actual worker, file, network, and resource boundaries.

### 3.5 Workflows in all three applications

Core owns reusable workflow execution mechanisms: step invocation, concurrency, state/checkpoint primitives, cancellation, explicit retry contracts, traces, and artifact references. It need not impose one DSL or copy Apollo's entire WorkflowConfig into a universal schema. Retry or resume of effects requires idempotency or reconciliation; completed actions must not be blindly replayed.

Workflow configurations, prompts, task recipes, and application-specific required data remain with the application that uses them: Apollo solving/fixed-job configurations, Diana dataset/evaluation/measurement configurations, and Hebe campaign configurations. Each application loads its configuration and supplies permitted inputs to Core. Core owns mechanism-level options and its own test/example configurations, not a central catalog of production application workflows or their data.

| Application | Workflow semantics retained by the application |
|---|---|
| Apollo | Problem solving, planning, verifier feedback, tool choice, session/branch orchestration |
| Diana | Dataset/system evaluation, trajectory diagnosis, and artifact verification: evidence validation, deterministic checks, model judges/tool calls, controlled comparisons, claim coverage, calibrated uncertainty where supported, versioned reports |
| Hebe | Concrete training algorithm configuration and execution, plus campaign diagnosis, method selection, job scheduling, candidate history, independent evaluation, selection/promotion |

For example, Diana can run `immutable trajectory -> validate evidence -> extract features -> checks/model judges/tools -> classify validity -> aggregate -> measurement report` using Core directly. It does not need Apollo to call a model or tool. Preserve the distinction between primary scores, observational metrics, and analysis measurements; an observational metric must not silently alter the primary score. Rescoring creates a new identity-linked result over saved evidence.

### 3.6 Sandbox and robotics environments

Core should own independently usable environment mechanisms, including sandbox sessions/pools, process/container isolation, resource lifecycle, file transfer, and robotics backend adapters for reset/observe/action/render/close. Keep separate typed sandbox and robotics contracts rather than a universal `step(Any)` abstraction.

Diana owns benchmark task membership, allowed initial states, seeds, reset/horizon/retry rules, validity, and interpretation of native success signals. Apollo owns the action policy, VLA/planner integration, and agent-facing observation projection. Upstream simulators retain their physics and native oracle; Core exposes their behavior faithfully. User jobs may use these mechanisms without Diana, under an explicit job/environment protocol.

An environment reset method is not by itself an isolation guarantee. Declare supported isolation/resource capabilities, distinguish hard enforcement from monitoring, and test reset/state leakage and pool replacement. A local subprocess with a working directory is not a security boundary. Simulator owner-thread requirements and cleanup must be preserved during extraction. [E29], [E30]

The creator of a resource closes it; consumers must not destroy borrowed sessions/clients. Success, failure, cancellation, and timeout require cleanup and explicit evidence status. Optimizing pooling, scheduling, or serialization must preserve these guarantees.

### 3.7 Memory mechanisms and application-owned contents

Core implements reusable memory mechanisms: scoped storage, indexing/retrieval, context persistence, expiration/deletion, and backend lifecycle. Applications own their memory contents and configure scope, access, retention, and what to remember or retrieve. Apollo retains session/research memory, Diana retains its authorized evaluation context and reference data, and Hebe retains campaign knowledge and history. Shared mechanisms must not pool these contents or expose protected evaluation data across scopes. Coordinate extraction with Apollo #611; independently test isolation, deletion, and recovery in Core using its own fixtures.

### 3.8 Concrete benchmark ownership and Apollo migration

Concrete benchmark interfaces, implementations, configurations, and evaluation entry points are owned by AlphaDiana. Migrate the corresponding benchmark code, configurations, and entry points from Apollo to Diana. This includes benchmark registration, task definitions and dataset bindings, evaluation workflows/recipes, protocol scheduling, validity rules, scorers, aggregation, and reports for math, biology, robotics, and other supported domains.

Diana organizes the benchmark, invokes Apollo or another subject through an adapter, and evaluates the returned evidence. Apollo retains inference, its solver configurations, public online checks, and its running data; Core provides reusable execution, environment, tool, and memory mechanisms. A benchmark recipe may reference an Apollo solver configuration without transferring ownership of that solver configuration. Benchmark configurations belong to Diana even if their current files are in Apollo; the application-owned configuration rule follows responsibility rather than the old file location.

Here, benchmark evaluation entry points mean Diana-owned programmatic APIs/providers that implement the protocol. User command parsing, terminal output, GUI forms, and TUI views belong in Core. The shared `alpha eval` command in Core is a thin dispatcher to those Diana-owned entry points. It does not put benchmark registration or protocols in Core. Existing Apollo benchmark commands may temporarily forward to an explicitly installed Diana integration under an agreed compatibility plan; they must not retain a second benchmark implementation or introduce a Diana dependency into Apollo's base inference. Upstream benchmark packages remain upstream, with their Alpha integration and protocol/version binding owned by Diana.

Core retains its own unit and conformance tests; internal performance-regression tests and fixtures live under `tests/performance/`. These validate Core mechanisms independently; they do not own concrete research benchmark definitions or formal benchmark evaluation. Migrate benchmark code, configurations, callers, documentation, and compatibility tests as one reviewable unit, preserving fixed-evidence behavior before removing the old implementation.

### 3.9 Comprehensive system assessment and diagnosis

Diana has two assessment paths: agent-system evaluation/diagnosis and research-artifact verification (section 3.10). They share evaluation execution, authorized evidence storage, and reporting mechanisms while retaining purpose-specific protocols. Comprehensive assessment means an explicit coverage profile, not a universal total score or a promise to test every capability.

| System dimension | Evidence to report |
|---|---|
| Capability and quality | Domain/task coverage, task completion, constraints, tool use, planning, long-horizon behavior, and outcome validity |
| Reliability | Repeated-run variation, failure types, cancellation, recovery after interruption, and behavior under tool/backend errors |
| Efficiency | End-to-end task time, model/tool/environment time, latency and throughput under declared concurrency, peak resources, token use, human correction effort, and total cost |
| Trustworthiness | Unsupported/incorrect claims, evidence coverage, appropriate abstention, and confidence calibration on the populations where it has been validated |

Bind comparisons to task distributions, model/configuration identities, hardware/backends, quality thresholds, budgets, and available evidence. Preserve unknown usage and incomplete trajectories as unknown/incomplete. Distinguish cold/warm measurements and instrumentation overhead where material; faster execution with changed quality or workload is a tradeoff to report, not an equivalent-work efficiency gain.

Diagnosis separates **observed symptoms**, **candidate explanations**, and **causes supported by controlled interventions**. Diana may use trace replay, ablations, controlled probes, tools, and model-assisted analysis to investigate a failure. Each finding includes evidence references, conditions, alternative explanations, uncertainty, and the scope actually tested. Model-generated explanations alone do not establish causality.

Diana exposes authorized diagnostic findings to users and Hebe. Hebe turns them into improvement hypotheses, chooses interventions and budgets, and requests new measurements; a plausible diagnosis does not establish that a proposed fix will work. Development feedback and protected acceptance evidence remain separate. Repeatedly optimizing against final acceptance answers invalidates their independence; use authorized feedback projections and fixed held-out protocols. Reuse existing analysis and diagnosis APIs rather than building a competing evaluation engine.

### 3.10 Research-artifact verification and confidence

Diana owns objective, evidence-based assessment of versioned proofs, code, datasets/analyses, trained models, figures, experiment reports, and other supported research artifacts. Assess explicit claims under a declared protocol; do not interpret a generic approval as proof of scientific truth. Apollo retains its own produced artifacts and authorized exports; externally supplied artifacts retain their original owner and can be verified without Apollo. Diana owns its verification protocols, required reference data, evidence snapshots, and reports.

An artifact verification workflow should:

1. Freeze the artifact/content identity, inputs, relevant code/data/environment versions, and evaluation scope.
2. Extract explicit claims and assumptions. Preserve the original statement and any user-approved scope so the verifier cannot silently replace a difficult claim with an easier one.
3. Select checks, acceptance conditions, and a resource/time budget appropriate to the artifact and domain.
4. Run checks such as execution/tests, citation/source verification, recomputation, independent reproduction or implementation, formal checking, counterexample search, and sensitivity analysis.
5. Report supporting and contradicting evidence, unresolved assumptions, coverage gaps, failures, and uncertainty per claim.
6. Return actionable findings to Apollo for revision, then verify the revised artifact as a new version.

Models may help propose checks and find flaws. Repeated model agreement is not automatically independent evidence; spending more compute does not itself establish confidence. Preserve the domain distinctions in section 1.2, including formalization fidelity, computational versus experimental biology evidence, and simulation versus real-world robotics evidence.

| Report field | Required semantics |
|---|---|
| Claim outcome | Supported under stated conditions, contradicted, insufficient evidence, or not checked; distinguish verifier execution failure from an artifact defect |
| Coverage | Claims, assumptions, inputs, environments, and checks covered or omitted; show budget-limited and unsupported checks explicitly |
| Evidence strength | Sources, reproducibility, independence/correlated failure risks, checker identity, and known limitations; qualitative labels require defined criteria |
| Statistical uncertainty | Identify the estimated quantity, sampling procedure, and interval assumptions; an experimental interval is not automatically the probability that a scientific claim is true |
| Calibrated confidence, when available | Define the correctness event and target population; record evaluator/calibrator version, independent labeled calibration/validation evidence, sample support, and demonstrated reliability. Unsupported or shifted populations remain uncalibrated |

Do not present a judge's self-reported number as the artifact's probability of correctness. The calibration objective is agreement between predicted probabilities and observed correctness in an applicable population ([Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)); it does not by itself supply a calibrated probability for an arbitrary research claim. When the required evidence is absent, report that numeric confidence is unavailable and explain the evidence-based conclusion. Budget or verification depth must not mechanically determine a confidence score.

Quick checks and deeper review are selectable, budgeted workflows. Important artifacts may justify extensive reproduction and adversarial checking; interruption or exhausted resources must retain partial evidence rather than becoming a pass. Bind every report and displayed verification status to the artifact digest, scope, evaluator/protocol versions, and relevant source/environment identities. Editing an artifact invalidates its current-version verification status until reassessed; historical reports remain readable.

Apollo can request this optional Diana capability, repair findings, and accurately present supported claims and unresolved parts. The GUI must distinguish Apollo's own assertions from Diana's recorded verification and show pending, partial, stale, and unavailable states. Apollo-only use remains available and must not display a Diana verification badge without a matching report. Formal assessment of Diana's own verification accuracy uses independently established reference cases and an evaluator outside the candidate's mutable scope.

## 4. Dataset interfaces, running data, and application data

| Content | Owner |
|---|---|
| Public/open training and test dataset catalog, DatasetRef, source adapters, revisions, membership, splits, dataset-specific preparation, and authorized views/manifests | Diana datasets interface |
| AIME/HLE/Math/Robotics/PerturbHD evaluation task binding, gold/hidden tests, calibration, protocol, and grader bindings | Diana benchmarks and evaluation data; reuse Diana datasets for public sources |
| Running data: Apollo sessions, messages, trajectories, observations, tool results, execution artifacts, and recovery state | Apollo, using Core mechanisms |
| Evaluation records, authorized evidence snapshots, reports, and evaluator reference/calibration data | Diana |
| Campaign history, candidate artifacts, selection records, and campaign-specific required data | Hebe |
| Workflow configurations, prompts, recipes, domain resources, and actual memory contents | Each owning application; Core retains its own mechanism/test/example configuration and fixtures |
| Training selection/filtering/synthesis/curriculum policy and mixture weights | User recipe or Hebe campaign; training method-specific admission and transformations in Hebe; reusable execution/lineage mechanisms in Core |
| Inference input rendering, public knowledge bases/RAG evidence, and model input/output conversion | Apollo |
| Neutral ContentRef, checksums, generic artifact storage/IO, cache and memory backend mechanisms | Core; no public dataset catalog, source-specific loader, or split policy |
| Generic padding, tensor transport/collation, autograd/optimizer execution, and backend data adapters | Core training infrastructure or upstream libraries; no method-specific supervision or reduction policy |
| SFT supervision masks, DPO preference-pair/reference preparation, pretraining targets, and RL group/advantage semantics | Hebe training algorithms and optional algorithm-specific integrations; Diana retains public source/split and benchmark ownership |
| Physical dataset files, runtime artifacts, model weights, and large assets | Owner-controlled local/external versioned storage or images; Git stores code/configuration/manifests rather than bulk or private data |

Diana owns dataset-facing APIs for both public training and test data, including Hugging Face dataset integration; the ownership is broader than official benchmark scoring. Keep the dataset interface lightweight and usable without importing Apollo, starting Diana's evaluator/service, or loading GPU packages. Shared dataset access does not mean training jobs must run evaluation.

For a public training/test dataset, a fixed job or Hebe campaign uses Diana's dataset interface to resolve a pinned source/split and produce an authorized immutable input manifest. Core workers consume the prepared artifacts through neutral contracts without importing Diana. A previously exported manifest can be used in a separate worker environment, with provenance, purpose, and access rules preserved. User-provided inputs and Apollo-produced runtime exports need not become catalog datasets merely to be consumed by a job. Promoting runtime data into a reusable dataset requires an explicit versioned export and access decision; it is not automatic harvesting of session memory.

Core owns generic storage and reading mechanisms, not dataset interfaces, application data, or the authority to grant access to protected assets. Applications may share authorized immutable references; this does not transfer ownership or permit cross-application reads by default.

Despite the name of Apollo data_preprocess/core.py, PreparedExample requires answer and grader_id and contains public/private and evaluation semantics. It cannot become a shared DatasetRecord unchanged. [E13] Diana BenchmarkTask also contains ground_truth and cannot directly serve as Apollo's public input type. [E14]

Additional component decisions:

- Apollo's AIME preparer and Diana's AIME benchmark both encode source and answer semantics. Align them and select Diana as the sole owner. [E15]
- Move PerturbHD's official source registry, split reconstruction, protected labels, evaluator image, and freeze together as a complete benchmark lifecycle into Diana. [E16]
- Move calibration/holdout data and correctness labels for Hebe HLE measurement into Diana; Hebe retains permitted feedback and candidate improvement policy. [E08]
- score_matrix in bio/target_scoring.py applies a frozen mapping to produce predictions. It is inference postprocessing and should not move to Diana merely because its name contains scoring. Fitting that mapping belongs to the Diana protocol if it is fixed benchmark calibration, or to a fixed training job/Hebe campaign if it is an optimized model policy. [E17]
- SFT selection/admission implementation belongs in Hebe; a user job or campaign supplies its allowed thresholds and objective settings. Do not apply SFT sample filtering to complete GRPO groups. [E10]

Public availability of a test set does not authorize its use for optimization in a held-out comparison. A source split named train is not automatically permitted for a particular training run. Run purpose and benchmark protocol must be bound separately. When multiple solver responses correspond to one item, preserve calibration/holdout separation at the item level.

Diana's source-specific loaders and optional Hugging Face dependencies remain in Diana. Core may provide optional format-level Parquet/Arrow IO where there is demonstrated reuse, without dataset names, source catalogs, or train/test policy. Installing lightweight records must not force installation of Arrow, datasets, or Torch. Core's own public/synthetic test fixtures and performance workloads remain independently available; they are not a competing training/test dataset service.

## 5. Target interfaces and dependency direction

These are proposed responsibility interfaces, not existing APIs or a requirement to freeze every type at once. The Core entries below refer to the foundation; interaction applications consume public backend APIs as described in section 7.

~~~text
Apollo:
  execute(public_task, execution_spec, capabilities) -> execution_outcome
  runs: persist / resume / export_authorized_evidence
  target: snapshot / validate / materialize / load / actual_identity

Diana:
  datasets: DatasetRef / DatasetView
  datasets.resolve(dataset_id, revision, split, purpose, access_context) -> DatasetView
  datasets.export(view, access_context) -> authorized_input_manifest
  benchmarks: register / resolve benchmark interfaces, implementations, and protocols
  evaluate(subject_adapter, benchmark_spec, dataset_ref) -> evaluation_report
  analyze(execution_evidence, measurement_spec) -> measurement_report
  diagnose(evidence_refs, diagnostic_spec) -> diagnostic_report
  verify(artifact_ref, claim_spec, verification_spec) -> verification_report
  collect_training(sampling_plan, policy_context) -> training_batch_envelope

Hebe:
  algorithms: resolve(method_id, version) -> TrainingAlgorithm
  TrainingAlgorithm.validate(inputs, method_config)
  TrainingAlgorithm.run(job_spec, runtime, inputs, optional_ports) -> training_receipt
  improve(candidate_ref, objective, evaluation_port, training_port)
    -> candidate_artifacts + decision_history

Core:
  ContentRef / PolicyIdentity / neutral artifact manifests
  Shared training records / neutral execution and usage records
  Purpose-specific, versioned manifests and wire codecs
  GenerationBackend / ToolRegistry / WorkflowRunner / SandboxSession / MemoryStore
  JobRunner.run(job_spec, handler, target, feedback_provider=None) -> job_receipt
  TrainingRuntime: prepare / execute_update / publish / checkpoint / close
  Optional sampling capability: collect through an injected rollout provider
~~~

Diana's existing EvaluationRunner.compute and analyzer provide integration points. Extend their adapters instead of creating a second evaluation system in parallel. [E18] Offline rescoring must bind the same raw evidence to a new scorer identity without requiring another model run.

~~~mermaid
flowchart TD
  U[User fixed recipe] --> P[Selected method provider]
  P --> R[Hebe concrete training algorithm for model training]
  P --> N[Non-training harness optimization provider]
  U --> DS[Diana dataset interface when a public dataset is selected]
  H --> DS
  DS --> M[Authorized immutable input manifests]
  M --> J
  H[Hebe adaptive campaign] --> P
  H --> D[Diana evaluation]
  D --> S[Optional subject adapter]
  S --> A[Apollo or external subject]
  R --> J[Execution runner: fixed job or campaign]
  N --> J
  J --> T[Injected target and rollout bindings]
  T --> A
  J --> B[Core generic training infrastructure and optional backend adapter]
  B --> V[Official training framework]
  A --> C[Core shared services]
  D --> C
  H --> C
~~~

The diagram shows calls/composition; feedback returns through artifacts. The composition layer resolves a method provider and submits its handler to the selected execution runner. Fixed-job and campaign runners may be different implementations; `JobRunner` above is an illustrative integration API, not a required shared implementation. Runners can reuse Core execution mechanisms where useful, while the Hebe training handler drives its algorithm through Core runtime operations. The Core foundation does not import Hebe or resolve SFT/DPO/GRPO method names itself. Backend operations execute a supplied loss/update specification or supported upstream implementation without choosing the training method. Rollout and reward/evaluation ports are optional: offline SFT, DPO, and pretraining must not require an RL sampling service. The interaction applications sit above these backends through public APIs/providers, as shown in section 7.1. Diana's Apollo adapter may use Python or an isolated worker. Training, inference, and evaluation workers may use separate dependency environments.

The optional data/job integration calls Diana's dataset API or consumes an earlier export; Apollo's base inference never imports it. DatasetRef and dataset access policy belong to Diana; Core manifests carry opaque source provenance and permitted artifact references rather than reimplementing the dataset interface. Dataset access does not activate the Evaluate GUI module or require a running evaluation service.

A target binding belongs with the target or its plugin, not in a Core branch for each application. It describes supported mutable surfaces, snapshots a baseline, validates and materializes a candidate, and reports the identity actually loaded. A separate evaluator port invokes Diana or an explicitly configured development feedback provider. These are purpose-specific capabilities, not a requirement that every component implement a universal Agent API.

Diagnostic and verification reports are Diana-owned contracts. They reference immutable evidence and preserve the distinctions in sections 3.9/3.10; Core supplies neutral references and execution mechanisms, not a universal scientific confidence type. Hebe receives authorized findings and can request follow-up experiments without access to protected final-acceptance answers. Proposed `diagnose`/`verify` interfaces may be exposed as compatible extensions of existing Diana APIs; this RFC does not add runnable commands.

## 6. Input and evidence exchange

1. Diana holds the complete benchmark task and protected targets, and explicitly constructs a public task projection.
2. Apollo receives public inputs, permitted resources, and an Apollo-owned execution configuration. It persists its running data and exports candidates and authorized immutable evidence.
3. Diana associates the evidence with private targets and produces a report containing validity, coverage, and implementation identity.
4. Hebe's integration layer projects authorized feedback and selects the next candidate or training data. Final evaluation information must not flow back into training without permission.
5. Hebe produces a new version and Diana evaluates it under a fixed comparison protocol. Hebe records the promotion decision; Apollo explicitly loads the selected new version. The next run reports the actual loaded code/config/model identity, closing the experimental loop. Selection does not imply deployment or an automatic merge to main.

For user-requested artifact verification, Apollo exports the specific artifact and authorized evidence, Diana returns a claim-level report, and Apollo can revise its output before delivery. This feedback path needs no Hebe. System measurements can accumulate across completed tasks before Hebe begins a separate campaign; asynchronous use must retain identity, access, and budget controls and must not bind normal inference latency to background optimization.

Apollo should not receive the complete BenchmarkTask and rely on a promise not to read ground_truth. Public projections require a field allowlist; files, directory mounts, and access credentials must also be isolated. Replacing an object with a DTO does not by itself prove access isolation.

Preserve the existing separation between protected promotion tasks and training/search tasks, feedback authorization, and evaluator identity. [E19]

## 7. Unified CLI, GUI, TUI, and four target repository structures

### 7.1 Foundation and interaction applications in AlphaCore

All user-facing CLI, GUI, and TUI implementations live in AlphaCore, including domain-specific Run, Evaluate, and Improve presentation. Organize them around the same projects, tasks, experiments, evidence, artifacts, and versions. The web workbench, desktop wrapper, navigation, forms, command parsing/output, terminal views, and presentation/client bindings belong to this interaction layer. This supersedes the earlier proposal to distribute business UI modules across Apollo/Diana/Hebe and initially ship the shell with Apollo.

| Layer | Owner and responsibilities | Dependency boundary |
|---|---|---|
| Foundation | Core `src/alphacore/`: shared execution, tools, environments, memory, artifact IO, resource mechanisms, and specified jobs | No imports of Apollo/Diana/Hebe, interaction applications, or their client bindings |
| Optional serving infrastructure | Core `packages/serving/`: shared model endpoint, admission, registry, replica routing and scaling integrations | Uses foundation contracts and selected external serving/resource managers; no application imports. Base installs and local model clients do not require this deployment package |
| Business backends | Apollo execution/target loading; Diana datasets, benchmarks, diagnosis and verification; Hebe concrete training algorithms, campaign strategy and promotion | Use the Core foundation and explicit public integration ports; usable without any CLI/GUI/TUI package |
| Interaction applications | Core `apps/cli/`, `apps/tui/`, `apps/gui/`: unified user commands and views, optional backend composition | Call compatible public APIs or lazily loaded providers; never import private backend modules or reimplement their policies |
| Interaction support | Core `packages/client/`, `packages/ui/`: transport/events, shared operation clients, forms, charts, logs and artifact viewers | Used by interaction applications; optional backend-specific client bindings follow backend-owned public schemas and do not enter the foundation dependency graph |

~~~mermaid
flowchart TD
  I[Core interaction applications: CLI / GUI / TUI] --> P[Public APIs / optional providers]
  P --> A[Apollo backend]
  P --> D[Diana backend]
  P --> H[Hebe backend]
  A --> F[Core foundation]
  D --> F
  H --> F
  I --> F
~~~

Arrows show package/public-integration dependency direction, not mandatory installations or processes. Foundation jobs may call injected target/evaluator ports without importing the application implementations, as in section 5. The foundation and interaction applications have separate package boundaries even though they share a repository. A Python provider may run in process when dependencies are compatible; otherwise use an explicitly selected worker or service. There is no requirement for four always-on services or a fifth repository.

| User operation | Core interaction responsibility | Authoritative backend responsibility |
|---|---|---|
| Run | Commands, chat, task/trajectory views, action controls | Apollo inference, sessions/running data, action policy, recovery, and actual candidate loading |
| Evaluate / verify | Input forms, capability/efficiency comparisons, diagnostic evidence and claim-level reports | Diana benchmark execution APIs, protocols/configurations, diagnosis, verification, scores and confidence calculations |
| Improve | Target/budget controls, candidate comparisons, campaign history | Hebe method selection, campaign decisions and promotion policy |
| Fixed train / optimize | Unified job submission/status and target controls; lazy selection of the required method provider | Application-owned recipes/target bindings and a selected runner using Core infrastructure; every model-training method uses a Hebe provider without its adaptive campaign; non-training harness optimization retains its selected provider |

An Apollo-only installation with a selected Core interaction package provides a useful Run experience without Diana/Hebe. Diana can independently assess external agents/artifacts through the same interfaces. Missing or incompatible providers produce actionable connection/installation errors without loading unrelated systems. CLI help and initial TUI/GUI navigation must work without all providers. Supported operations share task/artifact identities, status/error semantics, budgets, authorization requests, cancel/resume behavior, and event ordering across the three surfaces; expose unavailable capabilities explicitly rather than inventing defaults or promising immediate feature parity.

Backends own their public API schemas, capability declarations, scientific defaults, validation, permissions, durable state, and domain interpretation. Core interaction clients consume those contracts; test compatible client/backend combinations and reject unsupported versions. UI layout, themes, navigation, and connection preferences belong in Core. Scientific workflow recipes, benchmark configurations, training defaults, and application data remain with their existing owners. A report renderer displays Diana's version-bound conclusion and uncertainty; it cannot calculate a substitute score/confidence or create its own verified badge. Candidate activation uses the target backend's API and actual loaded identity.

Backend execution owns scheduling, authorization, side effects, persistence, cancellation, and recovery. Closing a GUI or detaching a TUI does not itself cancel a job owned by a continuing backend. Work continues only while that backend runs; service-restart recovery requires supported persisted state. Foreground CLI interrupt/exit and background-job cancellation must have documented semantics. Shared interaction code must not replay side effects on reconnect or bypass protected-data access. The frontend is not the security or scoring authority.

The desktop wrapper and web app reuse the GUI implementation where practical. The wrapper manages local installation/service lifecycle and native integration, with explicit window-close versus service-stop behavior. Package the GUI/TUI/CLI independently from the foundation and from heavy optional backends, while allowing a supported installer to assemble a convenient user profile.

### 7.2 Target source locations

These are responsibility locations, not a request to create empty directories or immediately move every application into a `src/` layout. Existing APIs and paths require compatibility review. Business workflow configurations, recipes, and required domain data stay with their application; interaction layout/navigation configuration, shared mechanism examples, and independent test fixtures stay in Core. Data/run directories below hold owning code, schemas, and manifests; actual private or large contents use configured local/external storage and are not committed to Git.

~~~text
AlphaApollo/
  pyproject.toml
  alphaapollo/
    reasoning/               # task execution, planning, public verification
    workflows/               # solving workflow definitions and composition
    capabilities/            # bind Core tools to Apollo roles/tasks/permissions
    sessions/                # long-task and concurrent-branch orchestration
    runs/                    # Apollo running-data persistence, recovery, export
    data/                    # Apollo task/domain data and memory-content bindings
    inputs/                  # public task projections and domain conversion
    targets/                 # validate/materialize/load Apollo model or harness
    integrations/            # rollout/target, optional Hebe training and Diana data bindings
  interfaces/
    api/                     # public execution/target APIs and optional service routes
  recipes/                   # solve, fixed training, fixed harness optimization
  config/workflows/          # Apollo-owned workflow configurations and prompts
  tests/
  docs/

AlphaDiana/
  pyproject.toml
  alphadiana/
    api.py                   # existing evaluation API, evolved compatibly
    engine/                  # evaluation scheduling, validity, lifecycle policy
    workflows/               # system evaluation, diagnosis, artifact verification
    datasets/                # lightweight public training/test interfaces and SDK
      catalog/               # source revisions, membership, and split definitions
      providers/             # source-specific loaders, including Hugging Face
      views/                 # authorized views, preparation, immutable exports
    benchmarks/              # concrete benchmark interfaces and registration
      <benchmark>/           # implementation, dataset binding, protocol, scorers
    data/                    # Diana-specific reference/calibration data bindings
    harness/                 # subject adapters: Apollo, Pi, other agents
    scorer/                  # correctness and judge implementations
    measurement/             # domain measurement workflows and contracts
    diagnostics/             # symptoms, evidence, controlled probes, hypotheses
    verification/            # artifact claims, protocols, coverage, confidence policy
    analysis/                # reducers, coverage, statistics, reports
    results/                 # persistence and identity-linked rescoring
    training/                # controlled sampling/capture when Diana is used
    targets/                 # candidate judge/measurement bindings
  interfaces/
    api/                     # programmatic benchmark/diagnosis/verification APIs
  recipes/                   # datasets, benchmarks, diagnostics, artifact verification
  config/benchmarks/         # benchmark configurations migrated from Apollo
  config/workflows/          # Diana-owned workflow configurations and prompts
  tests/
  docs/

AlphaHebe/
  pyproject.toml
  alphahebe/
    algorithms/
      sft/                   # supervised objectives, token selection, method validation
      preference/            # DPO/other preference objectives, pairing/reference rules
      rl/                    # PPO/GRPO and other RL methods, advantages, update policy
      pretraining/           # pretraining objectives and method-specific orchestration
    campaigns/               # adaptive outer workflows and campaign recipes
    methods/                 # improvement hypotheses and methods using Diana evidence
    control/                 # budget allocation, selection, promotion
    runs/                    # durable history, evidence references, export
    data/                    # campaign data and adaptive selection/synthesis policy
    integrations/            # Diana, Core training runtime, optional engine extensions
    targets/                 # isolated candidate Hebe campaign binding
  interfaces/
    api/                     # fixed training, campaign/target APIs and optional service routes
  recipes/                   # algorithm presets and campaign/improvement recipes
  config/workflows/          # Hebe-owned workflow configurations and prompts
  tests/
  docs/

AlphaCore/
  pyproject.toml
  src/alphacore/
    contracts/               # neutral tasks, results, evidence, training records
    identity/                # version/content identity and manifests
    storage/                 # generic artifact IO, integrity, caching; no dataset API
    generation/              # model invocation and optional provider adapters
    runtime/                 # events, lifecycle, scheduling, hardware/resource detection
    memory/                  # scoped persistence/retrieval/context mechanisms
    tools/                   # reusable tool contracts and implementations
    workflows/               # execution primitives; no application workflow configs
    sandbox/                 # session/pool/isolation implementations
    robotics/                # simulator/backend lifecycle and typed adapters
    jobs/                    # generic job execution, injected method handlers, receipts
    training/
      runtime/               # generic execution; no SFT/DPO/RL/pretraining policy
      backends/              # optional device/distributed/training adapters
  apps/                      # separately packaged user-facing applications
    cli/                     # alpha run/eval/train/optimize/improve; thin dispatch
    tui/                     # terminal workbench over the same operation contracts
    gui/                     # web/desktop workbench and optional backend composition
      run/                   # Apollo execution and fixed-job presentation
      evaluate/              # Diana profiles, diagnosis and verification presentation
      improve/               # Hebe campaigns/candidates presentation
      desktop/               # optional native wrapper and service lifecycle
  packages/
    ui/                      # independently built/tested shared interface components
    client/                  # shared operation/transport clients; public API bindings
    serving/                 # optional infrastructure package, independent of UI/apps
      pyproject.toml
      src/alphacore_serving/
        gateway/             # authenticated endpoint, quotas, bounded admission
        registry/            # logical models, exact identities, replica readiness
        routing/             # external-router adapters and measured routing policies
        control/             # resource leases, launch/warmup/drain/reconciliation
        backends/            # optional vLLM/Ray Serve or resource-manager integrations
      tests/                 # fake-provider lifecycle/routing and optional live profiles
    verl-adapter/
      pyproject.toml
      src/alphacore_verl/     # separate optional distribution and import namespace
  tests/                     # Core-owned tests and public/synthetic fixtures
    performance/             # internal regression workloads, not research benchmarks
  conformance/               # provider/backend behavior suites and fixtures
  environments/              # independently runnable environment profiles
  compatibility/             # dependency policy and tested combinations
  examples/
    ui/                      # component examples without application dependencies
  docs/
~~~

Core directory names use `tools/`, `workflows/`, `sandbox/`, `apps/cli/`, `apps/tui/`, `apps/gui/`, `packages/ui/`, `packages/client/`, and `packages/verl-adapter/`, without an `alpha-` prefix. Python imports retain the unique `alphacore` namespace; do not introduce generic top-level imports such as `tools`. There is one authoritative standalone `alphahebe` distribution after migration, not a second copy packaged inside Apollo.

Hebe's `algorithms/` groups all concrete training methods; the listed subdirectories are illustrative responsibility locations, not a second implementation beside its existing `search/model/`, `integrations/verl/`, and `integrations/megatron/`. Preserve current public contracts and reconcile paths when extracting a method; engine-specific algorithm extensions may remain in optional Hebe integration modules. Core receives only reusable infrastructure, with no parallel SFT/DPO/RL/pretraining implementations or method presets. Algorithm presets belong to Hebe; Apollo's target-specific user recipes still own their target, data choice, objective, and budget.

### 7.3 Interface migration without a duplicate implementation

Start with one bounded user operation and the minimal public backend API it needs. Either the CLI or the existing GUI can be its first consumer, selected by readiness and the amount of existing behavior that can be preserved. Move that interaction slice into the appropriate Core application package. Use a second interface for that same operation to validate API and client reuse before expanding a shared client framework. Neither the second interface nor a complete cross-interface abstraction is a prerequisite for delivering the first slice.

When the existing Apollo workbench is selected, relocate its presentation, assets, client calls, launch packaging, and relevant tests into `apps/gui/`, extracting the needed public backend API where it calls internal code. Preserve user workflows, event/state semantics, identity, authorization, and recovery behavior. A CLI-first slice is equally valid; neither interface must wait for the other. Add an optional desktop wrapper in Core when implemented, and implement TUI capabilities incrementally over validated operation contracts. Do not rebuild a parallel workbench or duplicate business rules in each surface.

A mixed frontend/server module must be split by responsibility: presentation and interaction composition move to Core; Apollo execution/session authority, Diana measurement/verification authority, and Hebe campaign authority stay in their respective backends. Shared mechanisms may move to the Core foundation independently. Temporary legacy commands may forward under an explicit compatibility/deprecation plan; preserve argument/output/exit semantics or document an approved break, and avoid importing optional UI packages into backend base installs.

Acceptance is per interface and operation. Use fake providers and public contract fixtures for independent CLI/TUI/GUI checks; add optional real-backend integration checks for dispatch, identity, authorization, streaming/reconnect, cancellation, unsupported versions, and resource loading. The November 13 refactor/testing/Mac priority can accept an initial contract/CLI or GUI slice; it does not require complete feature parity across all three interfaces.

## 8. AlphaCore packaging and public APIs

### 8.1 Independent foundation and optional interaction packages

Start with one regular `alphacore` Python package (proposed distribution name `alpha-core`), instead of a separate distribution for every directory. Keep contracts/identity imports lightweight, with optional dependencies and lazy provider imports for model SDKs, format-level IO, memory backends, sandbox providers, robotics, and training. Public dataset catalogs/loaders and their dependencies belong to Diana's optional dataset capability. Retain Python >=3.10 as the proposed base; specialized workers may require newer versions. Core's base install must not require Torch/CUDA, simulators, or any application.

The CLI, TUI, and GUI are separate installable interaction applications with their own manifests and dependencies; the foundation has no dependency on them. For additional foundation capabilities, use a separate distribution only where dependency isolation or release cadence justifies it. The optional `packages/verl-adapter/` package has a distinct `alphacore_verl` import namespace and adapts to a pinned official verl installation. It does not contribute another regular `alphacore/__init__.py` or bundle the upstream framework.

The proposed `packages/serving/` distribution uses `alphacore_serving` and packages shared inference infrastructure separately from the base foundation and interaction applications. GPU engines, Ray, and cluster-manager clients are optional provider dependencies. A normal `GenerationBackend` client can call the shared endpoint without installing its control plane; local direct-provider execution remains supported. Operator-owned fleet configuration and tenant quotas belong to this optional serving deployment, while application model-selection policy and scientific workflow configuration remain with Apollo, Diana, or Hebe.

Interaction applications and UI/client support use their own build dependencies, release versions, and tests. Installing the foundation must not build the GUI, require Node or a TUI library, or install Apollo/Diana/Hebe. Installing a CLI or opening the workbench must not require all providers or training dependencies. Backend packages depend only on the foundation capabilities they use, never the interaction applications. Version the public operation/event contracts and test supported client/backend combinations so an interface release does not force a foundation or backend release when those contracts are unchanged.

Illustrative imports below are proposed APIs, not exports added by this RFC:

~~~python
from alphacore.tools import ToolSpec, ToolRegistry
from alphacore.generation import GenerationBackend
from alphacore.workflows import WorkflowRunner
from alphacore.sandbox import SandboxSpec
from alphacore.memory import MemoryStore
from alphacore.jobs import JobSpec, JobRunner
from alphacore.training import TrainingRuntime
~~~

Apollo, Diana, and Hebe declare their actual Core dependency in `pyproject.toml` and import these public APIs normally. Each composes application policy with shared services and injects its target/evaluator/rollout ports. Fixed model-training jobs and campaigns reuse the same Hebe algorithm provider, not necessarily one `JobRunner` implementation. Scheduling, recovery, and budget policies can differ; extract shared runner mechanisms into Core only where reuse is demonstrated. Keep algorithm semantics and provenance/receipt requirements consistent across runners: record the actual method/version, resolved settings, inputs, target/model/backend identity, attempts, outcomes, and costs, together with the applied execution policy. No runner may silently alter the method, relabel uncertain work as success, or replay unresolved effects. Contract tests compare equivalent method invocations without requiring identical scheduling or performance. Keep the fixed algorithm API independently callable without importing/starting campaign control or Diana evaluation. Native engine dependencies load only for a selected backend. The Core foundation has no hardcoded application imports or campaign policy; interaction applications resolve public providers outside that foundation.

An optional application data/job integration may import `DatasetRef` and dataset access functions from `alphadiana.datasets`. Keep that import outside Apollo's base inference and the Core foundation, and ensure Diana's dataset module does not eagerly import its evaluator or subject adapters. A separately packaged SDK is an option if dependency isolation requires it; the API and implementation remain owned by Diana. Worker environments that receive already prepared manifests need neither this SDK nor a Diana service.

Generic numerical/search primitives can be shared Core jobs or adapters when reusable. All concrete training algorithm implementations, method-specific validation, configuration, and Alpha-specific extensions belong in Hebe; reuse by fixed jobs does not move them into Core. Apollo retains task-solving search composition; Diana retains evaluation design; Hebe retains adaptive choice of methods and cross-experiment policy. Non-training harness optimization and generic search are separate ownership decisions. Do not relocate every search implementation merely because it optimizes something.

### 8.2 Initial training contracts

The following APIs are candidates, not a frozen new version. The first extraction preserves the existing rollout/capture fields and validation shared by Hebe and Diana. These records support that capture path; they are not a mandatory universal batch for all training methods. Offline SFT, preference pairs, and pretraining corpora must not fabricate rewards, policy rounds, groups, or behavior logprobs to fit it. Use purpose-specific versioned payloads: Hebe defines training semantics and method adapters; Core provides neutral references, transport, and structural validation.

| Type | Fields |
|---|---|
| PolicyIdentity | weights_digest, tokenizer_digest, chat_template_digest |
| SamplingPlan | round_id, policy, task_ids, group_size, max_new_tokens, temperature, seed |
| TokenTurn | prompt_token_ids, response_token_ids, response_mask, behavior_log_probs |
| TrainingSample | round_id, task_id, sample_index, policy, turns, reward, success |
| TrainingBatch | plan, samples |

~~~python
from alphacore.identity import PolicyIdentity
from alphacore.contracts.training import SamplingPlan, TokenTurn, TrainingSample, TrainingBatch
from alphacore.contracts.training.validation import validate_structure
from alphacore.contracts.training.wire import decode_batch, encode_batch
from alphahebe.algorithms import resolve

batch = decode_batch(document)
validate_structure(batch)
algorithm = resolve("grpo", version=method_version)
algorithm.validate(batch, method_config)
wire = encode_batch(batch, schema="alphahebe.training-batch.v2")
~~~

The example is caller composition for GRPO, not a Core module importing Hebe. Core validates neutral structure, identities, and declared array alignment. Hebe validates method-specific requirements: SFT target-token/supervision rules; DPO pair membership, reference identity and logprob reduction; pretraining targets/masking; and complete GRPO groups and required behavior-logprob/mask semantics. A provider's collection plan still declares group membership and capture requirements; moving algorithm validation must not weaken Diana's capture guarantees. PolicyIdentity retains full SHA-256 constraints. Model names and short fingerprints cannot replace weights/tokenizer/template identity. Preserve batch round/policy consistency, task × sample_index completeness, and token/mask/logprob alignment requirements on the rollout path.

Diana owns public preference/corpus source interfaces and authorized views, while Hebe owns their conversion into method-specific examples, supervision/pairing rules, and reference-model cache semantics. Core may load models, compute requested logprobs, store and transport those artifacts, but must not choose chosen/rejected membership, reference policy, truncation/reduction rules, or label meaning. A DPO reference model is part of the training method, not a mandatory Diana evaluator. Retain existing reference-cache schema/readers and invalidate incompatible identities explicitly; do not silently reshape DPO into an SFT/GRPO sampling request.

For the existing rollout `TrainingBatch` wire schema only, readers retain v1/v2 behavior covered by fixtures and the initial writer explicitly emits v2. DPO reference-cache metadata retains its separate v3 identity contract described in Hebe #54; this is not a schema downgrade or a shared version counter. Moving source ownership does not require renaming historical schemas. Do not add default fields such as metadata for convenience in the first extraction: Hebe's SFT data digest uses canonical mappings such as asdict, so even an empty field may change dataset identity. [E20], [E10]

### 8.3 Evidence and model publication

Introduce TrainingBatchEnvelope explicitly in a later step to associate a batch with per-sample capture references and a collection manifest. Do not silently trim the original Diana archive. Batch and envelope digests use separately versioned profiles.

~~~text
ContentRef:
  uri / sha256 / media_type / schema

TrainingBatchEnvelope:
  batch / capture_refs / collection_manifest

PublishedPolicy:
  step / publication_id / policy / live_generation_handle

CollectedBatch:
  envelope / publication_id

RolloutProvider.collect(PublishedPolicy) -> CollectedBatch
HebeTrainingAlgorithm.run(job, runtime=core_runtime, inputs=manifest, optional_ports=ports)
  -> TrainingReceipt
CoreTrainingRuntime.execute_update(batch, update_spec) -> UpdateReceipt
~~~

A live handle is only for injection within a worker; cross-process communication carries serializable jobs/manifests. The backend checks the live publication before and after sampling, the configured rollout/feedback adapter verifies attestation of actual calls (Diana performs this check when selected), and the receipt links batch/envelope identities to the checkpoint. Comparing caller-supplied strings is insufficient proof of model identity.

### 8.4 Generation and verl boundaries

Generation extraction should first preserve existing GenerationRequest/GenerationResponse/GenerationBackend behavior, batch identity, and ordering. [E21] Verify Diana's parameter-omission, partial-evidence, retry, and timeout rules individually; do not force them into a universal request object.

The optional Core verl adapter can contain generic batch/tensor conversion, adapter-level configuration resources, rollout transport, publication/checkpoint binding, resource lifecycle, and training receipts. Hebe owns SFT, DPO, PPO/GRPO, pretraining, and other concrete method integration, sequencing, admission, objectives, and custom extensions. Core provides runtime capabilities for executing the selected method; it must not hide concrete training implementations, objectives, or method-policy registries in its adapter. Application task configurations and recipes remain with their owners and reference Hebe's algorithm configurations.

Official verl continues to provide workers, the training engine, native loss/advantage implementations, and parameter updates. Hebe can select a supported upstream algorithm and supply an extension through the Core adapter's public capabilities; ownership does not require copying or rewriting upstream code. Backend-specific custom algorithm extensions remain in Hebe's optional integration modules. Record the Hebe method/version, effective configuration and extensions, Core adapter/runtime, and actual upstream commit separately; reject unsupported combinations before allocation.

Apply the same split to Megatron, MLX, and other supported backends: Hebe owns the concrete training method and selects supported upstream behavior; Core adapts generic execution capabilities. LoRA is a parameter-adaptation technique rather than a separate objective: generic adapter injection, tensor handling, save/load, and optimizer execution can remain in Core/upstream, while Hebe owns the SFT/DPO/RL recipe's trainable-parameter selection, target modules, objective, and method validation. Core must not acquire a concrete SFT trainer merely because its backend is local or Mac-compatible.

The reviewed Apollo trainer already has a substantial custom fit(), so a thin adapter is the target, not the observed baseline. [E22] Hebe PR #50 subsequently moved training ownership into Hebe (section 14); extract reusable infrastructure from the accepted Hebe integration rather than rebuilding a parallel Apollo trainer. Inspect extension points in the selected pinned upstream version, preserve numerical behavior, and keep algorithm control/extensions in Hebe. Moving the whole trainer into Core or maintaining a permanent upstream copy is insufficient.

A user recipe or Hebe campaign supplies the target, authorized data selection, objective settings, and budget; the Hebe algorithm validates and executes its method-specific rules. Public training/test datasets are resolved through Diana's dataset interface or supplied as its previously exported authorized artifacts; this does not require Diana evaluation. Core invokes a configured rollout/feedback provider only when the method needs one. When Diana is that provider, its controlled sampling, scoring, and publication checks remain authoritative. A worker consuming prepared inputs can run without installing Diana, provided its selected feedback/rollout provider does not require Diana. SFT consumes selected data artifacts; DPO consumes preference inputs and its declared reference information; GRPO preserves complete groups. Their admission/filtering rules must not be mixed.

### 8.5 Shared team inference, routing, and elastic replica pools

**Serving decision recorded on 2026-11-02:** shared inference capacity and replica lifecycle are infrastructure concerns. Applications select a logical model and control their own work; Core integrates the team endpoint and resource policies; vLLM or another serving engine owns scheduling within a replica. Reuse upstream serving and orchestration capabilities rather than implementing GPU scheduling in Apollo. Shared serving is optional and must not replace the independently usable local profiles.

| Layer | Owner and responsibility |
|---|---|
| Agent/task scheduling | Apollo manages solver branches, task budgets and logical model choice; Diana/Hebe manage their own workflows. Clients use bounded asynchronous calls and do not hold an active generation slot while waiting for a tool or user |
| Shared access and admission | Core serving validates identities, operator-granted priorities, per-tenant/project concurrency and token budgets, deadlines, cancellation and bounded queues |
| Replica selection and fleet lifecycle | Core integrates a serving router/manager for discovery, readiness, load-aware routing, resource acquisition, launch, warmup and drain; one component is authoritative for each replica set's membership and selection |
| Intra-replica execution | vLLM owns continuous batching, KV allocation, prefill/decode scheduling, tensor parallel execution and engine-level admission/resource limits |
| Assessment and optimization | Core exports telemetry and tests its mechanisms; Diana owns formal workload/comparison protocols; Hebe can later optimize configurations against frozen quality/latency constraints, outside the request hot path |

For the discussed eight-GPU example, four independent replicas each using tensor parallelism of two GPUs (4 x TP2) share one logical endpoint. Four replicas can process many concurrent sequences, not just four requests. Pool capacity across the team rather than assigning one replica permanently to each user. This is an illustrative deployment, not a measured capacity claim; model size, precision, context lengths, GPU memory and interconnect determine feasible layouts. MoE DP/EP groups may synchronize across workers and must not be treated as independent replicas without checking their topology.

Two deployment profiles are valid. For a fixed topology, vLLM internal DP balancing can provide a simple baseline; its documented routing uses running/waiting queues. For the explicit requirement to add or release GPUs while serving, prefer independently managed replicas behind a stable external routing endpoint, using an orchestrator such as Ray Serve where appropriate. A fixed `--data-parallel-size` launch alone does not establish hot-resize support. Core handles team policy while the chosen serving layer selects replicas; avoid two competing replica routers or unbounded queues at both layers. See [vLLM DP deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/) and [Ray Serve replica/parallelism configuration](https://docs.ray.io/en/latest/serve/llm/user-guides/cross-node-parallelism.html).

Start with health-filtered, load-aware routing. Consider running/waiting work, prompt tokens, expected generation work and observed latency rather than request counts alone. Add cache-aware routing only when workload evidence supports it: prefer a replica likely to retain an exact compatible prefix, but spill to another replica when congestion outweighs reuse. Session affinity is soft; a single active stream stays with its executing replica. Prefix-cache reuse depends on token/model/adapter identity and cache scope, and saves prefill work rather than output decoding. Independent replicas have separate caches unless an explicit validated transfer layer is configured. Preserve tenant isolation; cache affinity is not authorization. See [vLLM prefix caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/).

Expose one logical model/version endpoint to Apollo, Diana, Hebe and other authorized clients. Proposed optional serving contracts include `ModelRef`, `ReplicaStatus`, and a request context carrying request/attempt identity, authenticated tenant/project, logical model revision, validated service class, deadline, output bound and cancellation. Preserve actual model/tokenizer/adapter identity and usage in response evidence. Administrative ports may support `reconcile_capacity`, `register_ready_replica`, and `drain_replica`; these are proposed contracts, not implemented APIs. Administrative resource authority is separate from inference access. A backend adapter implements them without application imports, and deployments choose one authoritative resource manager/controller rather than racing independent allocators.

If two additional compatible GPUs become available to the resource pool, scale 4 x TP2 to 5 x TP2 by adding a new replica. This does not mean physically hot-plugging GPUs into an eight-slot machine or transparently changing an existing TP2 instance to TP4. The new pair can be on another registered host if placement/interconnect constraints permit; two arbitrary free GPUs need not form a viable TP pair. Use the lifecycle:

1. Acquire an exclusive allocation or explicit resource lease from the configured resource manager. Low utilization does not mean a GPU is unallocated; reconcile any previous owner's processes and memory through that manager.
2. Start the pinned model/runtime configuration, load weights, prepare caches/kernels and run a bounded readiness generation. A process that merely listens on a port is not ready.
3. Register only a healthy, identity-compatible replica and ramp traffic while its caches are cold. Existing replicas continue serving; failed starts never enter the active pool and release only resources owned by that attempt.
4. Scale down by marking a replica draining, removing it from new-request selection, and allowing in-flight streams to finish before unregistering and releasing its allocation. Forced deadlines or failures produce explicit interrupted outcomes; do not silently replay an emitted stream or duplicate application/tool actions.
5. Persist/reconcile launch and drain state across controller restarts. Inference retries are bounded, consume their real budget, and have distinct attempt identities; do not silently substitute a different model/version.

Cold starts include weight loading, initialization and warmup, so additional capacity is not instantaneous. Begin with operator-triggered scale-out/in; add automatic scaling from sustained queue/latency pressure, available allocations and measured capacity. Use minimum/maximum replicas, hysteresis, cooldown and minimum residence time; do not load and unload a model for brief GPU-utilization dips. Scale-out increases pool capacity, not necessarily single-request speed. Observe shared CPU/network/storage bottlenecks and avoid assuming proportional throughput growth. See [Ray Serve deployment configuration](https://docs.ray.io/en/latest/serve/llm/user-guides/configuration.html).

Changing a live instance's tensor-parallel topology is a different operation and is not a general requirement of this design. vLLM Elastic EP offers runtime DP/EP resizing for supported MoE deployments; enable it only in a separately validated model/version/backend profile, not as a universal hot-add guarantee. A replacement-instance rollout remains available when live topology changes are unsupported. See [vLLM Elastic EP](https://vllm.ai/blog/2026-05-14-elastic-expert-parallelism).

Tune per-replica sequence and batched-token limits, chunked prefill and KV memory budgets using representative prompt/output lengths. More admitted concurrency can reduce performance when KV pressure causes preemption/recomputation. Compare feasible replica/TP layouts and concurrency levels under declared service-level objectives: completed tasks and output tokens per second, P95 time to first token and time per output token, queue/deadline failures, per-tenant fairness, KV usage, preemption, startup/drain time and actual resource cost. Keep task quality, model identity and workload fixed. Core gathers/exports metrics and retains independent regression fixtures; Diana owns the formal benchmark/comparison interface, protocol and report. See [vLLM tuning](https://docs.vllm.ai/en/stable/configuration/optimization/) and [production metrics](https://docs.vllm.ai/en/stable/usage/metrics/). No throughput, latency or elasticity result is established by this RFC.

## 9. Development workflow and third-party version governance

### 9.1 Dependency ownership

The AlphaCore repository maintains shared compatibility policy. The alpha-core base package declares only dependencies it actually needs. Applications that use a library directly still declare it as a direct dependency rather than relying on incidental installation through Core.

| Layer | Purpose | Owner |
|---|---|---|
| pyproject dependency declarations | Direct dependencies and supported ranges | The consuming package |
| Shared constraints / sources manifest | Shared version constraints, source URLs/commits, and patch ownership | Core compatibility maintainers and consumers jointly review |
| Complete lockfiles / images | Exact dependencies and build artifacts for a specific environment | That environment's maintainers |
| Tested combinations | Tested application commits, Core versions, environments, and evidence | Cross-repository integration maintainers |

Installing alpha-core does not automatically apply constraints stored in its repository. Installation scripts/CI must explicitly consume a pinned configuration version. Constraints cannot resolve contradictory requirements. Maintain version ranges, complete lockfiles, and actual test matrices separately.

- One Python environment needs a compatible dependency combination. Isolated workers may use different versions, provided their exchange protocols and artifacts are validated.
- Validate verl, Torch, inference engines, CUDA, Python, build artifacts, and images together as a GPU-stack combination.
- Do not copy ordinary third-party packages into Core. Where source or patches are necessary, record upstream/fork commits, patch digests, and maintenance ownership within the relevant adapter/build scope.
- A shared directory does not require a single environment. Diana harnesses and Apollo Robotics/Bio domain environments retain their own lockfiles.
- From the first consumer of extracted code, include Core's version, exact source, effective code/resource digests, and actual import origin in run identity. Do not wait for a later generic manifest API.

Suggested compatibility metadata layout:

~~~text
compatibility/
  policy.toml
  sources.toml
  constraints/
    evaluation.txt
    training-verl.txt
  tested-combinations.toml

packages/verl-adapter/
  pyproject.toml
  environments/<profile>/     # only jointly maintained training environments
~~~

The reviewed baselines already use different pinned combinations: Apollo's verl gitlink is 1876b06d0a3e4e71e06230be10af14492ca8a75b, while Hebe's training pin is 74cebc50d424d91a0de967291cf070907c05a47b. Do not silently align or upgrade them during source migration. [E23]

Apollo's math-evolve and Hebe's evox-problems also pin different SkyDiscover commits. First determine whether they must run in the same environment, then validate a common version or retain isolation. Moving dependency declarations into Core does not itself resolve this difference. [E24], [E25]

### 9.2 Sibling repositories plus editable installation

Use one shared Core checkout for joint development:

~~~text
projects/
  AlphaCore/
  AlphaApollo/
  AlphaDiana/
  AlphaHebe/
~~~

These are independent Git repositories. Folder names are illustrative; existing `*-dev` checkout names can be used. A sibling layout locates source code; editable installation connects that source to a Python environment. Do not replace packaging with permanent `sys.path` or `PYTHONPATH` manipulation.

The following commands illustrate the target setup **after Core packaging and namespace compatibility are implemented**. They are not a tested installation recipe for today's repositories. Run from `projects/` using the Python version selected by each environment profile:

~~~bash
python -m venv AlphaCore/.venv
AlphaCore/.venv/bin/python -m pip install -e ./AlphaCore

python -m venv AlphaApollo/.venv
AlphaApollo/.venv/bin/python -m pip install -e ./AlphaCore -e ./AlphaApollo

python -m venv AlphaDiana/.venv
AlphaDiana/.venv/bin/python -m pip install -e ./AlphaCore -e ./AlphaDiana

python -m venv AlphaHebe/.venv
AlphaHebe/.venv/bin/python -m pip install -e ./AlphaCore -e ./AlphaHebe
~~~

Development/test extras and pinned dependency profiles must be added explicitly when defined. Installing a dependency from a local checkout must still satisfy the consuming package's declared constraints. Third-party dependencies remain installed and resolved normally; editable installation is not dependency isolation.

Pure Python source edits are used by subsequent runs without reinstalling. Restart running workers after edits; reinstall when package metadata, dependencies, or entry points change, and rebuild compiled extensions when needed. Editable and regular installs can differ, so validate built wheels in clean environments outside the checkout. See [pip's local project installation documentation](https://pip.pypa.io/en/stable/topics/local-project-installs/).

Each environment imports the same Core source but has its own dependency set. For in-process Diana-to-Apollo integration, install both compatible packages in the Diana integration environment. For incompatible training/robotics stacks, use an explicit worker interpreter or image and versioned artifacts/RPC. Separate environments do not make another process's package automatically importable.

A fixed model-training integration profile, including SFT, DPO, pretraining, and RL, installs the selected Hebe algorithm capability from the sibling checkout, or connects to a worker with that capability. For compatible in-process development, its environment can use `python -m pip install -e ./AlphaCore -e ./AlphaHebe -e ./AlphaApollo`, with the explicitly selected backend extras/constraints once defined. This is an optional training profile, not the Apollo inference setup; resolve the bundled-Hebe namespace transition first. Importing an algorithm must not start a campaign or eagerly load unrelated methods/evaluators. Record the effective method, runtime, and upstream source identities in editable runs, and validate the same combination from clean wheels.

For public dataset preparation, an optional data/job environment also installs the lightweight Diana dataset capability from the sibling checkout. Keep dataset extras and import dependencies separate from evaluation and GPU stacks. An Apollo-only inference environment needs no Diana installation; a training worker may consume a prepared authorized manifest without installing the dataset SDK. Editable installs do not change which repository owns the interfaces, workflow configurations, or data.

A shared editable checkout changes the code visible to all linked development environments. Record Core/application revisions, dirty state, effective resource digests, and actual import origins; use immutable snapshots and pinned environments for comparisons and promotion evidence. Freeze a candidate before evaluation instead of changing its checkout during a run.

Git submodules remain an optional way to pin source for a consumer, not the default joint-development layout. Three Core submodules would be three independent checkouts, requiring deliberate pin updates rather than synchronizing edits. See [Git's submodule model](https://git-scm.com/docs/gitsubmodules). Existing Hebe submodule pins and provenance guards must be migrated explicitly, not disabled to make sibling imports work. Resolve Apollo's bundled `alphahebe` collision first and verify imported paths; neither editable installation nor submodules solve that collision by themselves. [E26], [E27]

Development can proceed across branches, but each integration test/campaign records an exact compatible commit set. CI and release validation build/install wheels, load packaged resources, run outside source roots, and test supported dependency combinations. Source migration, environment alignment, and version upgrades remain separate reviewable changes.

### 9.3 End-user installation and local profiles

Sibling checkouts and editable installation are the contributor workflow. The end-user target is one installer or supported launcher with guided model/backend setup, visible download/resource requirements, and a working Run workspace. Users should not need to clone four repositories, manage Python environments, install Node, or understand training frameworks to complete the baseline local tasks.

Ship or manage only the components required by the selected profile. Domain tools, Evaluate, Improve, and heavy backends are optional additions. Provide diagnostics for unsupported hardware/dependencies and explicit choices for optional remote execution. Keep model, provider, tool, and task artifacts portable through versioned exports; changing providers should not erase project history.

Installer/update packaging, supported operating systems, model download sources, and minimum device specifications require dedicated validation. No installer, frontend package, API service, or device guarantee is implemented by this documentation PR.

### 9.4 MacBook/Mac mini support and staged model training

All four repositories must have an independently installable and tested Mac path; start native acceleration support with Apple Silicon. A supported profile must perform useful declared work, not just import successfully. Core runs independent mechanism/conformance tests; Apollo runs local inference and tools; Diana runs local assessment/verification; Hebe runs bounded non-training improvement experiments using authorized Diana feedback. Installing these base capabilities must not require CUDA, verl, or unrelated simulator/training dependencies. Record unsupported optional capabilities explicitly.

Core supplies hardware/backend detection, available-memory probes, resource constraints, and scheduling mechanisms. Each application owns the workload configuration and policy selected from those capabilities. Select and validate the combined model/backend, quantization, context, batch/concurrency, tool/environment, and verification configuration. Budget OS/GUI headroom, weights, KV caches, concurrent jobs, simulator/tool memory, and training activations/gradients/optimizer state where applicable. Total installed RAM alone is insufficient; record chip/backend support, actual peak usage, memory pressure, and measured latency as well.

Low-memory profiles can use smaller models, lower concurrency, model load/unload, queued verification, and sequential candidate evaluation. Do not require three resident model copies or simultaneous execution of all applications. Reducing verification scope must remain visible in the report and must not manufacture confidence. Publish measured profiles rather than an untested RAM-to-model lookup; each profile declares supported workloads, dependency versions, local/network requirements, and failure/cleanup behavior. Unsupported heavy simulators or algorithms remain outside that profile; any remote alternative requires an explicit user choice.

Mac model training is a future Alpha integration requirement, not a statement that this documentation makes the current training chain portable. Upstream [MLX-LM](https://github.com/ml-explore/mlx-lm) already documents Apple Silicon generation and fine-tuning, including [LoRA and quantized-model fine-tuning](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md). Evaluate a thin optional backend adapter against the same target/job contracts; retain the separately validated CUDA/verl path. Framework availability does not establish Alpha compatibility or numerical equivalence.

| Stage | Work | Acceptance before claiming support |
|---|---|---|
| Local baseline | Four-repository operation, tests/debugging, and configuration/workflow improvement without training | Independent installs and Core tests, declared local model/tool/verification tasks, bounded Hebe candidate evaluation, actual provenance, no mandatory remote model/judge |
| Initial Mac training | Fixed small-model SFT/LoRA recipes using a Hebe algorithm provider and compatible Core backend | Parameters actually update; loss/masking semantics, memory limits, cancellation, save/resume, and base-weight/adapter identities are tested; a user can run the fixed job without an adaptive campaign |
| Trained-candidate handoff | Apollo loads the produced candidate; Diana compares it with the baseline; Hebe campaigns reuse the algorithm provider through a compatible runner | Validate actual loaded weights/adapter/tokenizer/template, supported conversion if needed, numerical tolerances, held-out outcomes, regressions, and training plus verification cost |
| Additional methods | Selected preference optimization, reinforcement learning, and larger supported profiles | Per-algorithm/backend/model acceptance, including repeated sampling/update publication where required; no implied all-algorithm or all-device support |

Core owns generic backend execution/adaptation; Apollo owns target validation and loading; Diana owns public training/test dataset interfaces and independent evaluation; Hebe owns all concrete training algorithms and adaptive campaign decisions. Application task recipes remain with their owners and reference Hebe methods. Every Mac training stage, including initial SFT/LoRA, is accepted per Hebe-algorithm/Core-backend combination; DPO/RL and other methods retain their later per-method gates. Moving ownership does not make CUDA methods portable or require a CUDA stack in Hebe's base install. Mac support does not require porting the full verl stack or adding every backend to one Python environment. Run platform-specific checks on actual supported hosts and validate built wheels outside editable source trees.

## 10. Migration sequence

| Phase | Deliverable | Gate |
|---|---|---|
| B0: Boundary decisions | Record ownership decisions; product/domain/CLI-GUI-TUI scope, foundation/interaction boundaries, Hebe training algorithms versus Core infrastructure, Diana diagnostic/verification contracts, Mac profiles, eight-scenario/API/schema inventory, namespace plan, and exact baselines | Name dataset, running-data, algorithm, infrastructure, and application-config owners; resolve remaining interfaces and bundled-Hebe/pin transition without waiting for every issue to close |
| B1: Execution/evaluation interface | Diana Apollo adapter, explicit public inputs, Apollo-owned running data and authorized evidence exports | Fixed-task inference behavior is unchanged; protected inputs do not leak into inference; Diana reports and Hebe history retain their own owners |
| B2: Small end-to-end pilot | Reuse Diana #124's AIME pilot; move its benchmark interface/implementation/configuration/evaluation entry point plus loaders/scoring/reports to Diana; establish the Run/Evaluate handoff | Compare fixed evidence across valid, incorrect, invalid, failed, and missing-usage cases; one benchmark owner after cutover, with explicit compatibility forwarding only. This pilot does not establish general research or GUI acceptance |
| B3: Remaining benchmark, dataset, and measurement ownership | Migrate Apollo's remaining concrete benchmarks, configs, and evaluation entry points to Diana; migrate public training/test interfaces and Hebe judge measurement per component; add bounded domain workflows/views | One Diana owner per benchmark; preserve protocol/source identities, protected splits, and domain evidence; dataset access remains independent of evaluator services; accept modules independently |
| B4: Independently usable Core foundation and interaction applications | Extract shared mechanisms with independent packaging/tests; establish separate CLI/GUI/TUI packages and shared client/UI support; migrate existing presentation incrementally and validate Mac profiles | Foundation has no application/interaction dependencies or dataset/business-workflow ownership; optional interaction apps use public APIs/providers and independent fixtures. Backend semantics remain with their owners; conformance and profile checks pass. Coordinate memory/context with Apollo #611 |
| B5: Fixed jobs and Apollo loop | Preserve/migrate all concrete training methods in Hebe and extract generic infrastructure to Core; combine with Apollo target bindings and Diana dataset interfaces/exports; fixed jobs and campaigns reuse the same algorithm provider through compatible, potentially different runners | Accept fixed training per method without an adaptive campaign or mandatory evaluation; validate numerical/publication and target-loading behavior. Accept the Apollo campaign separately with held-out outcomes/regressions and costs; fixed jobs need not wait for it |
| B6: Advanced target capabilities and efficiency | Diana/Core/Hebe/external targets, reproducible efficiency campaigns, and broader supported research/device profiles | Accept scenarios 5–8 independently with fixed reference evaluation, actual candidate identity, explicit activation, and quality-constrained resource measurements; these are not prerequisites for foundational migration acceptance |

Shared-serving work is an optional, separately reviewable B4/B6 track: inventory existing fleet/query-balancing work; establish a stable model endpoint and fake-provider contracts; validate a fixed replica pool; add manual join/readiness/drain and failure recovery; then evaluate automatic scaling and cache-aware routing under Diana-owned comparison protocols. Keep logical model/task policy in applications and extract reusable replica infrastructure into Core. It does not expand the November 13 local/Mac milestone into a production multi-user cluster or live-TP-resizing commitment.

Apollo's embedded alphahebe and the standalone Hebe have diverged. Before a migration that runs them together, decide on one distribution source and align APIs; do not simply delete the copy. Merge necessary fixes for the selected components into each repository's main and pin an actually validated set of commits and environments. Unrelated development can continue; experimental branches do not all need to merge.

Core packaging, identity inventory, independent tests, and sibling development support can be prepared alongside B0/B1. B2 need not wait for every benchmark or all of B4. B3 and B4 proceed per component; do not make either a global barrier to a narrow B5 pilot. Move code, callers, resources, and compatibility tests together. Interface migration follows section 7.3: one operation and its required API, with either CLI or existing GUI first; a second interface validates reuse before broader client extraction, and TUI grows incrementally. These slices can progress across B1–B5 without blocking foundational API integration or standalone backend use. Reuse the existing engine, result store, and reports; do not build a second workflow/evaluation system in the interaction applications.

Foundational migration acceptance is scoped to the components actually moved. Each slice must install and test independently in its declared environment, preserve specified behavior/contracts and artifact identities, and demonstrate real consumer integration with applicable failure/cleanup checks. Record its caller cutover, compatibility/rollback plan, evidence, and remaining limits; fixtures alone do not establish consumer integration. Such a slice may be accepted and released without completing every B0–B5 component, the full Apollo loop, or scenarios 5–8. Keep all eight scenarios as product goals, with B6 and each advanced capability tracked and accepted separately. Completing a foundational slice does not close the umbrella product tracker or imply that an untested scenario works.

B5 preserves method-specific gates: the SFT handoff verifies weight updates and Diana checkpoint reload; GRPO verifies at least two sampling/update rounds using the new publication, with numerical tolerances for tensors/logprobs/advantages on fixed inputs declared in advance. These gates apply to the corresponding method/handoff, not to every foundational slice; accepting a fixed-training slice does not require running the full campaign or every other method. Cover complete groups, masks, tokenizer/template identity, baseline invariance, and failure cleanup. Internal training diagnostics do not replace Diana's independent promotion evaluation.

Accept each additional training method independently. DPO must preserve pair/reduction/reference-cache semantics, actual updates, and downstream checkpoint loading, retaining the existing native/distributed gates in Hebe #54. Pretraining must preserve its objective/masking, update/resume behavior, and declared checkpoint/conversion handoff. SFT token-selection, DPO pairwise, and RL group validation belong in Hebe tests; shared infrastructure checks cannot substitute for them. The expanded ownership does not require every algorithm to be migrated at once or make all these gates November 13 deliverables.

For model training, first inventory the accepted Hebe method/backend contracts and remaining Apollo callers. Keep algorithm semantics and direct numerical tests in Hebe while extracting backend-neutral runtime and supported adapter mechanisms into Core. Validate a fixed method invocation before integrating adaptive campaigns; then prove that both paths reuse the same algorithm provider and preserve semantic/provenance/receipt requirements, even when runners differ. Preserve or deliberately migrate provider IDs, receipts, checkpoints, configuration paths, and resume behavior. Existing Hebe PR #50 and algorithm transfer tasks in section 14 supply starting points, not evidence that the Core extraction is complete.

Apply these numerical gates to declared backend/algorithm combinations; staged Mac SFT/LoRA support does not imply Mac GRPO support. The Mac handoff additionally verifies Apollo's actual loading of the produced weights/adapter and Diana's independent comparison through the target binding. Record unsupported combinations instead of treating a successful job on another backend as portability evidence.

Complete necessary fixes independently. Review relocation, scoring-rule changes, and version upgrades separately. A migration can use a one-time comparison on fixed evidence, but should not maintain two authoritative evaluators indefinitely. Prefer existing execution evidence for comparing old and new scoring so model randomness does not obscure migration differences.

### 10.1 Immediate priority: 2026-10-30 through Friday, 2026-11-13

The user-set two-week priority is **refactoring across all four repositories, testing/debugging, and Mac adaptation**. The window is October 30 through November 13 in Asia/Hong_Kong time, with full working weeks November 2–6 and November 9–13. Plan small accepted slices of B0–B5; this is not a deadline for all B0–B6 work, all eight scenarios, or the complete long-term product.

Start with Diana as the first Core consumer and bring Apollo in promptly as the second real consumer. In parallel, move the selected complete benchmark slice from Apollo to Diana. Hebe can prepare contract and provenance changes immediately and adopt the validated interfaces as they stabilize. Do not wait for every unrelated issue/PR to close, and do not move Diana's entire engine, benchmark/task types, or result semantics into Core.

| Window | Priority work | Reviewable output |
|---|---|---|
| October 30 preparation | Select exact component revisions, owners, relevant active PRs, supported Mac workload(s), and behavior baselines | Scoped child-task plan and compatibility matrix; baseline checks distinguish existing failures from migration regressions |
| November 2–6 | Establish the minimal independently tested Core package and sibling editable/clean-wheel workflow; extract one genuinely shared mechanism with Diana; prepare Apollo adoption and the Diana #124 AIME handoff in parallel | One preserved-behavior Core/Diana slice, Apollo integration evidence as available, explicit public inputs/evidence contracts, first local install/smoke results for each repository |
| November 9–13 | Complete the selected Apollo/Diana migration and second Core consumer; integrate Hebe's bounded non-training path; prioritize regression fixes, provenance, cleanup/recovery, and real Mac acceptance | Reviewed scoped changes across the four repositories, fixed-evidence benchmark parity, a bounded integrated local demonstration, supported-profile documentation, and unresolved blockers with owners/next checks |

Repository responsibilities for this window:

- **Core:** minimal foundation packaging/API and independent tests, one shared mechanism with demonstrated reuse, Mac-compatible dependencies, resource/identity contracts, and one initial interaction operation through either CLI or existing GUI. Validate reuse with the next interface while preserving the same package/dependency boundaries.
- **Diana:** first Core adoption, sole ownership of the selected migrated benchmark, preserved scoring/coverage/failure semantics, and local evaluation/diagnostic checks. Define the claim/report contracts for deeper verification without promising a complete artifact-verification engine in this window.
- **Apollo:** second Core adoption, a clean public execution seam, benchmark migration/compatibility forwarding, and local inference/tool/recovery checks. Resolve the bundled `alphahebe` ownership before co-installation or retain explicit isolated environments while that transition is incomplete.
- **Hebe:** adapt target/Diana/Core contracts and source/import provenance without bypassing safeguards; verify the selected candidate is actually used in a bounded non-training campaign. Use one authoritative Hebe distribution in a co-installed profile.

Testing and debugging are deliverables throughout both weeks, not a final-day activity. For the selected slices, record targeted unit/contract checks, fixed-evidence parity, failure/timeout/cancellation/cleanup cases, real imports and package resources in editable and clean-wheel environments, and a small actual local workflow. Freeze the compared code/config/data/backend versions; use a synthetic or recorded fixture to isolate a contract regression, then run the declared real-workload acceptance. A smoke run is not proof of scientific quality or broad platform coverage.

By November 13, review each scoped deliverable against its recorded evidence and publish passed, failed, unsupported, and not-run checks separately. A component with unresolved blocking checks remains incomplete rather than being declared supported to meet the date. Keep complete CLI/GUI/TUI feature parity, all-domain benchmark migration, exhaustive artifact verification, and general Mac model training on their staged plans. A small training feasibility probe may proceed if resourced, but it must not displace the three stated priorities or block the initial non-training local loop.

## 11. Independent Core validation, acceptance, and rollback

### 11.1 Core is independently developed and tested

Core owns CI and runnable profiles for its foundation and interaction applications. Foundation tests and CLI/GUI/TUI tests using fake providers/public contract fixtures must run without installing Apollo, Diana, or Hebe. Real-backend end-to-end tests use explicit optional integration environments; do not make them prerequisites for independent foundation development. Optional container, GPU, and simulator suites retain their own profiles.

Core's test fixtures, conformance workloads, and mechanism examples remain Core-owned. They must not require Diana's public dataset catalog or any backend application's workflow configurations or private data. Test dataset integration in Diana/consumer suites instead of making it a prerequisite for Core's standalone tests.

Core tests generic training infrastructure with synthetic batches and injected test handlers, covering execution, publication, checkpoint/restore, cancellation, cleanup, and optional backend conformance without Hebe. Hebe owns numerical/reference tests for every concrete training method, including SFT supervision, DPO pair/reference/logprob rules, pretraining targets, RL group/advantage semantics, and update ordering. Optional integration tests bind a Hebe method to a declared Core backend and verify real updates/publication; neither mocked updates nor shared structural checks establish algorithm acceptance. Diana independently evaluates trained candidates where required by the experiment.

Internal performance regression belongs in Core's `tests/performance/`; concrete benchmark interfaces, implementations, configurations, and formal evaluation entry points belong in Diana, as specified in section 3.8.

Optional serving tests run independently with fake engines/resource managers and an injected clock: verify tenant admission/fairness, bounded queues/retries, exact identity filtering, cold/failed readiness, stale registry entries, allocator conflicts, cancellation, stream-safe drain, controller reconciliation, and absence of application/GPU imports in base Core. Optional real-host acceptance adds a compatible replica to a serving pool and removes it while recording existing-request outcomes, warming/draining behavior, resource ownership/cleanup and stable client access. Actual load tests must measure latency-constrained throughput and user fairness; no silent model fallback, dropped successful streams, unbounded duplicate work, or claim that a mocked scale event establishes GPU acceptance.

| Suite | Evidence required |
|---|---|
| Unit and contract | Record/identity invariants, tool validation, ordering, cancellation, scoped memory, workflow lifecycle, optional-dependency behavior |
| Provider/backend conformance | Actual backend behavior, reset and state isolation, resource cleanup, timeout/failure paths, publication identity where applicable |
| Packaging | Built-wheel installation outside source roots, declared dependencies/resources/entry points, actual import origins, no application imports in base Core |
| Performance | Reproducible cold/warm start, throughput, latency distributions, concurrency scaling, token/resource cost, and environment identity |
| Interaction applications and support | Independent CLI/help/dispatch, TUI and GUI fixtures, UI/client builds, accessibility, status/error/event consistency, reconnect, missing/incompatible providers, and packaged assets; no Node/TUI/application dependency in the foundation |
| Consumer integration | Optional Apollo/Diana/Hebe jobs verify public provider/API compatibility with Core interfaces and use of foundation APIs; these do not become prerequisites for independent Core tests |

Core owns local correctness and performance regression checks. Diana owns independent experiment-level comparisons when evaluating a Core candidate; Hebe chooses candidate changes and uses that evidence. A stopwatch or a Core assertion does not need to be relocated into Diana merely because it measures something.

Efficiency acceptance is constrained by preserved behavior, evidence completeness, and isolation. Freeze representative workloads, evaluator code, hardware/environment conditions, warmup/repeats, and acceptance tolerances before the campaign. Pooling cannot reuse private state across tasks. Lowering robotics resolution, physics steps, or horizon changes the workload rather than demonstrating equivalent speed. Replay declared action traces and assess semantic/numerical tolerances; the same random seed does not guarantee identical simulation across devices.

### 11.2 Cross-repository acceptance and rollback

- Apollo's base package can run inference independently without Diana, Hebe, or the training stack.
- Diana can evaluate Apollo in an optional environment while retaining other harnesses; Apollo's base inference does not import Diana. Optional dataset/job integration uses Diana's lightweight dataset interface or prepared exports.
- Public training/test dataset interfaces, source loaders, splits, and authorized views have one owner in Diana. Verify dataset preparation without starting evaluator services, plus prepared-input workers without Diana imports.
- Concrete benchmark interfaces, implementations, registration, configurations, and evaluation entry points have one owner in Diana. Migrate Apollo counterparts with their callers/docs/tests, preserve fixed-evidence results, and retire duplicate implementations; any temporary forwarding is explicit and outside Apollo's base inference.
- Apollo owns running-data persistence and authorized exports; Diana owns evaluation records/reports, and Hebe owns campaign history. Shared memory/storage mechanisms preserve these scopes and retention rules.
- Environment/tool/memory mechanisms are implemented and independently tested in Core. Workflow configurations and application-specific required data remain in their owner repositories; Core keeps its own mechanism options and fixtures.
- Fixed model training and harness optimization use Apollo target bindings and a selected runner over Core execution mechanisms without an adaptive campaign. Every concrete training method uses a Hebe algorithm provider with separately tested semantics; non-training harness optimization retains its selected provider. Dataset access and reward/evaluation dependencies are specified separately; the Core foundation never imports Hebe to select an algorithm.
- Accept foundational migration slices through independent installation/tests, preserved behavior, and real consumer integration as specified in section 10. All eight scenarios remain product goals with runnable examples and capability-specific evidence; scenarios 5–8 are separately accepted advanced capabilities, not blockers for foundational migration. Core foundation and fake-provider interaction tests run without backend applications; real-backend combinations retain their own integration gates. Scenarios 5–8 keep reference assessment outside candidate control.
- Joint development uses verified editable imports from sibling checkouts; clean wheel tests independently validate packaging. Shared tools and workflow mechanisms preserve application permissions and semantics.
- On identical evidence, preserve scores, denominators, coverage, error classifications, and historical digests that are designated unchanged.
- Online self-check, voting, and test-time search behavior is not accidentally removed.
- Validate public/private fields and actual file-access boundaries. Held-out data does not enter training or optimizer context.
- Historical schema names may retain their original prefixes. Upgrade readers before switching writers for new schemas.
- Extracted code immediately participates in execution identity, including Apollo, Diana, Core, benchmark, scorer/reducer, source revision, environment, and model identities.
- Validate package installation, resource loading, and actual import origins outside the checkout. Do not hide dependency cycles with sys.path changes.
- Roll back a complete pinned run combination. Preserve new artifacts and use their corresponding readers; old environments must not rewrite unknown formats.
- List unexecuted GPU/provider/container checks as not run. Import smoke tests do not replace end-to-end acceptance.

### 11.3 Product and domain acceptance

These are future acceptance requirements, not results claimed by this RFC:

- A first-time user completes a declared local baseline task through the installed workbench without cloning repositories, manually managing language runtimes, or supplying a paid model API key. Record download/setup time separately from task time, along with installation failures and recovery steps.
- Supported device profiles record OS/hardware, model/backend/quantization, context and concurrency limits, tool versions, memory/disk peaks, allowed network use, and scope-specific quality/latency targets. No silent remote fallback occurs.
- CLI, GUI, and TUI user interfaces, including Run/Evaluate/Improve presentation, reside in Core interaction applications. Run works with Apollo without Diana/Hebe; Evaluate/Improve use optional compatible providers. Fixed training/optimization does not require Improve. Navigation preserves project/task/artifact identity and authorized projections.
- Long tasks owned by a continuing backend survive GUI reconnects and TUI detach; declared service-restart recovery preserves goals, evidence, checkpoints, and completed effects. CLI interrupt/exit, cancellation and unsupported recovery have explicit semantics; no interface silently replays side effects.
- Installation tests prove that the foundation has no interaction-app/Node/TUI dependency and that backend packages do not acquire interface dependencies transitively. Tool-specific runtimes remain explicit optional capabilities. Help and initial navigation do not eagerly import all providers. Fake-provider suites exercise common operation semantics; separately validated real-backend cases prove public API/version compatibility and authoritative permissions, scoring/confidence, and activation behavior.
- Each selected math, biology, and robotics example has a reproducible baseline, domain-specific acceptance evidence, documented limitations, and a report that separates checked results from hypotheses or unverified claims.
- Compare task acceptance rate, reproducibility, human interventions, end-to-end time, peak resources, and total cost under fixed device/model/budget conditions. Report quality and efficiency together rather than using model size, context length, concurrency, or tool count as proxies for success.
- Improvement campaigns preserve held-out tasks/protocols, account for optimization cost as well as later execution savings, expose regressions, and support selecting a prior validated version. Personal-device defaults do not assume continuous background training.

### 11.4 Diagnostic, verification, and Mac acceptance

These gates extend the proposed architecture; no gate is completed by publishing this document.

- Diana produces system profiles with declared task coverage, quality/reliability/efficiency conditions, missing evidence, and source/resource identity. Diagnostic reports distinguish observations, hypotheses, and intervention-supported findings; controlled cases test that unsupported causal assertions are not presented as established findings.
- Artifact verification exercises supported, contradicted, incomplete, unchecked, and verifier-failure cases against independent references. Reports preserve claim/assumption scope, checks, evidence, resource expenditure, and unverified portions. Changed artifact or relevant protocol/source identity triggers reassessment rather than inheriting a current verification badge.
- Numeric confidence has a defined correctness event/population and independent calibration/validation evidence; report false acceptance, missed defects, coverage/abstention, and calibration limitations. When evidence is insufficient or outside the validated scope, probability is unavailable. Test that additional judge votes or verification budget alone cannot create a verified status or probability.
- Apollo and the workbench expose the actual Diana report, unresolved claims, pending/partial/stale states, and accurate delivery language. A bounded Apollo revision/verification flow works without Hebe; Hebe receives authorized diagnostic findings as hypotheses and cannot consume protected final-acceptance answers to optimize its candidate.
- Each repository has independently validated Mac installation, applicable tests, and a declared useful local path; Core's suite needs no application. Test real package/resource origins outside editable checkouts, resource limits, failures, cancellation, cleanup, and declared recovery. Publish measured chip/OS/backend/model/workload/memory profiles, explicit unsupported combinations, and no mandatory remote inference/judge for the local baseline.
- Mac training acceptance follows section 9.4: actual updates, saved/reloaded candidate identity, supported numerical semantics, resource/recovery checks, independent pre/post outcomes and costs. Additional algorithms and device profiles are accepted separately; no CUDA/verl or upstream feature claim substitutes for these tests.
- Review the November 13 milestone against the scoped four-repository changes and actual test/debug/Mac evidence in section 10.1. Record incomplete checks, responsible follow-up, and deferred work; do not mark the full migration or long-term product complete because the time window ends.

## 12. Roles of the document and tracking issue

Use both:

- One version-controlled Markdown RFC explains boundaries, rationale, alternatives, interfaces, migration, and acceptance. Its status moves from Proposed to Accepted and is revised through subsequent decisions.
- One umbrella tracking issue links a fixed RFC version and records owners, blockers, repository-specific child issues, and phase acceptance.
- Each repository uses child issues and PRs for independently reviewable migration units. Every PR links its child issue and RFC version.
- Publishing or merging a Proposed RFC does not automatically approve implementation. Accepted requires an explicit decision record. Merging the document does not close the overall migration tracker.
- Do not maintain four complete RFC copies across four repositories or turn the tracker into one enormous implementation PR.

This PR does not create Core. Keep the canonical RFC initially at Apollo's docs/design/alpha-system-boundaries.md and coordinate migration through Apollo issue #626; Diana/Hebe child issues link to it. If the authoritative document later needs to move to Core, make that a deliberate migration and retain a forwarding note at the original location.

Section 14 lists existing related work and its relationship to this proposal. The umbrella issue coordinates the additional scope introduced here and reuses existing implementation tasks without reassigning or closing them.

## 13. Decisions still to confirm

The slogan, initial personal-research focus, three domains, open-model-first/local direction, and unified workbench guide this proposal. The four ownership decisions recorded from the 2026-10-29 afternoon discussion govern this revision: Diana's public dataset interfaces, Apollo's running data, Core's environment/tool/memory mechanisms, and application-owned workflow configurations and required data. The benchmark clarification in section 3.8 also establishes Diana as the owner of concrete benchmark interfaces, implementations, configurations, and evaluation entry points, including their migration from Apollo. The October 30 discussion adds Diana system diagnosis/artifact verification, calibrated uncertainty where supported, first-class Mac operation and staged training, and the near-term priorities through November 13. The November 2 decisions place all user-facing CLI/GUI/TUI in Core interaction applications while keeping the foundation independent, and concrete training algorithms in Hebe over Core infrastructure. Fixed model training uses a Hebe algorithm without its adaptive campaign. These decisions do not mark the whole RFC Accepted or any implementation gate complete. The remaining technical decisions include:

1. Exact interfaces for pure inference, formal evaluation, fixed training/optimization, and adaptive campaigns: preserve online public verification/test-time search in Apollo and formal evaluation in Diana; implement concrete training in Hebe over Core infrastructure, with callable fixed methods distinct from adaptive control.
2. Align with the small initial AIME deliverable already proposed in Diana #124 and confirm exact tasks and execution baselines. Do not start a duplicate pilot or assume the existing implementations are equivalent.
3. Whether the public APIs/CLIs selected for cutover may introduce breaking changes, and what compatibility period is required. Relocation must not silently remove entry points.
4. Which exact commits/environments and namespace/pin transition form the migration baseline. A combination of current main branches is not automatically a supported run combination.
5. Exact dataset SDK/export and diagnostic/verification report schemas, plugin/recipe/API and interaction package naming, first optional backends, performance workloads/tolerances, and maintainers/child issues for each component. The user-set November 13 priority window is recorded; individual assignments and detailed delivery commitments still require coordination.
6. The first bounded research workflow per domain, measured Mac/device/OS profiles, initial training backend/model/algorithm, installer/update packaging, and CLI/GUI/TUI/API compatibility and accessibility gates. Keep these measurable; do not infer device support or research capability from the slogan.
7. Verification protocols, independent reference cases, confidence-calibration populations/methods, acceptable false-acceptance and coverage criteria, and resource budgets per supported artifact class. Do not freeze a universal confidence scale before obtaining validation evidence.

## 14. Related work and coordination

The following statuses are a snapshot refreshed on 2026-10-29 and must be rechecked before implementation. Related open/closed issues and PRs were searched across all three repositories using terms including AlphaCore, measurement, evaluation, boundaries, native, GUI, and local, and the directly related items below were read. Publishing this RFC does not automatically close, reassign, or accept those tasks.

| Existing work | Status | Relationship to this RFC |
|---|---|---|
| [Apollo #611: Shared infrastructure and plugins](https://github.com/tmlr-group/AlphaApollo/issues/611) | Open | This RFC details four-system boundaries, packages, and dependency governance. The first memory/context capability milestone remains tracked by #611. Coordinate implementation priorities without silently replacing existing commitments. |
| [Diana #124: Evaluate Apollo in Diana and migrate evaluation](https://github.com/tmlr-group/AlphaDiana/issues/124) | Open | Reuse directly as the B1/B2 workstream. It already covers ApolloAgent, public inputs, result conversion, and a small AIME deliverable; do not create a duplicate child issue. |
| [Apollo #608: Code quality and consistency on main](https://github.com/tmlr-group/AlphaApollo/issues/608) | Open | Treat items affecting migration interfaces as module prerequisites; do not require the entire tracker to close before starting. |
| [Apollo PR #620: Workflow graph/plan/persistence](https://github.com/tmlr-group/AlphaApollo/pull/620) | Open | It is changing execution and persistence ownership. Align with its final API before extracting the corresponding modules. |
| [Apollo PR #622: Pi sampling and compaction usage](https://github.com/tmlr-group/AlphaApollo/pull/622) | Open | It affects the baseline for raw observations and usage on failure. Preserve these behaviors during migration. |
| [Apollo #619: Agent-driven harness optimization](https://github.com/tmlr-group/AlphaApollo/issues/619) | Open | Preserve Fast/Middle/Slow improvement experiments. Its adaptive cheap evaluator is versioned development feedback and must not replace official evaluation standards. |
| [Diana PR #128: Direct VLA](https://github.com/tmlr-group/AlphaDiana/pull/128) | Open | Robotics migration reuses its native benchmark/worker/scoring direction. This path does not require a runtime import of Apollo. |
| [Hebe #11: Measurement agent](https://github.com/tmlr-group/AlphaHebe/issues/11) | Open | Existing requirements and acceptance criteria for judges, protected data, and measurement. |
| [Hebe PR #44: Reference-free judges](https://github.com/tmlr-group/AlphaHebe/pull/44) | Merged | Implementation baseline for physical migration. Merging does not mean every live-model/consumer handoff is complete. |
| [Hebe #14: SFT/GRPO/GEPA/Meta-Harness baselines](https://github.com/tmlr-group/AlphaHebe/issues/14) | Open | Preserve Diana's sampling ownership and existing baseline workflows; migration does not require stopping all experiments first. |
| [Hebe PR #47: Native EvoX RSI recipes](https://github.com/tmlr-group/AlphaHebe/pull/47) and [PR #48: Linux source RSI](https://github.com/tmlr-group/AlphaHebe/pull/48) | Merged | Preserve existing native Pi source/config campaigns, isolated execution, Diana evaluation, and selected-artifact export; general Apollo integration remains separate. |
| [Hebe PR #43: Native GRPO numerical and routing evidence](https://github.com/tmlr-group/AlphaHebe/pull/43) | Merged | Training adapter extraction must preserve its defined support scope, publication checks, and numerical acceptance requirements. |

Hebe #11/#14 currently permit an evaluator-owned implementation to live as a Diana plugin distributed within Hebe. Physically moving formal evaluation logic into Diana is therefore a new ownership decision proposed by this RFC, not a claim that the current implementation violates the original requirements. Preserve existing workflows and acceptance criteria until the decision is accepted and migration is complete.

Additional coordination refreshed on **2026-10-30**: searched open and closed issues/PRs across the three repositories for `Mac`, Diana `diagnosis`, and issues for `artifact confidence` (no match for the latter query). The entries below were read for scope/status; their reported tests were not rerun in this documentation update. Earlier entries above remain the October 29 snapshot.

| Existing work | Refreshed status | Coordination |
|---|---|---|
| [Apollo PR #629: Mac local inference foundation](https://github.com/tmlr-group/AlphaApollo/pull/629) | Draft/Open | Reuse lightweight installation, diagnostics, import-origin checks, and clean-wheel validation rather than creating a parallel setup path. |
| [Apollo PR #630: Bounded local model profiles](https://github.com/tmlr-group/AlphaApollo/pull/630) | Draft/Open, stacked on #629 | Reuse configuration/provenance/resource-profile work. Its bounded local developer experiment is not acceptance of the four-system migration or all Mac workloads. |
| [Diana PR #89: Source-checked offline diagnosis](https://github.com/tmlr-group/AlphaDiana/pull/89) | Draft/Open, stacked on #82 | Reuse source-bound evidence, diagnostic hypotheses, review semantics, and lifecycle behavior; it does not establish general artifact-verification accuracy or calibrated confidence. |
| [Diana #96: Composable execution and analysis APIs](https://github.com/tmlr-group/AlphaDiana/issues/96) | Closed | Preserve the execution/analysis separation and associated API work; a closed tracker is not proof that every live-provider or semantic-judge check is complete. |
| [Diana PR #130: Native EvoX task evaluation migration](https://github.com/tmlr-group/AlphaDiana/pull/130) | Merged | Reuse the established benchmark/runtime boundary and explicit invalid-evaluation semantics. Hebe consumer cutover and broader Apollo/Core migration remain separate. |

The October 30 search found open Apollo workbench PRs #631–#638. The November 2 refresh below supersedes that status; migration reuses the existing implementation rather than starting a second workbench.

**Interaction migration refresh, 2026-11-02:** open/closed PR searches for `workbench` report Apollo #631–#638 and [#642](https://github.com/tmlr-group/AlphaApollo/pull/642) merged. The `TUI` issue search found no relevant TUI proposal. Read [#631](https://github.com/tmlr-group/AlphaApollo/pull/631), [#638](https://github.com/tmlr-group/AlphaApollo/pull/638), and #642 for scope and limitations; their reported checks were not rerun here. Use the existing workbench as the migration source, including chat/state, streaming, approvals, actual execution receipts, asset packaging, and relevant tests. Keep execution/permission authority in the backend when splitting mixed modules. Historical failed daily-use cases in #638 remain evidence, not implicit passes after relocation. Freeze the actual integration revision before implementation; PR descriptions may retain historical stacked-branch instructions even after the live PR state becomes merged.

**RL ownership refresh, 2026-11-02:** searched open/closed issues and PRs across Apollo, Diana, and Hebe for `GRPO`, and read Hebe #14, PR #43, and [PR #50](https://github.com/tmlr-group/AlphaHebe/pull/50). PR #50 is merged and reports Hebe-owned native SFT/GRPO, offline DPO, and pretraining integration without an Apollo installation; its CPU/mock migration checks do not establish CUDA or numerical training acceptance. Preserve that integration and its existing contracts; extract reusable infrastructure to Core without introducing a parallel Learning hierarchy or reverting existing non-RL ownership. Its source-side Apollo cutover and the Core extraction remain separate work. Later pins must be verified against the actual accepted integration revision rather than assumed from the historical baselines above.

The open [RewardFlow #51](https://github.com/tmlr-group/AlphaHebe/issues/51), [CoDaPO #52](https://github.com/tmlr-group/AlphaHebe/issues/52), and [OPD #53](https://github.com/tmlr-group/AlphaHebe/issues/53) transfers were read for scope: they retain method-specific parity/runtime requirements and link the shared integration record. Coordinate with these tasks; closure of their Apollo predecessors does not imply an implemented or accepted Hebe algorithm. This documentation update reruns none of their experiments and changes no assignments or implementation scope.

**Expanded training ownership refresh, 2026-11-02:** the user extends the Hebe-method/Core-infrastructure boundary to all concrete training algorithms. Open/closed issue and PR searches across the three repositories for `DPO` identified the existing [Hebe #54](https://github.com/tmlr-group/AlphaHebe/issues/54), read for scope and remaining gates. DPO already migrated through PR #50; #54 retains native backward/distributed validation, reference-cache and pair semantics, and actual downstream checkpoint consumption. Reuse that implementation and the existing SFT/pretraining work; do not create another backend or treat historical/mock evidence as completed runtime acceptance. This design update leaves those implementation gates open and runs no training experiments.

**Shared-serving coordination, 2026-11-02:** searched open/closed issues across the three repositories for `"load balancing"` and PRs for `"vllm" "serving"`. Read closed [Apollo #106](https://github.com/tmlr-group/AlphaApollo/issues/106), its closed/unmerged [PR #135](https://github.com/tmlr-group/AlphaApollo/pull/135), and merged [Hebe PR #15](https://github.com/tmlr-group/AlphaHebe/pull/15) for overlap. #106/#135 describe logical model selection, replica balancing, fleet lifecycle, and historical load/failure checks; inventory reusable contracts/tests before proposing a replacement, preserving application model policy while moving shared replica infrastructure to Core. Their historical branches and test reports are not proof of implementation in the current baseline or elastic capacity acceptance. #15's training-serving lifecycle is related, but does not establish a team-serving autoscaler. No linked experiments were rerun or tasks reassigned here.

**Migration review refinement, 2026-11-03:** [runner reuse](https://github.com/tmlr-group/AlphaApollo/pull/627#discussion_r4451987188), [migration acceptance](https://github.com/tmlr-group/AlphaApollo/pull/627#discussion_r4451997026), and [first interface](https://github.com/tmlr-group/AlphaApollo/pull/627#discussion_r4452004621) feedback narrows the required abstractions and phase gates. Reuse Hebe algorithm providers and evidence contracts without mandating one runner; accept foundational slices independently of advanced scenario delivery; start a bounded API/operation migration with either CLI or the existing GUI and use the next interface to validate reuse. These refinements preserve the four-repository ownership decisions and optional serving design. Targeted all-state searches for issues containing `migration` and PRs containing `JobRunner` retained #626/#627 as the coordinating workstream; existing component acceptance tasks remain in place.

## 15. Code evidence and baselines

Original read-only review baselines (retained for E01–E27 and E29–E30):

- Apollo b7d7644a37f0ff5abf43b062ac1a0321311287f7
- Diana 40d3c28f0f3f1265c904238a7a4f2404dce62c2a
- Hebe f427f772e7245112ba7f23817febc81e4a53929d

The links below point to explicit review baselines, not necessarily the latest remote state. The later Hebe native RSI observation is pinned separately to 7821fed47adee792d11df03017742569920c2eda in E28. These are static code observations, not a claim that GPU/provider/end-to-end acceptance was run.

[E01]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/scoring.py#L15
[E02]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/report.py#L15
[E03]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/workflows/run.py#L196
[E04]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/grader/declared.py#L14
[E05]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/reasoning/verification/base.py#L3
[E06]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/trajectory/metrics.py#L113
[E07]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/reasoning/robotics/evaluator.py#L132
[E08]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/measurement/dataset.py#L1
[E09]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/measurement/evaluation.py#L20
[E10]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/search/model/selection.py#L25
[E11]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/analysis/measurements.py#L25
[E12]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/learning/on_policy/reward_manager/episode.py#L27
[E13]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/core.py#L152
[E14]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/benchmarks/base.py#L27
[E15]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/benchmarks/aime/benchmark.py#L30
[E16]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/bio/perturbhd/evaluator.py#L18
[E17]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/data_preprocess/bio/target_scoring.py#L88
[E18]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/api.py#L81
[E19]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/diana/sampling.py#L66


[E20]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/search/model/sampling.py#L26
[E21]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/generation/base.py#L397
[E22]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/learning/on_policy/trainer.py#L16
[E23]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/apollo/pin.json#L2
[E24]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/pyproject.toml#L136
[E25]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/pyproject.toml#L19

[E26]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/pyproject.toml#L199
[E27]: https://github.com/tmlr-group/AlphaHebe/blob/f427f772e7245112ba7f23817febc81e4a53929d/alphahebe/integrations/apollo/provenance.py#L13
[E28]: https://github.com/tmlr-group/AlphaHebe/blob/7821fed47adee792d11df03017742569920c2eda/alphahebe/pipeline/pi_native_program.py#L283
[E29]: https://github.com/tmlr-group/AlphaDiana/blob/40d3c28f0f3f1265c904238a7a4f2404dce62c2a/alphadiana/engine/sandbox/base.py#L1
[E30]: https://github.com/tmlr-group/AlphaApollo/blob/b7d7644a37f0ff5abf43b062ac1a0321311287f7/alphaapollo/common/execution/robotics/backends/harness.py#L59
