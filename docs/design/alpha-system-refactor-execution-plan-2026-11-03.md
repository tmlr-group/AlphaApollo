# Four-repository continuous refactor and Mac mini validation plan

Prepared: 2026-11-03 (Asia/Hong_Kong). Status: the M2 ownership migration and package-boundary delivery are complete; pre-server follow-up checks and native M3 acceptance are tracked separately.

Sources: [coordination issue #626](https://github.com/tmlr-group/AlphaApollo/issues/626), [merged RFC #627](https://github.com/tmlr-group/AlphaApollo/pull/627), [local boundary RFC](alpha-system-boundaries.md), and the current source, tests, package metadata, and recent merges of the three populated repositories. This document adds execution order and acceptance methods. It does not replace the RFC or interpret merging a Proposed document as approval for every breaking interface change.

## Current progress

The reviewed Apollo corrections merged in [PR #648](https://github.com/tmlr-group/AlphaApollo/pull/648), followed by package-boundary guidance in [PR #649](https://github.com/tmlr-group/AlphaApollo/pull/649). Core, Diana and Hebe package delivery and bounded actual-main checks also completed. See the [delivery record](alpha-system-refactor-delivery.md) for those exact observations, and the canonical Core [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md) for the current selected combination and remaining preparation/native gates. Historical V3 wheel identities are not the current installation instructions.

Last updated: 2026-11-04 (Asia/Hong_Kong). **All 12 M2 ownership/engineering delivery phases have recorded acceptance within their stated local scope. M3 Linux/CUDA/distributed/scientific/simulator acceptance remains incomplete.** A subsequent pre-server audit identified bounded preparation corrections; do not infer readiness for a selected server profile from this phase count. Those corrections and their checks are recorded separately without rewriting the earlier results. The task-specific human-review waiver remains limited to this task and does not change server requirements.

| Number | Phase | Work | Current status |
| --- | --- | --- | --- |
| 1/12 | P0 | Post-merge baseline, environments, necessary defect fixes | M2 accepted: original baseline failures retained; corrected environments, import boundaries and compatibility defects have actual CPU evidence |
| 2/12 | P1 | Minimal Core package and two real consumers | Accepted: independent Core and two actual installed consumers; original limited 626-core-hash-20261104 evidence plus final six-wheel identities |
| 3/12 | P2 | Public APIs, input isolation, process lifecycle | M2 accepted: public-only execution and input allowlists; strict direct Darwin process isolation refused, tested Docker/emulation alternatives explicitly scoped |
| 4/12 | P3 | Complete AIME evaluation slice moves to Diana | M2 accepted: preparation, formal protocols, public adapter and replay/resume; 12 actual attempts were incorrect, so no quality-success claim |
| 5/12 | P4 | Single Hebe namespace and source verification | M2 accepted: standalone sole owner, both installation orders and forged/drifted source rejection; explicit immutable Diana trust anchor |
| 6/12 | P5 | Hebe evaluators and measurement move to Diana | M2 accepted: canonical evaluator/measurement owners and actual native adapter consumers; optional platform gaps retained |
| 7/12 | P6 | Shared execution, tools, environments, memory move to Core | M2 accepted: inventoried generic mechanisms and their real consumers migrated; independent providers, lifecycle/failure checks and canonical alias identities retained |
| 8/12 | P7 | Remaining existing benchmarks and datasets | M2 accepted: existing data/formal/Bio/robotics owners and resources migrated; unsupported or unavailable graders/assets explicitly reported |
| 9/12 | P8 | Existing CLI and GUI move to Core interaction packages | M2 accepted: all inventoried user presentation moved, legacy forwards preserve supported behavior, installed browser/command checks executed; private worker/developer exceptions documented |
| 10/12 | P9 | Training algorithms and generic runtime separation | M2 accepted: native/HF, DPO/SFT and Megatron owners migrated; actual CPU contracts pass; CUDA/distributed/native Megatron execution remains M3 |
| 11/12 | P10 | Local improvement, actual loading, failure recovery loop | M2 accepted on V3: 17 installed fault/durability cases; actual model 11 initial dispatches/0 resume, zero-score tie retained incumbent; no quality-improvement claim |
| 12/12 | P11 | Final combined regression, compatibility record, delivery | M2 delivered: corrected-runtime and package-boundary merges, bounded actual-main checks, exact independent wheels and installation orders recorded. Later pre-server corrections have a separate current record; native M3 remains incomplete. |

These statuses describe the stated M2 engineering scope, not universal backend support. Phase count is not an equal-weight estimate of time. M3 omissions are never converted into passed checks. P8a/P8b remain subtasks of P8. Further follow-up acceptance names its own candidate, environment and evidence; it does not relabel historical tests.

This table is maintained during execution; it does not imply a background job or automatic monitor has been started.

## 1. Execution decision and completion scope

Continue as one sustained refactor project: post-merge baseline → minimal Core release chain → public API and input isolation → single Hebe source → evaluation ownership migration → shared mechanisms and interaction migration → training separation → complete combined acceptance. Each batch leaves a recoverable code combination and evidence. Unrelated unresolved issues need not block subsequent independent batches.

**Completion of the existing-system refactor** means that existing capabilities have moved to their correct owners together with consumers, resources, configuration, historical readers, and tests; all four repositories install independently; supported Mac paths have real validation; and previously Linux/CUDA/simulator-dependent paths have separate acceptance records. Moving files or passing Mac unit tests does not establish full compatibility.

Use three explicit milestones to prevent scope reduction being presented as complete delivery:

| Milestone | Deliverable scope | Supported conclusion |
| --- | --- | --- |
| M1: four-repository foundation path | Independent Core package; real Diana and Apollo consumers; AIME migration; unique Hebe namespace; one local non-training improvement loop; one Core interaction entry point | The selected foundation slice works on this Mac configuration; this is the RFC priority scope for November 13 |
| M2: existing ownership migration | All inventoried existing benchmarks/datasets/evaluators, shared mechanisms, existing user CLI/GUI, and training methods migrate with owners/callers/resources/tests | Existing code ownership migration is complete; every optional backend must have its actual support status recorded |
| M3: complete platform acceptance | Necessary validation of affected Linux/CUDA/distributed/real simulator paths on corresponding hosts | Only then can these native backends be described as accepted for this refactor |

Continue from M1 to M2; the AIME pilot does not complete all benchmarks. M3 checks unavailable on this machine remain incomplete, never passed. A complete new TUI, comprehensive scientific confidence calibration, Diana/Core/Hebe self-improvement, highly available multi-GPU serving, and Mac ports of every algorithm are later RFC capabilities tracked separately from existing migration. Mac SFT/LoRA can follow the main path with separate acceptance.

## 2. Facts established during planning

### 2.1 Repository and machine baseline

| Item | Observation |
| --- | --- |
| Apollo | `a7697092b32cbdef519597c76f1edda128c7b99e`, main; only untracked `.pnpm-store/`, to remain untouched |
| Diana | `64e1ff754ed98e3319ec4bf6c29b2d96bcf7753c`, main, clean |
| Hebe | `e5bfc10ad66b72535bfcb5d56618d2c4e3526f9f`, main, clean |
| Core | Repository exists; main has no commit or product files |
| Hebe → Diana | Gitlink and pin both reference the Diana SHA above; local submodule not initialized |
| verl | Apollo and Hebe both pin `1876b06d0a3e4e71e06230be10af14492ca8a75b`; not initialized |
| Machine | Mac mini, Apple M4, 10 cores (4P+6E), 16 GB, arm64, macOS 26.5.2 |
| Disk | About 109 GiB available when observed; measure again during execution |
| Default Python | Homebrew 3.14.6; none of the four projects installed, so this is not a ready development environment |
| Auxiliary runtimes | Desktop-bundled Python 3.12.14 and Node 24.22.1; Node absent from ordinary shell PATH |
| Other tools | Git, clang, Docker CLI, and `/usr/bin/sandbox-exec` present; pre-execution `docker info` succeeded, daemon 29.6.1; required images and actual harness execution unverified; uv/cmake absent from PATH |
| Model cache | llama.cpp b11960 directory and Qwen2.5 0.5B Q4_K_M / Qwen3 4B Q4_K_M files exist; hashes, startup, and inference not rechecked during planning |
| Model ports | Doctor could not connect to 8080/8000/11434; this does not prove no other services exist |
| Combined compatibility | `docs/development/compatibility.md` explicitly has no jointly validated combination |

Planning executed Git status/history/submodule queries, hardware/tool probes, the stdlib doctor, key source reads, and static checks. All 1,097 tracked Apollo Python source/test files parsed as AST; audited Diana/Hebe Python sources also parsed. This is neither line-by-line review of every source nor runtime verification. **No pytest, wheel build, browser product acceptance, or real-model test was run during planning.** Apollo/Hebe import-origin doctor conditions were unmet because packages were not installed. Some hardware probes returned null; machine and memory details came from a separate system information query.

### 2.2 Older documentation that cannot be copied as current truth

1. [Diana #124](https://github.com/tmlr-group/AlphaDiana/issues/124) was verified in Chrome as closed on November 3 with **not planned**, not implemented. Reuse its AIME/Apollo design where appropriate; cite its status in execution records, without reopening it or claiming it as delivered prerequisite work.
2. RFC section 9.1 describing an older Hebe verl pin is a historical snapshot. Both repositories now share the same pin. Preserve it rather than upgrading incidentally.
3. Old branches, main SHAs, and historical test counts in Mac documents do not describe the current combined version; `mac-daily-workbench.md` explicitly retains acceptance gaps.
4. Recent Apollo #605/#620/#622/#640/#645, Diana Pi timeout/context and dashboard/VLA merges, and Hebe #55–#63 history/Pi/EvoX changes need testing as the current combination. No specific runtime defect caused by these merges has yet been statically established.

## 3. Concrete risks that determine execution order

The following separates confirmed structural/interface differences from consequences requiring runtime verification. It does not assert that every current main path fails.

| Risk and source evidence | Execution and acceptance |
| --- | --- |
| Apollo `pyproject.toml:205` packages both `alphaapollo*` and `alphahebe*`; `scripts/check_package.py:25` requires both to belong to the Apollo distribution | Adapt real callers and package/doctor/wheel checks before removing bundled distribution; both install orders must have one Hebe owner |
| Of 49 bundled Hebe Python files, 34 match and 15 differ; standalone `run_prompt_search` requires `optimizer_resolver`, absent from Apollo `applications/optimization/adapters/prompt.py:104` | Test real caller → standalone runner → registry first; the existing mocked runner masks this incompatibility and cannot justify switching |
| Hebe `integrations/diana/provenance.py:59` requires imports from a clean Git source at the exact pin and rejects wheels | Add explicit development source snapshots and immutable wheel identity; retain wrong-source/drift rejection, without removing guards or injecting paths |
| Diana `BenchmarkTask` contains ground_truth; `benchmarks/base.py:110` returns the original object as public_task by default | Apollo adapter must allowlist public input; verify prompts, metadata, attachments, mounts, logs, and tool context contain no protected data |
| Apollo and Diana AIME differ in ID precedence, revision binding, gold validation, and scorer | Freeze data and saved outputs; retain an explicitly versioned migrated protocol in Diana; never silently replace integer_answer with numeric |
| Diana and Hebe both register `evox_native`; Diana registry silently overwrites | Record baseline class/module/digest; retain only Diana implementation after switching and test independence from import order |
| Apollo `workflows/data.py:40` eagerly imports graders/prepared loading; `config.py:58` imports BioGradingConfig | Split pure execution from optional evaluation/data entry points before migrating evaluation, so base inference does not require Diana |
| Apollo `workflows/selection.py:22` uses gold-free answer extraction/equivalence for online voting | Move formal scoring to Diana; retain online inference primitives or extract to Core on demonstrated reuse, rather than moving the entire grader package |
| `workbench/recovery.py:72` hashes all Apollo code/assets and relative paths and binds package origin | Record every executing component from the first Core adoption; upgrade readers/identity before writers; readable historical chat does not mean automatic resume is safe |
| GUI worker/resource paths hardcode Apollo and services call private runtime/recovery APIs | Extract public backend operations first; presentation/assets/client move to Core, while permissions, run data, and recovery authority remain Apollo-owned |
| Hebe `ModelTrainingRequest` supports only sft/grpo and requires SamplingPlan; verl jobs require GPU/evaluation envelopes | Separate method-specific inputs and optional ports first; DPO/pretraining/offline SFT must not fabricate RL sampling or move the whole request to Core |
| Darwin RLIMIT_AS is not an effective hard memory limit; Diana native runtime and Apollo approved-Python have different isolation models | Preserve each isolation level and cleanup; resource profiles distinguish hard limits, monitoring, and active termination without weakening isolation for reuse |
| Diana Pi/DeepSeek `runtime=process` leases read `/proc/<pid>/stat` and cleanup scans `/proc`; related tests are skipped wholesale outside Linux | Confirmed platform blocker for native Mac comparisons: implement/test Darwin identity and descendant cleanup, or separately validate a usable container path |

Additional evidence includes `AlphaHebe-dev/tests/integrations/diana/test_safety.py`, `test_measurement_contracts.py`, `AlphaDiana-dev/tests/engine/test_native_program.py`, and Apollo `tests/workbench/`. Extend existing consumer tests rather than creating a second execution/evaluation framework.

## 4. Local environments and resource scheduling

Create separate baseline, development, and clean-wheel environments. Multiple environments are acceptable; execution load stays bounded. Do not put all extras into one environment.

| Environment | Purpose | Initial configuration |
| --- | --- | --- |
| Apollo CPU | Post-merge and post-migration full non-Learning regression | Preserve Python 3.10/3.13 matrix; `dev,bio`, `build>=1.2,<2`, exact VLA harness pin; run versions sequentially |
| Diana local | API/results/analysis/dashboard, AIME, native EvoX | Python 3.12; `analysis,evox-native,dashboard` plus pytest/build; no default `all`/ROCK |
| Hebe core | Independent base tests without Diana/GPU | Python 3.12 plus `dev`; complete original 3.10/3.13 matrix later |
| Hebe integration | Pinned Diana, Pi, native and method adapters | Separate from core; record exact Node/Pi SDK/pnpm versions |
| Core base | Independent installation/mechanisms/contracts | Python 3.12; no Apollo/Diana/Hebe/interaction package/Torch; eventually 3.10/3.13 |
| Four-repository integration | Real public API combination after namespace switch | Begin Python 3.12; resolve duplicate Hebe/provenance first; explicit worker environments for incompatible dependencies |
| CPU training contracts | Installable CPU numerical, process, and artifact contracts | Separate Python 3.12; do not assume Triton/FlashAttention/full verl installs on Mac |
| GUI and clean wheels | UI fixtures, real browser, out-of-tree validation | Node 24; Apollo pnpm lock and Diana npm lock; do not incidentally unify frontend tooling |

Auxiliary runtimes may create venvs, but project dependencies must not be installed into the desktop-bundled environment. Check for native 3.10/3.13 interpreters or provision them for tests. Record actual versions; Node 24.22.1 versus Hebe CI 24.19.0 must remain traceable and is not the same test environment.

Make Node 24 visible in task subprocess PATH. Provision Apollo `pnpm@11.25.0` and Hebe Pi CI `pnpm@11.19.0` without global overwrites. Apollo Playwright uses `channel: "chrome"`; verify that the test process can launch installed Chrome. Installing ordinary Chromium does not automatically meet this setting. Keep project dependencies and tool caches separate from desktop runtimes.

Initial resource budgets, subject to measurement:

- At most one model service and one heavy candidate worker at a time; schedule execution, evaluation, training, and GUI builds sequentially. At most two lightweight ordinary test processes; isolation/port/lifecycle tests run serially.
- Reserve about 4 GiB for the OS, Chrome, and other apps; inspect available memory and pressure before heavy work. Single-process RSS does not measure all unified memory use.
- Reuse the cached 0.5B model for wiring tests and 4B for declared tool/interaction acceptance. Verify hashes, backend build, template, context, and decoding against existing manifests first. The 0.5B model cannot establish mathematical quality or reliable tool calling.
- Start concurrency at 1 and service CPU threads at 4. Use measured context profiles without automatic expansion. Do not simultaneously maximize model, GUI, and candidate memory loads.
- Budget 25–50 GiB for venvs/wheels/caches/temporary evidence and retain about 30 GiB free. Pause new heavy jobs if insufficient. Remove only clearly task-owned reproducible artifacts, never user chats/data/other task caches.
- Measure time and peak resources with a fixed small workload first. Ordinary tests at 15–30 minutes and native/combined checks at 30–90 minutes are initial scheduling windows only. Diagnose timeouts instead of changing thresholds or marking unfinished checks passed.
- Record task-owned PIDs, ports, and directories. Terminate only verified task-owned processes; use free ports rather than killing unrelated model services.
- Record model downloads, optional network tools, and remote execution separately. The local base path must not silently use a paid provider.

## 5. Continuous batches and gates

Batch numbers are execution-ledger identifiers; B0–B6 retain RFC mappings and do not require global phase barriers.

### P0: freeze the post-merge combination and fix necessary baseline defects (B0)

1. Record full SHAs, working-tree status, submodule gitlinks, resource/schema/config digests, interpreters, dependency resolution, and wheel origins. Preserve existing untracked directories.
2. Create an independent read-only baseline snapshot/checkout for comparison and use isolated development directories. Core has no first commit; establish an installable minimal project before ordinary worktree management rather than applying a generic no-HEAD-incompatible script.
3. Inspect conflict markers, imports/registration, package data, CLI arguments, and merge intersections. Prioritize Apollo #605/#640 changes to `workflows/_resources/runtime.py` consumed by #645, plus combined Diana/Hebe Pi `timeout=None`, budgets, and context settings.
4. Run section 8 baseline commands. Classify failures as environment incomplete, existing defect, or attribution pending; save failing cases and reproductions. Permission/OS limitations are explicit gaps, not reasons to change skips to manufacture green results.
5. Fix defects blocking a migrated path in separate regression-backed changes before declaring usable combination C0. Track unrelated known failures without requiring the entire historical backlog to be cleared.
6. Freeze historical samples: AIME public/private, valid/incorrect/invalid/failed/unknown usage; chat/recovery/model manifests; Hebe artifacts/CAS/lineage/replay; training wire v1/v2 and DPO cache v3.

For suspected merge regressions, use identical interpreter/dependencies/fixtures in independent checkouts to reproduce current main and relevant merge parents, then bisect the relevant range if needed. The ledger records first failing SHA, current reproduction, affected callers, whether failure predates migration, fix commit, and regression test. Old PR checks alone do not establish attribution. Separate defect fixes from physical migration commits. Pause the affected slice for unresolved correctness issues and continue independent work.

**Exit:** tests collect; migrated paths have no unexplained failure; known gaps have scope and reproduction; baseline manifest is reproducible. This does not yet justify “the whole system works.”

### P1: minimal Core package, dependency rules, first real dual consumer (B4)

- Create `src/alphacore`, `pyproject.toml`, independent tests, basic CI, license/provenance, and a compatibility-combination format. Base Python remains >=3.10; do not prebuild an empty architecture tree.
- First slice: streaming `file_sha256`. Apollo `common/generation/local.py:189` and Diana `harness/pi/harbor_results.py:232` both hash in 1 MiB chunks and provide existing production consumers. Move to a neutral Core storage/identity API; switch Diana first, then Apollo model/artifact validation.
- Preserve caller exceptions, permissions, and file semantics; do not also change canonical JSON, tree digests, symlink policy, or historical schemas. Necessary old public paths are thin forwarding functions only.
- Include Core revision, effective code/resource digest, and actual import origin in execution identity from the first run.

**Exit:** Core wheel/tests have no business dependency; Diana evaluation artifacts and Apollo model/file checks actually call Core with identical results; three wheels combine outside source trees. This validates a release chain, not completion of all infrastructure extraction.

### P2: lifecycle and public input/evidence APIs (B1/B4)

- Compare real consumers such as Apollo `common/execution/process_group.py` and Diana `harness/_internal/native_process.py`; extract shared owned-process/TERM/KILL/wait primitives. Retain Linux `/proc` identity, Darwin EPERM/reaping, and business teardown policy where appropriate.
- Implement Darwin support for Diana process mode first: `native_process.py:44,99,124,167` currently assumes Linux leases and `/proc`; `tests/harness/test_native_process.py:19` skips Mac. Test process creation identity, ownership, detached children after leader exit, TERM/KILL, cancellation/restart cleanup, and PID reuse rejection. Simply deleting `/proc` checks is insufficient. A container alternative requires separate Podman machine/arm64 image/actual harness validation; Docker CLI presence proves none of that.
- Diana `engine/native_runtime` is a later possible Core sandbox slice including worker, C guard, resources, and tests. It cannot directly replace Apollo approved-Python with its Docker network/read-only/resource limits: these are different contracts.
- Expose a minimal Apollo pure-execution API using existing `run_workflow`, records, and persistence, without another runner. Provide task/status/events/cancel/supported recovery/authorized export and target identity.
- Add an optional Diana Apollo subject adapter passing only task ID, problem, and allowed public attachments. Diana retains gold, formal protocol, and score. Sentinel-secret tests cover JSON, prompts, logs, tools, working directories, and mounts; removing DTO fields alone does not establish isolation.
- Diana ordinary host process mode is suitable only for trusted public tasks. A separate cwd/HOME and filtered environment do not restrict same-user file access; fixing Darwin cleanup does not create a protection boundary. Gold/holdout/promotion profiles need an OS/container canary-read rejection gate. An ordinary run with no observed leak is insufficient evidence of access isolation.
- Output projection preserves solver/verifier roles, branch/iteration/tool-call IDs, usage from all actual calls, partial evidence, and finish reasons; unknown stays unknown. Clean temporary paths only after archival. Identical role/text must not merge distinct tool calls.

**Exit:** public API and real adapter execute the complete engine with a fake model; cancellation, timeout, partial output, duplicate delivery, restart, and cleanup have observed outcomes. Diana base still runs existing harnesses without Apollo installed.

### P3: complete AIME slice belongs to Diana (B2)

Use #124 as historical design input and create the corresponding current execution-ledger item, independent of its closed state.

1. Move Apollo AIME source revision/local digest, public/private preparation, manifests, formal scorer, protocol/repeats/report, and related config/tests/callers to Diana. Apollo retains solver recipes, online verification, and run data.
2. List existing protocol differences: Apollo ID precedence `id → problem_idx`, Diana the reverse; Apollo gold is an integer in `[0,999]`; Diana loader does not pass a pinned revision; Apollo `integer_answer` differs from the existing Diana AIME recipe's explicit `numeric`.
3. Preserve a version identity for Apollo's original rules and retain Diana's numeric recipe. One owner may offer distinct explicit protocols. Scoring unification is a separate change, not part of relocation.
4. Golden corpus includes `204`, `0204`, `204.0`, `+204`, `204.00001`, fractions/percentages/units, multiple boxed/think/answer blocks, JSON, empty/invalid/overlong numbers, and correct/incorrect/unscorable/execution-failed/unknown-usage/duplicate records. Compare scores, statuses, denominators, coverage, IDs, and resume completeness.
5. Freeze 3 AIME task IDs, data fingerprint, model/budgets/tools, one attempt per task per system, and disabled evaluation retries. After the P2 Mac process/container gate, run Apollo and Pi against the real local service and record all failures/wrong answers; then add DeepSeek harness's compatible local endpoint path. If that platform gate is unmet, first validate Apollo and Diana DirectLLM, without claiming Pi/DeepSeek comparison complete or automatically switching to cloud.
6. A separate tool task must actually execute Python `sum(range(1,11))` and retain a trace; answering 55 directly does not pass tool-chain validation. Scoring replay must not call the solver again.

**Exit:** Diana owns the selected AIME lifecycle; fixed-evidence parity passes; real runs reopen for analysis/rescoring; resume does not duplicate final samples; old consumers are switched or explicitly thin-forwarded. Three tasks cannot establish a system ranking.

### P4: unique Hebe namespace and source-verification transition (B0/B5)

- Compare API/behavior for all 15 differing bundled files and adopt standalone fixes/capabilities; do not overwrite standalone with older sources.
- Apollo prompt adapter injects the actual optimizer resolver; collector supports and enforces `timeout_s`. Preserve complete workflow trials, role restrictions, stale-patch rejection, independent promotion preflight, candidate-local outputs, and error propagation.
- Specify old-reader/new-writer rules for prompt/workflow records, new ArtifactVersion fields, lineage/codec/mutation. A valid schema upgrade need not be byte-identical; never bulk-rewrite historical artifacts.
- Provide two explicit Hebe provenance modes: development records dirty/source/resource identity without claiming formal promotion; validation/release uses frozen source or wheel manifests and rejects drift. Ordinary wheels without `.git` must pass a predefined immutable-identity check.
- Update Apollo package discovery, optimizer optional dependencies, doctor, check_package, check_wheel, launchers, and docs together. Remove bundled distribution and duplicates after validation. Unreleased internal paths can switch in coordination; externally consumed public entry points get an explicit migration period.

**Exit:** Apollo→Hebe and Hebe→Apollo installation orders have no file overwrite; `alphahebe` has one distribution owner; Apollo-only inference needs neither Hebe nor Diana. Integration tests use actual runner/registry/controller/collector and replace only the model, never the cross-repository seam.

### P5: Hebe evaluation and measurement move to Diana (B3)

- Resolve duplicate `evox_native` registration first: retain Diana's formal benchmark/scorer and switch Hebe to a public provider. Registry class/module/source digest must not depend on import order.
- Migrate `integrations/diana/measurement` dataset/calibration/scorer/evaluation/runtime/protection rules in slices. Hebe retains candidate binding, authorized observation projection, search, and promotion.
- Preserve HLE-Verified versus HLE and reference-free versus existing llm_judge distinctions; similar names do not make these identical protocols.
- Compare old/new reports, score/invalid/coverage/cost/calibration, secret redaction, and feedback access on fixed input. A judge failure is not a candidate score of zero.

**Exit:** Hebe improvements use the same protected evaluation standard; each migrated benchmark has one authoritative implementation; independent holdout does not enter optimization inputs; historical replay/history remains readable with identity checks.

### P6: continue extracting shared mechanisms by consumer (B4)

Implement in this order, each as an independent slice:

1. Neutral identity/content references/atomic file IO/CAS primitives. Hebe retains campaign schemas, lineage, and promotion authority.
2. Generation request/response/provider and actually used clients. Preserve token/mask/logprob/batch order, unknown usage, omitted parameters, retry/timeout semantics; do not fabricate trainable token data from text.
3. ToolSpec/registry/schema/dispatch/timeouts/cancel and generic file/HTTP/MCP implementations. Business grants, task binding, protected scoring, and mutation policies remain with their owners.
4. Sandbox/session/pool/reset/close and reusable robotics adapters. Creators close their resources; consumers do not destroy borrowed clients. Test thread/process constraints and cross-task state leakage.
5. Actually shared workflow step/concurrency/checkpoint primitives. Apollo WorkflowConfig and solving policy, Diana evaluation scheduling, and Hebe campaign scheduling do not become a universal DSL/Runner.
6. Scoped memory/storage/retrieval/lifecycle. Apollo session/project memory, Diana evaluation context, and Hebe history retain separate namespaces/ACLs/retention. Preserve #611 memory/context goals; private user data does not move into Core.

**Exit:** every slice has independent Core fixtures, at least one switched real consumer, and applicable second-consumer evidence. Final shared boundaries have demonstrated reuse and old implementations have explicit disposition. Copying directories while original callers still execute old code is insufficient.

### P7: cover all remaining existing benchmarks and datasets (B3)

Each row is an independently acceptable batch that may develop alongside P6/P8. Move data sources, protocols, configuration, entry points, tests, and resources together.

| Batch | Existing scope | Migration requirements |
| --- | --- | --- |
| prepared/custom | Apollo prepared core/io/csv/custom and Diana custom | Preserve public/private manifests, source revisions, authorized uses, loader APIs; Diana dataset use does not start evaluators |
| Hebe bench | EvoX native/problems, circle-packing-container, HLE-Verified, ALE-Bench | Reuse existing Diana EvoX; candidate/source submission and promotion adaptation remain Hebe-owned |
| Mathematics/programming | ALE-Bench, AlgoTune, HorizonMath, formal circle-packing measurement | Existing Diana mesh/routing does not replace these families; public checkers/solver search remain Apollo/shared tools |
| Deep Search | BrowseComp, BrowseComp-ZH, GAIA, xbench-ds | Loaders/benchmark config move to Diana; preserve truthful status where official scoring is not integrated |
| Deep Research | DeepResearch-Bench, DeepResearchGym, DeepConsult | Same; `grader_not_integrated` must not become false success after migration |
| Robotics | Existing LIBERO/LIBERO-Pro, RoboCasa, RoboDojo, VLABench, CALVIN portions | Reconcile protocol identity with Diana LIBERO-Pro/RoboCasa; compare task/episode/seed/reset/horizon/retry/denominator individually; preparers do not imply implemented evaluators |
| Bio | Existing Gene Discovery/Replogle/PerturbHD and Drug Perturbation data/formal scoring lifecycle | Move source registry, splits, protected labels, freeze, evaluator image/config together; separate STATE execution/tools by business/mechanism ownership |

Regress all 12 existing Diana registry keys: `aime`, `gpqa_diamond`, `hle`, `imo_answerbench`, `mmmu_pro`, `swe_bench`, `terminal_bench2`, `math_optimization`, `evox_native`, `liberopro`, `robocasa`, `custom`. Lazy imports/wrappers must not break existing harnesses beyond Apollo/Pi/DeepSeek.

**Exit:** every item explicitly states migrated-and-validated, retained-but-unvalidated-on-this-Mac, or originally-unimplemented. No unexplained owner/caller remains. Incomplete items cannot hide behind “all benchmarks migrated.”

### P8: existing CLI/GUI move to Core by operation (B4)

Start with a small `Run` CLI operation, then the same existing workbench operation to validate reuse. If the GUI public API matures first, order may reverse without changing architecture.

P8a (M1) is one minimal Run interaction and its public provider. P8b (M2) covers remaining existing CLI/GUI, reuse by a second interface, and complete resource/history compatibility. P8a is part of the foundation path; M1 requires a Core interaction entry point.

- Package Core foundation separately from `apps/cli`, `apps/gui`, and future `apps/tui`. Backend installation does not require these apps; help/initial navigation does not load every backend.
- Split Apollo workbench: chat/session/task/recovery/permission/target-loading APIs remain Apollo; forms/navigation/rendering/assets/provider composition move to Core. Generic model process lifecycle can move to Core mechanisms after a clear interface exists.
- Move Diana dashboard frontend/CLI presentation to Core. Expose job_manager execution/cancellation/persistence authority as a Diana public provider rather than moving the entire backend as if it were a page.
- Move Hebe user CLI/parsing/rendering to Core. Private worker/container entry points ship with the appropriate business/mechanism package; not every `__main__.py` is a user interface.
- Reuse Apollo's native JS and Diana's React pages; avoid an unrelated framework rewrite. Extract `packages/client/ui` only where two actual interfaces demonstrate commonality.
- Migrate hardcoded worker modules, resource paths, package data, schema exporters, launchers, and frontend test paths. New checkpoints use multi-component identity. Historical chats rebind via existing explicit “Use current setup” semantics, never automatic write-operation replay.
- Preserve existing user-state directories or provide explicit verifiable copy migration. Retain old request paths as historical evidence. Browser-origin changes affect localStorage, so handle drafts/preferences explicitly. Distinguish closing a window, disconnection, stopping background service, and task cancellation.

**Exit:** all existing Run/Evaluate/Improve/fixed-job interfaces are mapped. Missing provider, wrong version, SSE reconnect, Stop, approval/rejection, recovery/old data, and static assets pass with clean wheels. New TUI capability is incremental and is not described as an existing complete TUI.

### P9: existing training methods belong to Hebe; generic runtime to Core (B5)

Implement fixed jobs before campaigns. Both use the same Hebe algorithm provider, semantics, and receipt, although scheduling/recovery runners may differ.

| Method | Hebe retains | Core/optional adapter may receive | Key acceptance |
| --- | --- | --- | --- |
| SFT | Supervision/target-token masks, admission, defaults, target-layer policy | Device/update/checkpoint/generic parameter adapter | Fixed-input loss/grad/actual parameter changes, mask, save/reload |
| DPO | Chosen/rejected pairs, reference, beta/reduction/cache compatibility | Requested logprob computation, tensor transport, execution/save | Pair in same microbatch, reference cache v3, actual update and downstream reload |
| PPO/GRPO | Objective/advantage/group/clip/KL/scheduling | Generic update, rollout transport, publication | Complete groups, masks/logprobs, fixed-tensor numeric comparison; at least two actual new-weight sampling/update rounds on the real backend |
| Pretraining | Causal/masked objectives, masks, method orchestration | Generic Megatron adapter, IO/checkpoint/conversion | Update/resume, dtype/buffer/architecture identity, declared checkpoint handoff |

- Preserve Hebe `integrations/verl`, `integrations/megatron`, and search ports. Organizing `algorithms/` responsibility/API must not duplicate trainers.
- Inventory destinations for remaining Apollo learning callers, `main_on_policy_hf.py`, `hf_task_runner.py`, `hf_rollout_worker.py`, HF rollout/weight transfer, custom architecture admission, reward shaping, configs, and tests. Hebe learning-migration docs explicitly leave HF-only paths pending and state that CausalMLP export cannot enter the existing verified loader directly. Do not delete all `alphaapollo.learning` before equivalence exists or weaken checkpoint/architecture guards to claim compatibility.
- Core does not parse `sft/dpo/grpo` to select a loss. Optional `alphacore_verl` must not provide another `alphacore/__init__.py` or bundle upstream training frameworks.
- Offline inputs come from authorized manifests. Offline SFT/DPO/pretraining must not require a Diana evaluator, RL sampling, or adaptive controller. Paths requiring Diana sampling preserve controlled sampling and attestation.
- Keep rollout wire v1/v2 readers and an explicit v2 writer; DPO reference cache v3 is a separate version contract. Added fields may change asdict digests and require audit.
- CPU numerical tests use tiny real models and actual backward/update with predefined tolerances. If a native backend cannot load, report only the tested layer.

**Layered exit:** report structure/contracts, CPU numerics, and native backend separately. Mac does not prove CUDA/FlashAttention/Triton/distributed verl/Megatron, so affected original backends retain M3 gates. Optional later Mac SFT/LoRA requires actual parameter updates, cancellation/resume, saving, Apollo loading identical weights/adapter/tokenizer/template, and Diana held-out comparison before support is claimed.

### P10: local non-training loop and failure recovery (B5)

Use a frozen small task set and bounded candidates: Apollo baseline → Diana development feedback → Hebe workflow/prompt/config candidates → Diana independent holdout → Hebe selection → Apollo explicit materialize/load → next execution records actual loaded identity.

Initially allow at most 2–3 candidates per campaign with frozen wall/token/tool budgets. Retaining the incumbent after insignificant improvement or failure is valid. This small sample validates control flow, not statistically significant improvement.

Validate two paths: a deterministic provider demonstrably produces and loads the selected candidate; a real local model records improvement/tie/regression and all costs honestly. Inject timeout, provider disconnect, invalid candidate, judge failure, disk write failure, process crash, duplicate dispatch, and cancellation/resume. Verify no false promotion, duplicate side effects, or lost evidence.

### P11: freeze the final combination and deliver

- Run applicable full regression and original Python matrices in every changed repository. Validate independent fresh wheels, installation orders, out-of-tree execution, resource reads, import owners, public entry points, and old artifact readers.
- Maintain a migration ledger for every moved symbol/import/config/CLI/registry/resource; search remaining imports and dynamic strings. Every old entry point has an explicit disposition, with no dual authoritative evaluator/trainer or permanent duplicate namespace.
- Match final four-repository SHAs to evidence. Rerun affected checks after code/resource changes; do not modify a shared editable Core during tests.
- When intentionally moving compatibility registration from Apollo to Core, retain a redirect and single authority. Record the actual tested code combination rather than the later registration commit, avoiding self-reference.
- When moving shared development skills/references from Apollo to Core, preserve all seven entry-point names, complete references, and repository-specific command appendices. Do not alter Diana product runtime skills.
- Deliver support matrix, commands/results/skips, reproducible demo, upgrade/rollback guide, and incomplete platform gates. M1/M2 does not automatically close all other #626 product goals.

## 6. Continuous execution and parallel collaboration

Use one integrator-owned queue with at most three independent work units: Core/contracts, Diana/evaluation, Apollo-Hebe/consumers. Shared API files have one writing owner. Concurrent agents use independent working directories and do not edit one checkout simultaneously.

Dependency path: `P0 → P1 → P2/P4 → P3/P5/P8a → P10 → P11 (milestone acceptance)`. Interleave P6/P7 slices; start P8b after public APIs stabilize. P9 does not block the non-training loop but remains mandatory for existing training ownership migration. Complete M2 requires P6/P7/P8b/P9 and another final P11 combined acceptance, not just the foundation path.

For each batch:

1. Read the previous combination manifest, known issues, and candidate state.
2. Define its single owner, inputs/outputs, old/new consumers, compatibility rules, and actual tests.
3. Implement/test compatible provider interfaces before switching consumers; delete old implementations last.
4. Preserve focused tests, consumer contracts, applicable full suites, wheel/resource checks, and real-behavior evidence. Heavy checks are serial.
5. Freeze and commit an independently reversible candidate, update combination ID, then continue. Branch names are not a compatibility matrix; three mains cannot switch atomically.
6. Retry only demonstrably transient operations. Preserve and fix deterministic failures; do not rerun models indefinitely until green.

Implement a thin local execution ledger/check entry point that reuses existing commands rather than another workflow platform. This is **work to implement**, not an existing universal `make check-fast`. Record `planned/running/passed/failed/blocked/not_run/unsupported`, command, exit code, duration, candidate SHA/digest, environment, log path, and resume point, preserving complete status after SIGINT/crash.

Each migration-ledger row records original repo/path/symbol, target owner/public entry point, static/dynamic consumers, resources/configs, historical reader, baseline case, candidate tests, old-entry disposition, rollback combination, and status. Mark complete only when consumers and independent-install evidence are present, so long conversations and agent handoffs can resume accurately.

Every combination includes four full SHAs/dirty states, actual import origins, submodule/source/wheel/resource hashes, Python/Node/lock, model/data/scorer/protocol identities, command results and skip reasons, known issues, and rollback combination. Paths and model names are not content identities.

Once implementation is authorized, continue decided batches without asking after every step. Pause for concrete undecided destructive API/data changes, external costs/host access, or correctness blockers, rather than routine implementation choices. Apollo's whole pending range remains Class B under [DEVELOPMENT.md](../../DEVELOPMENT.md). On 2026-11-04 the user explicitly waived the independent human reviewer for this task and requested skill review, correction and normal main integration. This scoped exception does not assert human approval or change general policy/server protection. Other repositories retain their actual adopted rules. Final review corrections, applicable validation and actual post-integration checks remain mandatory; see the [current delivery record](alpha-system-refactor-delivery.md).

## 7. Test rules for every batch

| Validation layer | What it observes | What it cannot replace |
| --- | --- | --- |
| Static/boundary | Lint, schema, import graph, package metadata, no Core→business/apps dependency | Does not establish runtime behavior |
| Single-repository contracts | Success/failure/cancellation/cleanup, identity/serialization, imports without optional dependencies | Does not establish real consumer wiring |
| Consumer integration | Real public API/runner/registry/provider/IO; only external model may be a fixture | Mocking the migrated seam cannot establish integration |
| Fixed-evidence comparison | Same input/saved outputs/gold/protocol; compare score/status/count/digest | Random model reruns cannot establish scorer equivalence |
| Clean wheels | Out-of-checkout `python -I`, resources, entry points, origins, install order | Editable success does not establish distribution correctness |
| Real local execution | Local model, actual tools/permissions, Seatbelt/declared Docker path, recovery/process cleanup | Fixtures do not establish model capability or effective isolation |
| Dedicated native platform | Linux namespace/seccomp, CUDA/distributed/real simulator workload | Mac CPU/mocks cannot replace these |

Parallel old/new implementations are temporary fixed-evidence comparison aids. Not all digests should remain equal: historical content/protocol identity stays stable; migrated effective implementation identity must change; added schema fields are compared with explicit semantics.

At C0, freeze model, inputs, context, concurrency, tool budgets, warmup, and repeats for performance checks. Record cold/warm startup, task success/failure, latency, resource peaks, residue after cleanup, and full costs. Repeat several short tasks. A 10%–15% regression may be an investigation trigger, but acceptance depends on variance and explicit budgets, not an invented existing standard. Never reduce horizons, discard failures, or reduce validation coverage to manufacture speedups.

## 8. Current validation entry points

Use the owning repository's current instructions with the approved combination
and a fresh selected environment. The common manifest constrains first-party
artifacts; ordinary/native dependencies remain explicit profile prerequisites.
The canonical [pre-server validation record](https://github.com/tmlr-group/AlphaCore/blob/main/docs/refactor/pre-server-validation.md)
records the selected candidate and remaining platform gates.

| Scope | Current instructions |
| --- | --- |
| Apollo CPU, installed package and separate Learning/Robotics profiles | [INSTALL.md](../../INSTALL.md), [local validation matrix](../development/validation.md), [optional Mac follow-up](../environments/pre-server-validation.md) |
| Diana evaluation/scientific dependencies and native runner | [Diana README](https://github.com/tmlr-group/AlphaDiana/blob/main/README.md) and its linked profile guides |
| Hebe independent base, optional Diana/Pi/optimizer and training profiles | [Hebe README](https://github.com/tmlr-group/AlphaHebe/blob/main/README.md) and its linked installation/native training guides |
| Core foundation, CLI and both GUI frontends | [Core README](https://github.com/tmlr-group/AlphaCore/blob/main/README.md); frontend sources belong to Core `apps/gui`, not the former Apollo/Diana locations |

The original planning commands below are historical. They refer to pre-extraction
owners and then-available extras, including moved frontend paths and old wheel
checker arguments. **Do not copy them as the current installation recipe.**
Phrases such as "currently" and "remain work to implement" in that appendix
refer to the original planning snapshot. Its validation intent remains relevant;
actual current commands come from the owner instructions above.

### Historical planning command appendix

#### Apollo: merge intersections, then full CPU regression

```bash
python -m pip check
python scripts/check_dev.py
python -m pytest -q -ra \
  tests/common/generation/test_openai_compatible.py \
  tests/common/generation/test_chat_stream.py \
  tests/common/generation/test_local_profile.py \
  tests/workflows/resources/test_composition_contract.py \
  tests/workflows/test_observation_budget.py \
  tests/workflows/test_web_tools.py \
  tests/workbench
ruff check alphaapollo requirements tests
ruff format --check alphaapollo requirements tests
python -m pytest -q -ra --ignore=tests/learning tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo requirements tests
git diff --check
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend test
python scripts/check_wheel.py --web
```

Install `.[dev,bio]` and pinned `third_party/vla-evaluation-harness` per [INSTALL.md](../../INSTALL.md), plus `build>=1.2,<2` (not in dev extra, required by check_wheel). Run on 3.10 and 3.13. `check_dev` includes all workbench Python tests but not every web/robotics/data/example test and no frontend checks. It is insufficient alone. Existing `installation.sh` defaults to dev plus unscoped pytest and is not reliable full-install acceptance; use explicit INSTALL configuration.

Prioritize `test_tool_response`, `test_web*`, `test_routed_tool_bridge`, `test_trajectory_capture`, `test_robot_projection`, `test_robocasa_openpi`, `test_robocasa_backend`, robotics recipes/snapshots, and `tests/examples/test_deep_*`/`test_react_*`. The full CPU suite collects these; retain skip details.

Use the existing real-model lifecycle entry point with variables set beforehand to a task-owned registry and new evidence directory:

```bash
python scripts/check_model_lifecycle.py --registry "$REGISTRY" --output "$EVIDENCE"
```

Cover load/infer/sleep/wake, busy-unload rejection, manifest/PID changes after configuration, and port release. GUI additionally validates real stream/stop/approval/reconnect/chat continuation/old-state migration. Rehearse daily-state migration only on copied fixtures.

#### Diana: local, native, and interface acceptance separately

```bash
python -m pip check
python -m pytest -q -ra tests/api tests/analysis
python -m pytest -q -ra \
  tests/integration/test_layer_boundaries.py \
  tests/integration/test_shared_main_contracts.py \
  tests/integration/test_domain_ownership.py \
  tests/integration/test_cli_run.py \
  tests/integration/test_cli_analysis.py \
  tests/integration/test_packaged_runtime_resources.py
python -m pytest -q -ra \
  tests/engine/test_native_program.py \
  tests/engine/test_native_cleanup_runtime.py \
  tests/integration/test_evox_runner.py \
  tests/benchmarks/test_evox_native.py
python -m pytest -q -ra tests
python -m build
npm --prefix alphadiana/dashboard/frontend ci
npm --prefix alphadiana/dashboard/frontend run lint
npm --prefix alphadiana/dashboard/frontend run build
```

Diana currently has no unified dev extra. Start with `python -m pip install -e '.[analysis,evox-native,dashboard]' pytest build` and freeze resolution. Dashboard supplies planned dependencies such as Pydantic 2/FastAPI; those tests must not skip because these dependencies are missing. Do not claim an existing ruff configuration or `npm test`. Distinguish external harness/model/container checks in the full suite. New Apollo adapter, AIME parity, dataset SDK without evaluator imports, duplicate registry rejection, and clean-wheel combination tests remain work to implement.

Execute a real Seatbelt native preflight. Science-venv site-packages/native-library permissions retain existing contracts; do not broaden host file access to pass tests. Enable Linux integration environment variables only on a real Linux profile.

#### Hebe: core, Pi, Diana, and training contracts separately

```bash
python -m pip check
ruff check alphahebe tests examples scripts
ruff format --check alphahebe tests examples scripts
python -m pytest tests/alphahebe \
  tests/integrations/test_openai.py \
  tests/integrations/test_configuration_search.py -q -rs
pnpm --dir alphahebe/integrations/pi install --frozen-lockfile --ignore-scripts
ALPHAHEBE_TEST_NODE="$ALPHA_NODE" python -m pytest tests/integrations/pi tests/alphahebe/skills -q -rs
python -m pytest tests/integrations/diana -q -rs
python -m pytest tests -q -rs
python -m build
```

Install the approved Diana wheel only for a profile that selects Hebe's `diana` extra, using the [package-combination procedure](../environments/package-combinations.md). The Diana submodule is removed; base Hebe does not require Diana. Verified source mode remains an explicit separate clean checkout at Hebe's trusted source pin, not an arbitrary editable main. Select actual extras such as `dev,diana,evox-native` only when needed. AFlow/GEPA retain their exact source/dependency contracts. Dependency importorskip does not mean full validation.

Set `ALPHA_NODE` beforehand to a verified absolute executable, using the same Node in task PATH. Check executability/version and actual Pi SDK `package.json` with version `0.85.1`. Real SDK transport tests must not skip because Node/SDK is missing. An empty variable or a `node` unavailable on PATH is not valid acceptance.

Training checks include existing `test_sft_dataset`, `test_offline_dpo_core`, `test_offline_dpo_pair_batching`, `test_grpo_rows`, `test_rollout_tensors`, `test_mock_job_lifecycle`, and `test_mock_pretrain_runtime`. First check whether dependencies install independently on Mac. Mock lifecycle proves lifecycle, not optimizer/CUDA behavior.

#### Core and cross-repository checks: implement before running

Minimum new tests include base-import forbidden dependencies, hashing/atomic IO, owned-process cleanup, source/wheel identity, historical wire round trips, resources; independent fake-provider CLI/GUI; Apollo/Diana dual consumers; unique Hebe namespace; public-input leakage; registry ownership; old chat/results/history; selected→loaded; failure/cancel/restart.

Clean-wheel checks create fresh venvs outside source trees, install built distributions, and execute copied independent smoke/contract harnesses. Do not add every checkout to PYTHONPATH or use `--no-deps` to hide metadata errors. Record installation order, `pip check`, distribution RECORD, import origins, and actual readability of schema/config/JS/TS/C/Dockerfile/pin/skill resources.

## 9. Rollback, checkpoints, and final deliverables

- Freeze complete combinations C0, C1, etc.; providers become available before consumer switching. Roll back whole dependency combinations, not Core alone while leaving new consumers.
- Before every schema/state writer change, provide compatible readers and migration dry-run/copy checks. Preserve checksums and recovery instructions. Historical readability and resumability are separate claims.
- Git revert does not automatically downgrade chat/results/CAS/models/checkpoints. Preserve original data by default. Non-resumable old sessions are explicitly read-only or require rebind; never replay unknown side effects.
- Do not change source/config/model after freezing an evaluation subject. Lock candidates during integration when multiple environments reference editable Core, avoiding mid-test evidence contamination.
- Every delivery reports reason, actual commands/environments/results, failed/skipped/not_run/unsupported, next gate, and rollback combination. After merge, rerun applicable consumer/install/minimal execution checks on the actual integrated SHA.

Leave six verifiable artifacts: migration ledger, compatibility combination manifest, test-result index, Mac support/resource profile, runnable local Run→Evaluate→Improve→Load example, and upgrade/rollback guide. Unverified native backends remain separate work items; related training/robotics acceptance is not automatically closed.

## 10. Effort and starting order

These are engineering-effort estimates, not measured execution durations or unattended wall-clock promises. Baseline failure count, scientific dependency installation, state compatibility, and native platform permissions dominate uncertainty.

| Phase | Rough effort | Implication |
| --- | --- | --- |
| P0 environment/merged baseline/necessary fixes | 0.5–1.5 engineering days; deeper defects estimated separately | First re-estimation checkpoint |
| P1/P2 minimal Core/public seams | 1.5–3 engineering days | Establish actual dual consumers before broad extraction |
| P3/P4/P5 selected evaluation/namespace/provenance | 2–5 engineering days, partly parallel | Main M1 semantic risk |
| P6/P7 all mechanisms/benchmark data migration | 4–10 engineering days | Large scope; finish by family, not bulk replacement |
| P8 existing interaction/compatibility | 2–4 engineering days, interleaved with evaluation | Excludes a complete new TUI |
| P9 training separation/CPU contracts | 3–6 engineering days | Excludes waiting for GPU/distributed/new Mac backends |
| P10/P11 local loop/final combined regression | 1–3 engineering days | Continuous testing still requires frozen final acceptance |

With 2–3 independent implementation/review tracks and serial heavy testing, provisionally plan M1 around 5–10 engineering days and M2 on a scale of weeks; overnight completion is not guaranteed. Effort is not the sum of table rows as calendar time. Replan after P0 using actual installation durations, failures, and test timing, with about 25%–35% repair allowance. November 13 targets the RFC M1 slices; do not remove P7/P9 or weaken gates to meet the date.

Begin implementation directly with P0: isolated environments, frozen state, Apollo merge intersections/frontend, Diana results/native, Hebe core/Pi/source validation. After a trustworthy C0, continue through dependency order. An M3 gate unavailable on this machine pauses only that verification; continue every independent M2 item until local executable work is complete. Final reporting explicitly lists unfinished items and required platforms. Neither a local smoke pass nor the first GPU gap ends the project.
