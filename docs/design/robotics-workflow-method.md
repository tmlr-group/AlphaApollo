# Direct Robotics Workflow execution

> Historical design/checkpoint. The [independent Robotics application](robotics-application.md) supersedes its entry-point, config and persistence ownership; historical validation below applies only to the original revision.

This implements the [Workflow simplification review](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5866599763)
and the related ownership suggestions in [Aboriginer’s review](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5868404999).
The existing Controller/Backend split and persisted evidence contracts remain
authoritative. Related work includes #513, #521, #528 and the earlier #549 spec
consolidation. Merged #585 changes the LIBERO harness boundary and open #578 adds
RoboDojo; neither integration is migrated by the review fixes below.

## Execution and ownership

```text
Controller creates EpisodeInteraction
  -> RoboticsWorkflowMethod.run_episode(interaction)
     -> WorkflowEpisodeSession binds one fresh WorkflowEpisode
     -> shared WorkflowExecutor invokes stage Runtime / Verifier
        -> session environment factory lends that episode's stage view
           -> one shared RobotEnvironment and episode tools
              -> EpisodeInteraction -> Backend
     -> aggregate trajectory, method usage and stop request
  -> authoritative EpisodeResult
Evaluator persists evidence, then settles memory
```

`RoboticsWorkflowMethod` is an interactive evaluation method. It directly calls
`WorkflowExecutor`; the whole graph is no longer an `AgentRuntime`, and no root
runner is bound back to the graph. Only actual agent stages and agent verifiers
use the Runtime interface.

The tool session contains no Runtime or graph. Its stable environment factory
connects run-scoped runtimes to a fresh context for each episode. A stage captures
that context, including its interaction, provider evidence, turn count, shared
Environment and active borrow. A delayed external-call cleanup continues to use
its original context even after the session binds a later episode. Environment
creation and cleanup keep their existing worker and deferred-release rules.

The session resolves its tool catalog once. Model-facing schemas and the shared
Environment consume this catalog; each stage projects only its permitted subset.
Stage changes neither acquire another simulator episode nor close shared model,
VLA or perception services. Ensemble replicas retain independent resource owners.

Single-Agent composition still uses `RuntimeAgentEpisodeRunner`, which delegates
episode state to the shared session. The superseded `WorkflowAgentEpisodeRunner`
and its private module were removed during the final cleanup: they were introduced
by this unmerged PR, had no production callers after the direct-method refactor,
and were not part of the main-branch API. Existing branch-local Python callers
must migrate to `WorkflowEpisodeSession` and explicitly enter `session.episode()`;
configured Workflows use `RoboticsWorkflowMethod` through resource composition.
Native/external stage tests now exercise this session directly.

## Contracts kept during the move

- Backend success remains the task-success oracle. A completed graph or a passing
  verifier is not simulator success; early simulator success can leave the graph
  incomplete. `EpisodeResult` remains the primary result.
- Physical action horizon and method turns keep their separate units. Workflow
  method turns count actual Environment steps, including planning and agent
  verification; stage Runtime limits do not replace the shared episode limit.
- Identity failures and fatal provider/interaction errors remain fatal. Oracle
  success can outrank ordinary returned stops, but cannot clear a latched error.
- Aggregate `AgentResult` remains the trajectory/memory projection. Stage IDs,
  verifier candidate digests, original stage termination evidence and partial
  trajectories retain their existing serialized representation.
- Recall precedes execution; memory staging follows fatal/identity validation;
  settlement still follows accepted, persisted controller evidence. Interruption
  and failed preparation release the episode binding.
- Ordinary Math/other-domain Workflows keep their existing executor, configuration,
  Runtime APIs, result schemas and v4 resume compatibility.

## Small change boundaries

| Change | Review relationship | Boundary |
| --- | --- | --- |
| Feedback image projection | Aboriginer #11 | Move proposal/overlay interpretation to existing projection code; Environment keeps budgets, loading timing and failure handling. |
| Resolved composition records | Aboriginer #7 | Pass validated method/deployment records into construction and identity; resolve effective Runtime options once and use the Session implementation's defaults. |
| Independent episode/tool session | Flylemon; episode portion of #8 | One catalog and per-episode lifetime shared by the single-Agent adapter and the direct Workflow method. |
| Direct Workflow method | Flylemon | Remove the private whole-graph Runtime adapter and its reverse binding; retain shared executor and evidence aggregation. |
| Controller phase extraction | Aboriginer #9 | Private interactive/decision helpers preserve exception-stage attribution, attempt recording and finalization order; no new state-machine framework. |

The remaining review items are implemented as separate changes over the direct
Workflow method:

- **#7 — Runtime resolution:** construction and identity consume the same resolved
  Runtime record. Session defaults are owned by the actual Session classes. An
  omitted external session model inherits the Runtime model in both single-Agent
  and Workflow composition; conflicting explicit models fail before acquisition.
  Raw configuration hashes retain their meaning. The Codex app-server identity's
  omitted timeout is corrected from 600 to its actual 7200-second default, so that
  affected method identity changes deliberately; identity fields are unchanged.
  The external fake Workflow Session has no timeout and now records `null` rather
  than an invented 600-second limit. These corrections do not alter ordinary
  Workflow configuration digests or v4 resume compatibility. Robotics evaluator
  source identity also changes with source edits, as before.
- **#8 — MCP catalog ownership:** entry points select and validate one immutable
  `ResolvedMCPTools` snapshot. Registration consumes it without catalog discovery;
  the standalone local bridge uses the same selected specs. Environment catalogs,
  including explicitly empty catalogs, remain authoritative. Public workspace
  defaults and the legacy Math fallback remain supported. The static robotics
  fallback is removed: a custom robotics Environment must publish its actual
  `tool_specs()` or supply explicit specs when no catalog endpoint exists.
- **#10 — Record projection:** the writer and verified reader share the pure
  Episode-to-RunRecord field mapping. Plan-derived readback expectations are carried
  by one validated immutable context behind the unchanged public keyword API.
  Evidence validation, byte hashing, and strict bool/int comparisons remain
  independent checks; result and episode schema versions are unchanged.
- **#12 — Backend reuse:** deployment and no-deployment composition share native
  backend binding while preserving lazy construction and resource cleanup order.
  Structural Backend checks have one owner in the protocol module and do not
  evaluate live-state properties. LIBERO and RoboCasa share PNG encoding and
  scalar depth access. Their distinct camera discovery and depth-map refresh
  semantics stay with each backend; existing identity fields are preserved.

The independent robotics entry-point proposal in
[the architecture discussion](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5886551761)
is still awaiting discussion and is not implemented here. Unused-code and
legacy-path decisions remain documented in the [robotics path audit](robotics-path-audit.md).

## Regression evidence

The existing Workflow, native/external Runtime, ensemble, controller and memory
suites cover state continuity, role grants, early success, method/action budgets,
partial evidence and persistence ordering. Composition tests verify that the
validated method/deployment records are reused. The later Runtime consolidation
also checks execution/identity agreement for effective defaults. The original
identity-digest fixture checks ran before the later test-consolidation commits
removed those fixtures.

The opt-in `test_robotics_workflow_libero.py` uses the direct method with a real
LIBERO simulator and scripted model/policy actions. It validates shared physical
state, budgets and cleanup, not learned-policy quality. Keep actual command
results and skipped integration limits in the associated PR validation record.

### Refactor baseline before final cleanup (2026-09-29)

Tested code revision: `73e44e42`. The later documentation commit only records
these results. Tests ran against the isolated A100 checkout; SHA-256 verification
matched all 1,009 tracked source, test, and configuration files to the local
worktree. Core and native checks used Python 3.11.14; Learning used Python 3.12.13.

| Command / check | Observed result |
| --- | --- |
| `python -m pytest -q -ra --import-mode=importlib --ignore=tests/learning tests` | 5,773 passed, 52 skipped; 199.12 s. CUDA disabled. |
| `python -m pytest -q -ra --import-mode=importlib tests/learning` | 157 passed, 1 skipped; 33.85 s. CUDA disabled; existing pinned verl/Megatron environment. |
| `python -m pytest -q -s -ra --import-mode=importlib tests/workflows/test_robotics_mcp_actions.py tests/workflows/test_robotics_workflow_libero.py`, with `ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1` and `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1` | 14 passed; 33.54 s. Freshly installed locked robotics environment, real LIBERO/EGL and local MCP transport. |
| `ruff check alphaapollo tests requirements demo` | Passed. |
| `ruff format --check alphaapollo tests requirements demo` | Passed; 824 Python files. |
| `python -m alphaapollo._schema_export` | Passed; no generated changes. |
| `python -m compileall -q alphaapollo tests` | Passed. |
| `git diff --check a3be42c1 HEAD` and `git diff --check 405b5c00 HEAD` | Passed. |
| `third_party` comparison against `405b5c00` | Unchanged gitlinks. |

The native group overlaps the core suite and must not be added to its count.
It includes four explicitly enabled real-simulator cases: compatible and refused
MCP actions, and two-stage Workflow execution with policy-horizon and method-turn
stops. Each Workflow case observes one reset, two policy steps, and exactly one
Environment/backend close. An incompatible MCP action reaches neither the policy
service nor the simulator. Generation/policy outputs are scripted, not a live
model-quality evaluation.

The 52 core skips cover optional packages/data, external CLI/model services,
Podman, Node/TypeScript support, platform-specific cases, and the four native
cases exercised separately. The Learning skip is the absent optional
`megatron.bridge` converter. Full distributed GPU training, live external-model
sessions, and a new wheel build were not run for this refactor.

## Final integration and retirement pass

The integration pass starts from `9177c103`, including the three intervening test
consolidation commits. Their key regressions for Codex attachment/pipe cleanup,
factory thread ownership, Math MCP catalogs, ordinary v4 resume, Workflow
failure evidence, budgets, memory and deferred cleanup remain covered. Test
counts therefore differ from the preceding refactor baseline.

This pass retires only the superseded Workflow runner, the unsupported ordinary
built-in RoboCasa constructor, and the unused CALVIN chain-scoring module.
Single-Agent Runtime composition, generic ordinary LIBERO/MCP/remote/fake
Environments, the scored RoboCasa evaluator/backend and CALVIN data preparation
remain current consumers. The [path audit](robotics-path-audit.md) records their
boundaries and migrations. The independent refactors listed above were completed
after this cleanup; the following measurements describe the earlier revision.

### Integrated validation after cleanup (2026-09-29)

Tested code revision: `e65b4ddf`, based on the full PR through `9177c103`.
The final documentation commit adds these results and migration notes only.
A100 source verification matched all 978 tracked source/test/configuration files
and confirmed that all 32 deleted paths since the previous `62f6cc14` baseline
were absent. These include the intervening test consolidation; the new cleanup
retains the original Workflow behavior assertions on direct session execution.

| Command / check | Observed result |
| --- | --- |
| `python -m pytest -q -ra --import-mode=importlib --ignore=tests/learning tests` | 5,050 passed, 52 skipped; 196.40 s, A100 Python 3.11.14 with CUDA disabled. |
| `python -m pytest -q -ra --import-mode=importlib tests/learning` | 157 passed, 1 skipped; 34.54 s, A100 Python 3.12.13 with CUDA disabled. |
| Native command from the preceding validation, with both LIBERO smoke flags enabled | 15 passed; 35.35 s, locked robotics environment on A100/EGL. Four cases use the real simulator; two also use real local MCP transport. |
| `uv lock --project requirements/robotics --check` | Passed; 103 packages resolved. |
| `ruff check alphaapollo tests requirements demo` and `ruff format --check alphaapollo tests requirements demo` | Passed; 793 Python files formatted. |
| `python -m alphaapollo._schema_export` | Passed; no generated changes. |
| `python -m compileall -q alphaapollo tests` | Passed. |
| `git diff --check a3be42c1 HEAD` and `git diff --check 9177c103 HEAD` | Passed. |
| Clean `git archive` of the tested revision, `python -m build --wheel --no-isolation`, separate `pip install --no-deps --no-compile --target` | Built and installed successfully. Fresh interpreter imports resolve to the installed wheel; retired modules are absent, CALVIN preparation remains importable, and all 92 declared package-data files match source. |

The same optional-integration limits listed above apply: 52 core skips, with the
four native cases exercised separately, and the absent `megatron.bridge` converter
in Learning. The native count overlaps the core suite. No live model-quality,
real RoboCasa simulator, or distributed GPU-training qualification was performed
in this cleanup. Shared RoboCasa evaluation retains its existing contract tests
in the full core run. The repository's submodule revisions are unchanged.

## Remaining review completion (2026-09-29)

The code for #7, #8, #10 and #12 is committed in `dcf65805`, `253da973`,
`bdf2b8f0` and `a9c1eaaa`, respectively. The measurements below use `a9c1eaaa`;
the following documentation update only records contracts and results.

The isolated A100 test directory received a 1,395-file snapshot verified against
the local worktree by SHA-256. Its test Git index records the original gitlinks;
the original Git history and credentials were not copied. Pinned third-party
sources and existing environments were reused without modifying their tracked
contents. Source/test/configuration files remained identical during validation.

| Command / check | Observed result |
| --- | --- |
| `python -m pytest -q -ra --ignore=tests/learning tests` | 5,125 passed, 57 skipped; 197.43 s, A100 Python 3.11.14, CUDA disabled. |
| `python -m pytest -q -rs tests/learning` | 157 passed, 1 skipped; 34.59 s, A100 Python 3.12.13, CUDA disabled. |
| The two explicitly enabled native LIBERO test files shown above | 15 passed; 43.56 s, A100 Python 3.11.14 with EGL and real local MCP transport. |
| `python -m pytest -q -ra tests/examples/robotics/test_openpi_server_launcher.py` | 6 passed, 5 skipped; 0.23 s. The staging directory's dependency symlinks do not satisfy the strict submodule-initialization check. |
| Local affected-boundary command below | 2,623 passed, 135 skipped; 62.81 s, macOS Python 3.14.6. |
| `ruff check alphaapollo tests requirements demo` | Passed with Ruff 0.15.6. |
| `ruff format --check alphaapollo tests requirements demo` | Passed; 797 Python files. |
| `python -m alphaapollo._schema_export` | Passed; no generated changes. |
| `python -m compileall -q alphaapollo tests` | Passed. |
| `git diff --check a3be42c1 HEAD` and `git diff --check 1d41d146 HEAD` | Passed. |
| Compare `third_party` with `1d41d146` | No gitlink changes. |

The local affected-boundary command was:

```bash
python -m pytest -q -ra --import-mode=importlib \
  tests/reasoning/runtime tests/workflows tests/common/environment \
  tests/common/execution/robotics \
  tests/common/execution/tools/test_mcp.py \
  tests/common/execution/tools/test_robot_action_compatibility.py \
  tests/common/generation tests/reasoning/robotics tests/examples/robotics tests/demo
```

The local full non-Learning attempt returned 4,973 passed, 173 skipped and
36 failed. Of those failures, 31 require the missing local `scanpy` dependency;
the remaining five reproduce identically on both `1d41d146` and `a9c1eaaa` under
Python 3.14.6: two tarfile compatibility-fixture failures, two deep-JSON error
expectations and one exact floating-point comparison. These were not changed
as part of this review follow-up. The local integration skips cover unavailable
optional dependencies, platform-specific behavior and explicit live-test opt-ins.

Native outputs are scripted: the tests verify real simulator state, action
semantics, policy/method budgets and single reset/close ownership, not model
quality. Native and core counts overlap: four native cases skipped by the core
command are covered by the explicit native run. Five OpenPI launcher cases stay
skipped because the fresh staging repository uses dependency symlinks; its
gitlink and the actual OpenPI HEAD were independently verified equal, but the
strict initialization check was not bypassed. Other core skips require optional
packages/data, live CLI/model services, Podman or Node/TypeScript support. The
launcher check also overlaps the core count. The Learning skip is the optional
`megatron.bridge` converter. Real RoboCasa simulation, live model-quality runs,
a new wheel build and distributed GPU training were not repeated for these
review fixes.


## Math, Bio and robotics integration with main (2026-09-30)

Tested code revision: `6f29e8e5`, merging PR head `4a731c03` with main
`d10ccafb`. This resolves the 19 conflicting files while retaining main's Math
`final_response_with_tools` mode, Runtime-owned tool endpoint, raw/guided MCP
feedback, cancellation, cumulative Codex token deltas and partial-usage evidence.
The robotics dynamic catalog, multimodal observations, confined Environment
lifecycle and post-termination cancellation remain active. Tool grants resolved
during composition now reach the tool-endpoint factory, including every public
Math tool. The pending architecture proposals in the PR discussion are not
implemented by this merge.

The A100 staging directory received 1,410 tracked regular files. SHA-256 checks
confirmed their identity before testing; the only subsequent non-documentation
change was the separately validated robotics lock metadata. It adds main's
AnyIO requirements without changing any of the 103 locked package versions or
sources. The staging Git index records the merged gitlinks; the four reused
robotics dependencies were checked against those pins. The merge preserves
main's newer verl pin rather than restoring the older robotics baseline.

| Command / check | Observed result |
| --- | --- |
| `python -m pytest -q -ra --tb=short -p no:cacheprovider --ignore=tests/learning tests` | 5,468 passed, 62 skipped; 257.15 s, A100 Python 3.11.14 with CUDA disabled. Includes Math, Bio and robotics plus shared Runtime, MCP, Workflow, evidence and cleanup contracts. |
| `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 python -m pytest -q -ra --tb=short -p no:cacheprovider tests/workflows/test_robotics_mcp_actions.py tests/workflows/test_robotics_workflow_libero.py` | 15 passed; 57.13 s, A100 locked robotics environment with EGL. Four cases use real LIBERO; two of those use the local MCP action service. Outputs remain scripted. |
| Local focused compatibility command below | 164 passed, 61 skipped. Checks resolved tool grants, MCP endpoints, raw/guided feedback and external-verifier integration. 57 skips require local SkyDiscover; four require opt-in live containers. |
| `ruff check alphaapollo tests requirements demo` | Passed. |
| `ruff format --check alphaapollo tests requirements demo` | Passed; 808 Python files. |
| `python -m alphaapollo._schema_export` | Passed; no generated changes. |
| `python -m compileall -q alphaapollo tests` | Passed. |
| `uv lock --offline --project requirements/robotics --check` | Passed on A100; 103 packages. |
| `git diff --check` and `git diff --cached --check` before commit | Passed. |

```bash
python -m pytest -q -ra --tb=short --maxfail=5 --import-mode=importlib \
  tests/workflows/resources/test_math_tool_compatibility.py \
  tests/workflows/test_external_verifier_compatibility.py \
  tests/workflows/memory/test_math_external_tools.py \
  tests/common/execution/tools/test_mcp.py \
  tests/workflows/resources/test_runtime_resolution.py
```

A larger local Python 3.14 run returned 3,337 passed, 288 skipped and five
failures. Three Math assertions (deep-JSON rejection twice and exact Steiner
floating-point equality) reproduce on main. One robotics failure requires the
locally absent VLA harness. One MCP partial-input shutdown timed out: six
subsequent runs of the four lifecycle tests passed on the integrated version;
main failed once across the same six runs. The A100 Python 3.11 full run passes
all of these tests. These observations are recorded rather than changing
unrelated baseline behavior or relaxing assertions.

The 62 core skips include optional Bio RDKit chemistry, Math Regina, external
benchmark/data assets, model-backed CLI runs, real Podman cases, Node/TypeScript
support, optional optimization/memory packages and platform-specific cases.
The four LIBERO skips are covered separately; core and native counts overlap.
Five OpenPI launcher cases require initialized submodules, while this staging
checkout uses verified dependency symlinks. The current A100 user has rootless
Podman but no cached container images, so real Math container execution was not
qualified. No live model-quality, real RoboCasa simulator, wheel build or
Learning/distributed-training run was performed for this integration. Earlier
Learning results above apply to their recorded revisions, not the newer verl
pin in this merge.


## Latest demo/robotics integration (2026-09-30)

This integration merges `demo/robotics` at `864736e0` into PR #583 at
`42ce088d`, retaining main `d10ccafb` and its verl pin. It includes #585
(LIBERO/Pro harness boundary and packaged catalogs) and #578 (RoboDojo native
evaluation and dual-arm tools). It preserves the earlier PR fixes for resolved
Runtime composition, shared episode ownership, dynamic tool catalogs and
Math/Bio compatibility. No additional architecture proposal is implemented.

Conflict resolution carries RoboDojo's native completion and censored-outcome
semantics into the extracted controller phases, passes the resolved RoboDojo
method into composition once, and specializes both arms through the shared
episode session. LIBERO/Pro preparation now produces v2 task streams; regenerate
old prepared data and use controller-owned evaluation. The harness image
installer replaces the retired host simulator lockfile and source gitlinks.
The old ordinary-task native MCP test was migrated to a controller-owned
session; a separate test confirms task-stream rejection before acquisition.

| Command / check | Observed result |
| --- | --- |
| A100 `python -m pytest -q -ra --tb=short -p no:cacheprovider --ignore=tests/learning tests` | 5,559 passed, 86 skipped, 5 warnings; 265.69 s, Python 3.11.14 with CUDA disabled. Includes Math, Bio, robotics and shared contracts. |
| A100 `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 python -m pytest -q -ra --tb=short -p no:cacheprovider tests/workflows/test_robotics_mcp_actions.py tests/workflows/test_robotics_workflow_libero.py tests/common/execution/robotics/test_libero_protocol.py` | 24 passed, 12 upstream warnings; 124.90 s, native LIBERO with EGL. Checks real MCP transport, action mismatch before inference, reset/close ownership, Workflow episodes and harness protocol behavior. |
| Local affected-domain command below | 2,974 passed, 238 skipped; 85.11 s, Python 3.14.6. |
| Local Math/Bio command below | 106 passed, 5 skipped; 3.72 s. |
| `ruff check alphaapollo tests requirements demo` | Passed. |
| `ruff format --check alphaapollo tests requirements demo` | Passed; 833 Python files. |
| `python -m alphaapollo._schema_export` | Passed; no generated changes. |
| `python -m compileall -q alphaapollo requirements tests` | Passed. |
| `git diff --check` and `git diff --cached --check` | Passed. |
| Wheel build, isolated installation and fresh-directory imports | Passed; packaged 130 LIBERO and 160 LIBERO-Pro task entries, adjacent schemas and RoboDojo profile are present. |

```bash
python -m pytest -q -ra --tb=short --import-mode=importlib \
  tests/workflows tests/reasoning/runtime tests/reasoning/robotics \
  tests/common/environment tests/common/execution/robotics \
  tests/common/generation/vla tests/common/execution/tools/test_mcp.py \
  tests/common/execution/tools/test_robot_action_compatibility.py \
  tests/installation tests/data_preprocess/robotics tests/examples/robotics

python -m pytest -q -ra --tb=short --import-mode=importlib \
  tests/examples/bio/test_agent.py tests/examples/bio/test_drug_evolution.py \
  tests/common/execution/bio/test_evolution.py tests/common/execution/tools/math \
  tests/workflows/resources/test_math_tool_compatibility.py \
  tests/workflows/test_external_verifier_compatibility.py
```

The A100 core snapshot contained 1,456 tracked regular files verified by SHA-256.
Production code is unchanged since that run; only the MCP test migration and
documentation changed afterward. The final native run validates the migrated
MCP test including the additional task-stream rejection case. The first native
attempt exposed the intentionally retired task-owned reset route; the next
exposed a missing total-turn budget in the new test fixture. Both were corrected
in the test setup without relaxing the native protocol or assertions. Counts
overlap and must not be summed.

The A100 core skips include optional packages, benchmark assets, live services,
platform checks, native simulator opt-ins and initialized-submodule checks.
The latter remain strict: staging reuses independently verified pinned harness
and OpenPI sources through symlinks. Local skips additionally reflect missing
optional integrations. Native tests use pinned external LIBERO sources and
scripted actions, not a new container-image build or a model-quality evaluation.
No new full LIBERO-Pro dataset run, real RoboDojo Isaac Sim/model run, real Math
container run, Learning run or distributed training was performed. Earlier
research reports included by #585 describe their own recorded revisions.
