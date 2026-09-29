# Direct Robotics Workflow execution

This implements the [Workflow simplification review](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5866599763)
and the related ownership suggestions in [Aboriginer’s review](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5868404999).
The existing Controller/Backend split and persisted evidence contracts remain
authoritative. Related work includes #513, #521, #528 and the earlier #549 spec
consolidation. Open #585 changes the LIBERO harness boundary and #578 adds
RoboDojo; this change does not modify those backend implementations.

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

The public `RuntimeAgentEpisodeRunner` and `WorkflowAgentEpisodeRunner` imports
remain thin execution adapters over the same session implementation for existing
Python callers. Production Workflow composition uses the session directly. This
compatibility surface does not retain a second graph executor or budget owner.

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
| Resolved composition records | Aboriginer #7 | Pass validated method/deployment records into construction and identity; keep existing identity values and defaults. |
| Independent episode/tool session | Flylemon; episode portion of #8 | One catalog and per-episode lifetime shared by both retained runner APIs and the new direct method. |
| Direct Workflow method | Flylemon | Remove the private whole-graph Runtime adapter and its reverse binding; retain shared executor and evidence aggregation. |
| Controller phase extraction | Aboriginer #9 | Private interactive/decision helpers preserve exception-stage attribution, attempt recording and finalization order; no new state-machine framework. |

The global MCP fallback resolver (#8 outside the episode path), persisted-record
field deduplication (#10), and backend/image-helper consolidation (#12) have
independent consumers and failure boundaries. They are separate follow-ups, not
prerequisites for removing the graph Runtime. Runtime-default consolidation must
also preserve existing identity digests and is separate from reusing resolved
method specs. Unused-code and legacy-path decisions remain documented in the
[robotics path audit](robotics-path-audit.md).

## Regression evidence

The existing Workflow, native/external Runtime, ensemble, controller and memory
suites cover state continuity, role grants, early success, method/action budgets,
partial evidence and persistence ordering. Tests pin existing method identity
digests rather than accepting new identities from a structural refactor.

The opt-in `test_robotics_workflow_libero.py` uses the direct method with a real
LIBERO simulator and scripted model/policy actions. It validates shared physical
state, budgets and cleanup, not learned-policy quality. Keep actual command
results and skipped integration limits in the associated PR validation record.

### Final refactor validation (2026-09-29)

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
