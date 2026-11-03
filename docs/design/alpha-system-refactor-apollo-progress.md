# Apollo refactor execution evidence

Coordination: [#626](https://github.com/tmlr-group/AlphaApollo/issues/626),
[execution plan](alpha-system-refactor-execution-plan-2026-11-03.md).

## Scope and candidate

- Baseline: `a7697092b32cbdef519597c76f1edda128c7b99e`.
- Working branch: `refactor/626-continuous`; an isolated checkout preserves the original checkout.
- Authorized work: the four-repository migration, applicable tests, and focused commits. Cross-repository dependencies and final publication are coordinated centrally.
- Classification: the complete migration is Class B because it changes public contracts, dependency ownership, execution identity and installation behavior. Local implementation does not constitute independent human approval for integration.
- Current phase: P0 running; no migration phase is accepted yet.

## P0: merged baseline

| Check | Status | Evidence / limitation |
| --- | --- | --- |
| Source and submodule identity | Recorded | Baseline above; VLA harness gitlink `5cf77e86884d3efa2a398c55343338dd6701c748`; verl gitlink `1876b06d0a3e4e71e06230be10af14492ca8a75b` |
| Python 3.10 / 3.13 CPU environments | 3.13 and 3.10 ready | Separate environments; `dev,bio`, build tooling and the pinned lightweight harness |
| Focused merged-boundary regression | Passed with explicit skip | 443 passed, 1 skipped (official AFlow checkout absent); generation, observation budgets, composition, workbench and optimization |
| Full non-Learning CPU suites | 3.13 baseline recorded; repairs in progress | 7,215 passed, 296 skipped, 20 failed. Eighteen child-PATH failures passed after environment correction. One VLA smoke requires the pinned OpenPI client. One real product-boundary violation is repaired below. 3.10 remains pending. |
| Browser and clean-wheel validation | Not run | Node 24, locked pnpm dependencies, installed Chrome and isolated wheel environment |
| Real local model lifecycle | Not run | Existing registered model artifacts must be verified before use |
| Linux/CUDA/Learning and real simulators | Not run | Separate platform gates; Mac CPU results do not establish these integrations |

All substantial checks use the shared local serialization/evidence runner. Its external records retain the command, candidate SHA and diff digest, environment and exit status. No unexecuted or skipped check is recorded as passing.

## Next independent work

Prepare the Apollo consumer of the standalone Hebe prompt runner with real caller/registry tests and enforced trial timeout; preserve the bundled namespace until the coordinated packaging transition is validated. Establish the public execution/input seam used by Diana's AIME adapter without importing evaluator or protected answers into the solver.

## Baseline repair and first public seams

The merged baseline imported Reasoning policy from Learning observability. The
shared event record now lives in `common.runtime_events`; the old Reasoning path
re-exports the same objects. No import guard was weakened. Four previously
unformatted RoboDojo files were formatted without behavior changes.

The first public execution seam is `alphaapollo.execution` (API version 1).
It accepts an explicit public problem and task identifier, delegates to the
existing Workflow engine, preserves full canonical trajectories and reports
recorded solver/verifier usage. Formal scoring, private task payloads, memory,
repetition and replay into a nonempty output directory are rejected. Import and
real fake-provider execution probes prohibit dataset preparation, Bio/formal
grading, Diana and Hebe imports. Failed and interrupted executions retain typed
errors and traverse the existing resource cleanup path.

Core consumption uses the frozen `060c09c8547b6430feb87a2a1acc8ff16a828f3e`
provider. File hashing and neutral marker scanning now forward to its canonical
implementation. Workbench reuse binds Core's actual version, origin and content
identity; historical records remain readable, while continuation after identity
changes requires an explicit existing setup transition. Online answer policy
remains in Apollo.

Initial public API and boundary checks: 27 passed. The wider first-seam check
passed 333 tests and exposed two process-test doubles that intercepted Core's
read-only Git identity probes as though they were workflow workers. Those doubles
now intercept only the intended worker command; worker-count assertions remain
unchanged. Regression rerun passed all 335 tests in 15.05 seconds, followed by passing schema export, compile, lint, format and diff checks. The Learning rollout test cannot collect
in the CPU environment because its package imports Torch; the separate Learning
profile remains a required gate.

Evidence labels: `p0-focused313`, `p0-full-cpu313`,
`p0-environment-rerun313`, `p0-boundary-fix313`, `p3-public-api313`,
`p1-p3-contracts313`, `p1-p3-contracts313-rerun`. Each external runner record retains exact commands,
source hashes, output and exit status. Dependency-only downloads may run while
source work continues; only checks with unchanged source qualify as acceptance
evidence. No phase is marked accepted yet.
