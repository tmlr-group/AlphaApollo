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
| Python 3.10 / 3.13 CPU environments | Preparing | Separate environments; `dev,bio`, build tooling and the pinned lightweight harness |
| Focused merged-boundary regression | Not run | Generation, web/MCP observation budgets, workflow composition and workbench |
| Full non-Learning CPU suites | Not run | Required on both supported Python versions; skips must remain visible |
| Browser and clean-wheel validation | Not run | Node 24, locked pnpm dependencies, installed Chrome and isolated wheel environment |
| Real local model lifecycle | Not run | Existing registered model artifacts must be verified before use |
| Linux/CUDA/Learning and real simulators | Not run | Separate platform gates; Mac CPU results do not establish these integrations |

All substantial checks use the shared local serialization/evidence runner. Its external records retain the command, candidate SHA and diff digest, environment and exit status. No unexecuted or skipped check is recorded as passing.

## Next independent work

Prepare the Apollo consumer of the standalone Hebe prompt runner with real caller/registry tests and enforced trial timeout; preserve the bundled namespace until the coordinated packaging transition is validated. Establish the public execution/input seam used by Diana's AIME adapter without importing evaluator or protected answers into the solver.
