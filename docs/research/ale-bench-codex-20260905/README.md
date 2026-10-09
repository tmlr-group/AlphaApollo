> Historical validation record: paths and launch commands below refer to the tested revision. Current runs use the native Workflow entry point described in examples/math/EVALUATION.md.

# ALE-Bench: registered-Codex difficult-task diagnostic

Related: [Roadmap #445](https://github.com/tmlr-group/AlphaApollo/issues/445),
[merged adapter PR #401](https://github.com/tmlr-group/AlphaApollo/pull/401),
and the [40-task audit](task-audit.md).

Three representative ALE-Bench Lite tasks received four real solver rounds each
on 2026-09-05. All twelve solver invocations used the registered AlphaApollo
`external/codex` runtime with `gpt-5.6-sol`. The official ALE-Bench judge scored
every bound candidate; public feedback alone selected the incumbent, and one
private-lite evaluation ran only after that incumbent was frozen.

This is a failure-focused integration diagnostic. It is not an estimate over all
40 tasks, a matched model comparison, an AtCoder leaderboard submission, or an
impossibility claim about tasks that plateaued.

## Tasks and results

| Task | Why selected | Public rounds | Retained result | Private-lite final | What remained difficult |
| --- | --- | --- | --- | --- | --- |
| `ahc027` | Batch, minimizing, relative score; route must cover every cell and close at the origin | `51,075,064 → 44,905,556 → invalid binding → 38,390,375` | Round 4; raw objective improved 24.83% from round 1 | 200/200 AC; absolute `5,477,463,049`; relative `102,947,190,636`; performance `1197`; rank `523` | Round 3 changed the workspace file but returned different source text. The binding gate rejected it before the official judge and restored round 2. Round 4 repaired the failure and improved further. |
| `ahc039` | Batch, maximizing, absolute score; geometric polygon output and a known checker edge | `10,002 → 10,026 → 10,067 → 10,067` | Round 3; round 4 changed code but did not improve | 150/150 AC; absolute/relative `293,229`; performance `1661`; rank `191` | Four rounds produced only 0.65% improvement. The final revision plateaued, and a separate empty-output probe exposed an official checker limitation. |
| `ahc046` | Batch, maximizing, absolute score; long simulator action sequence | `5,619 → 5,951 → 6,837 → 7,133` | Round 4; every round improved, 26.95% overall | 150/150 AC; absolute/relative `213,955`; performance `1685`; rank `254` | Feedback was useful, but later gains diminished from +14.9% in round 3 to +4.3% in round 4. |

The three final candidates passed 500/500 private-lite cases in total. That
validity result does not establish comparative solution quality: the reported
performance and rank fields are the official ALE-Bench estimates, not scores
from a controlled comparison against another model or harness.

## Native AlphaApollo execution path

```text
official WorkflowInput
  -> propose Agent (registered external Codex)
  -> evaluate Verifier (official public judge)
  -> revise Agent (public feedback + retained workspace)
  -> evaluate / revise, for four bounded public rounds
  -> finish Verifier (assert exact retained candidate)
  -> one optional official private evaluation
```

The launcher only selects the task and fills a normal RunConfig. Execution
remains owned by `run_workflow` and `WorkflowExecutor`; the benchmark package
does not run a second model loop. `math.ale_bench_feedback` wraps the merged
one-shot official Verifier to add per-run state:

- bind returned source text to the exact `solution.cpp` that is judged;
- snapshot every candidate and SHA-256;
- normalize minimizing objectives so internal selection is higher-is-better;
- retain and restore the best valid public candidate after invalid, tied, or
  regressing revisions;
- expose case-level public validity, scores, and bounded diagnostics to revise;
- verify the final workspace still contains the retained source; and
- call private evaluation at most once, after all public revisions have ended.

Private seeds, inputs, standings, and private results are not written to the
Agent workspace or fed into another Agent call. The outer evaluation host must
still isolate the solver process from the separately provisioned official task
archives, as documented by the adapter.

## Failure-focused findings

### Candidate binding failure was contained

AHC027 round 3 returned source text that did not match the file it had edited.
The Verifier recorded the candidate hash and binding error but deliberately did
not call the official judge. It restored the round-2 champion into the shared
workspace, so a malformed submission could not replace a measured incumbent.
The next registered-Codex invocation recovered and produced the best public
candidate in round 4.

### A valid candidate can still stop improving

AHC039 round 4 was syntactically different, passed all five public cases, and
received exactly the same score as round 3. The Verifier kept round 3. This is a
concrete plateau: repeated valid generation and scalar feedback did not yield a
better measured objective within the four-round budget.

### Official acceptance is not automatically the full statement contract

A deterministic negative probe compiled a program that emitted no AHC039
output. Although the statement requires 4–1000 polygon vertices, the pinned
official tester returned `ACCEPTED` with score 1. The integration therefore
preserves official judge outcomes but documents this checker edge instead of
equating every `ACCEPTED` with independently proven statement-level validity.
For comparison, an empty-output AHC027 probe returned a concrete wrong-answer
route diagnostic, while empty-output AHC046 is a legitimate score-1 partial
solution under its simulator.

### Session initialization is a performance debt

The merged one-shot Verifier creates a disposable official Session for each
verification. Its temporary `ALE_BENCH_CACHE` caused Rust tester dependencies
to be downloaded and compiled repeatedly during AHC039 and AHC046. This did not
change judge results or recorded Agent time, but it inflated end-to-end harness
time. A follow-up may reuse a task/split Session or a read-only tool cache only
if public/private isolation and archive re-attestation remain intact.

No Codex candidate in these three selected runs produced an official C++
compilation error, runtime error, or all-round validity failure. The report does
not manufacture such failures; it preserves the observed binding failure,
plateau, low-score checker probe, and diminishing iteration signal.

## Configuration, cost, and evidence

- AlphaApollo execution base: adapter head `71a0bab4`, subsequently migrated
  onto merged `main` at `6d1be0e1` while retaining the later provenance/trust
  hardening. The contribution's regression tests cover the migrated contract.
- Official toolkit: ALE-Bench `v1.6.1` at
  `f7d927906dc1dcd860ee086e4560d576438b1354`; C++20 judge image version
  `202301`; official Lite archives and catalogs.
- Solver: Codex CLI `0.151.0`, model `gpt-5.6-sol`; reasoning effort was not
  overridden by the recipe. Four Agent invocations per task, no benchmark-owned
  retry loop.
- Budget: four public rounds, five public-lite cases per round, eight judge
  workers, then exactly one private-lite evaluation of the retained champion.
- Aggregate Agent telemetry: 12 invocations, 100 turns, 88 tool calls,
  `1717.42 s` Agent time, `2,624,625` input tokens (`2,225,152` cached), and
  `59,351` output tokens. Harness initialization time is not included in Agent
  time.
- [results.json](results.json) records each round's candidate hash, binding and
  validity state, score, champion decision, private aggregate, trajectory refs,
  and solver telemetry. Full case arrays, candidate workspaces, and native
  trajectories remain in the controlled run archive rather than this product
  repository.
- The executable recipe is
  [`examples/math/ale_bench/run_iterative.py`](../../../examples/math/ale_bench/run_iterative.py),
  with its workflow, RunConfig, and usage documented in the
  [ALE-Bench README](../../../examples/math/ale_bench/README.md).

## Validation after migration to merged main

- Focused ALE-Bench and registration contract tests: **54 passed**.
- Focused Ruff check and format check: **passed**.
- Full `tests/examples/math`: **213 passed, 1 skipped, 2 environment/fixture
  failures**. The two failures are outside this contribution: the pre-existing
  AlgoTune binary-fixture/loose-text newline mismatch on the Linux transfer and
  the absent optional `alphaapollo-cgal-remesh:6.1.1` Podman image on A800.
- `git diff --check`: **passed**.

The A800 validation used an isolated source snapshot and the owner's existing
dependency directory. It did not modify another checkout, start a persistent
service, or use another user's process or GPU.
