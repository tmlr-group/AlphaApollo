# Math search with external Agent sessions

Issue #439 composes existing MathMemory search with existing external Agent
sessions. #445 owns the broader Math roadmap. The five pinned search methods
come from #411; this path adds no search algorithm, harness, benchmark, or
training integration. External isolation work in #421/#426/#462 is separate;
this recipe uses the registered sessions available in the source checkout.

## Ownership and configuration

```text
workflow.name selects the MathMemory search method
    -> MathMemory selects parent/context and renders the search prompt
    -> runtimes.solver.options.agent/model select the external session
    -> the native Agent runs its own loop and returns SEARCH/REPLACE text
    -> MathDiffEnvironment materializes that diff against the selected parent
    -> CirclePackingEnvironment executes and scores the complete candidate
    -> MathMemory records reward/lineage, updates search, and selects a measured result
```

The explicit `environment_mode: final_response` preserves native tool defaults
and delivers task instructions as user context, leaving the harness base
instructions in place. Native tool activity has synthesized zero-reward
transitions. Exactly one final response is submitted to the authoritative
Environment. Native previews do not supply candidate fitness. Original diff,
materialized program, normalized native events with their raw records, and
external termination reasons remain distinguishable in artifacts. External
generations are non-trainable; unavailable token IDs/log probabilities remain
absent.

The existing `tool_loop` default still requires Environment-owned tools.
The Math diff adapter scopes the standalone Environment's complete-program
instruction to the evaluator: the Agent returns only SEARCH/REPLACE blocks,
and AlphaApollo submits the materialized program. In the new mode,
configuration validation requires MathMemory, Circle Packing, and a registered
non-fake session. It rejects AlphaApollo tool grants, a conflicting role/session
model, disabled/replaced native tool sets, and arbitrary `session.extra_args`.
Codex `config_overrides` support only provider routing (`model_provider` and
`model_providers.*`) and reasoning settings (`model_reasoning_effort` and
`model_reasoning_summary`); model/instruction/tool overrides are rejected.
Use the declared session options for timeout, sandbox, provider, thinking,
permissions, and any supported monetary cap. Each session's own validation
still applies. CLI installation, authentication, model availability, and native
tool permissions must also be verified on the execution host.

AdaEvolve auxiliary paradigm generation uses the same configured session and
model in a fresh workspace, without evaluating a candidate or running candidate
workspace hooks. JSON output is requested in the prompt and validated locally
against the requested schema; it is not advertised as provider-enforced strict
decoding. Its usage, duration, and external evidence go to the Math auxiliary
journal. A short run may not encounter stagnation, so two-round evidence alone
does not establish that this auxiliary branch ran.

## Capability matrix

`supported` requires retained real Circle Packing generation/evaluation
evidence; `blocked` means the configured path has offline coverage but lacks
that evidence or an execution prerequisite. `unsupported` means capability
validation rejects the requested semantics. Offline fixtures are not model or
CLI integration results, and these smokes are not performance comparisons.

| Search method | `codex` | `claude_code` | `pi` | `codex_via_pi` |
| --- | --- | --- | --- | --- |
| Top-K | supported T1 | supported T2 | supported T3 | supported T4 |
| Best-of-N | supported C1 | blocked E | blocked E | blocked E |
| Beam Search | supported C2 | blocked E | blocked E | blocked E |
| OpenEvolve Native | supported C3 | blocked E | blocked E | blocked E |
| AdaEvolve | supported C4 | blocked E | blocked E | blocked E |

- **T1–T4:** Bounded local Mac integration evidence is recorded below. Support
  means two completed mutation/evaluation attempts and a valid generated result;
  it does not promise two valid mathematical candidates or reliable completion
  on every run. The Claude and Pi qualifications are part of these statuses.
- **C1–C4:** The remaining native Codex column has two valid generated candidates
  per method. C2 retained recovered network warnings. C4 kept auxiliary planning
  enabled but did not trigger it; that branch remains unverified by real runs.
- **E:** No retained real-run evidence for this method/session cell yet. Having
  the CLI, authentication, and evaluator ready does not validate another method.

| Session | Actual loop | Model/provider and tool constraints |
| --- | --- | --- |
| `codex` | Native `codex exec` | Configured model; optional declared provider routing. Native Codex tools; default registered sandbox is read-only, with workspace-write selectable explicitly. |
| `claude_code` | Native `claude -p` | Configured model must be available to Claude Code. Native tools retained; session safe mode and permission policy still govern actual execution. |
| `pi` | Native Pi | Configured model and optional `session.provider`; native Pi tools. Provider/authentication availability must be recorded. |
| `codex_via_pi` | Pi compatibility mode | Pi loop with fixed `openai-codex` provider and configured model. Native Pi tools; this is not the native Codex harness. |

Unsupported configurations include `fake`, non-Circle-Packing environments,
missing MathMemory, native tools disabled through `tools`/`tool_mode`, arbitrary
CLI overrides, or conflicting model declarations. They fail before model
execution rather than falling back to a different path.

## Bounded execution recipe

Install `.[dev,math-evolve]`, install/authenticate the selected CLI, and build
the image using the [Circle Packing instructions](README.md). First evaluate
the included seed to verify the canonical evaluator is working. No GPU is
required for Circle Packing evaluation. A GPU such as A100 is relevant only
if the chosen provider serves its model there.

From the repository root, after selecting an actually available model:

```bash
export ALPHAAPOLLO_MODEL='your-available-model-id'
python -m alphaapollo.workflows.main \
  --config examples/circle_packing/configs/external.yaml \
  --set runtimes.solver.options.agent=codex \
  --set runtimes.solver.options.session.sandbox=workspace-write \
  --workdir runs/math-external/codex/runs/topk
```

The recipe has two candidate attempts, one input, one sample, concurrency one,
and 600 seconds per Agent session and per candidate evaluation. The seed is an
additional evaluation. Invalid attempts consume the candidate budget. One
Agent session can make multiple model calls, so this is not a token or dollar
cap; use a provider budget and the session's supported cap where available.
Native tool permissions remain the selected harness's responsibility; the
no-network Podman boundary applies to canonical candidate evaluation.

Select another method by overriding the Workflow path, for example:

```bash
python -m alphaapollo.workflows.main \
  --config examples/circle_packing/configs/external.yaml \
  --set workflow=../../../alphaapollo/configs/preset/math/adaevolve.yaml \
  --set runtimes.solver.options.agent=pi \
  --set runtimes.solver.options.session.provider=your-provider \
  --workdir runs/math-external/pi/runs/adaevolve
```

The method names are `topk`, `best_of_n`, `beam_search`, `openevolve_native`,
and `adaevolve`. `workflow.name` remains the sole algorithm authority; there is
no `memory.options.method`. `memory.options.database` uses pinned method
defaults in this bounded recipe. Set method-specific database options explicitly
when reproducing another experiment; do not assume these are the tuned settings
from the separate direct-runtime YAMLs. Keep `retry_times` consistent with
AdaEvolve's `max_error_retries + 1` if changing its retry configuration.

Use distinct output directories for each method/harness/model cell. The full
matrix at this budget means 20 runs and 40 candidate Agent sessions, plus 20
seed evaluations and any triggered AdaEvolve auxiliary sessions. Start with
one two-candidate cell and inspect artifacts before allocating that full budget.
To exercise real paradigm generation, separately use a bounded AdaEvolve
stagnation run and verify the auxiliary journal; do not disable the feature to
claim support.

## Evidence and reproducibility

The implementation was developed from AlphaApollo revision
`6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae`. SkyDiscover remains pinned to
`dc10ece02c55f49fd2f20cc1b5355fab4d8ba9e9`. The final implementation revision
and the execution host's CLI/provider versions must accompany each real run.
The Top-K row was exercised on macOS arm64 on 2026-09-08 with Codex CLI
0.153.4, Claude Code 2.1.263, Pi 0.85.1, and Podman 6.1.0. All four final runs
used source base `bbdcd90f28c353a6514f2214e80a30087190e2d6` plus the retained
Math prompt-boundary fix and regression test. Each manifest includes the same
`source.patch` SHA-256:
`c1873fc6866d2416f4d64653f6af49609709995ce45ed460be0a3b28be5bd375`.

| Evidence | Session / actual model | Valid candidates | Selected reward | Duration (s) |
| --- | --- | --- | --- | --- |
| T1 | native Codex / `gpt-6-astra`, high | 2/2 | 0.999731461 | 438.4 |
| T2 | Claude Code / `claude-sonnet-5` | 1/2 | 0.994163123 | 278.7 |
| T3 | Pi / `openai-codex`, `gpt-6-astra`, high | 2/2 | 1.000373077 | 463.6 |
| T4 | Codex via Pi / `openai-codex`, `gpt-6-astra`, high | 2/2 | 0.997296518 | 289.2 |

The two Pi entries exercise different registered configuration paths over the
same native Pi loop and provider; they are not independent harnesses. Each run
used two candidate attempts plus a seed evaluation, a 600-second native-session
timeout, and the same no-network Podman evaluator image
`bf0eb0c9fc6b9f5f30aae61e58332b1bd888f408fe6cf6a1d9de0877b0e7a814`.
Some runs overlapped in time. These scores and durations are integration
observations, not a performance ranking.

Qualifications and retained failures:

- T2's first mutation materialized correctly but failed geometry validation
  because circles overlapped. It received zero; the second mutation was valid
  and selected. Both final T2 sessions advertised native tools but did not call
  them, so this run does not establish successful native tool execution.
- An earlier Claude run returned a full program instead of a diff on its first
  attempt. That failure motivated the prompt-boundary fix. Its native tool
  events and permission denials remain retained with the failed run.
- The first Pi run had a valid first candidate, then hit the 600-second native
  timeout without a final response on its second attempt. T3 is a repeat with
  the same configuration. The timeout and partial stream remain retained;
  successful repetition does not erase that reliability observation.
- Pi's adapter currently reports the terminal assistant message's usage rather
  than total native-session usage. Do not use those values for cost comparisons.

Local evidence roots under `runs/math-external/`:

| Evidence | Directory |
| --- | --- |
| T1 | `mac-topk-codex-20260908T101925Z` |
| T2 | `mac-topk-claude_code-20260908T101528Z` |
| T3 | `mac-topk-pi-20260908T103244Z` |
| T4 | `mac-topk-codex_via_pi-20260908T102216Z` |
| Earlier Claude format failure | `mac-topk-claude_code-20260908T100547Z` |
| Earlier Pi timeout | `mac-topk-pi-20260908T101649Z` |

These ignored local directories contain manifests, exact commands, resolved
configurations, source patches, trajectories, candidate programs, and audit
results. They are retained on the execution host and are not bundled with the
repository or published to GitHub. Sanitize and attach the needed traces when
sharing the contribution. The other 12 cells and AdaEvolve's real auxiliary
branch remain unverified.

### Remaining native Codex column

Four additional sequential Mac runs on 2026-09-08 used native Codex CLI
0.153.4, `gpt-6-astra` with high reasoning effort, the same seed program and
evaluator image, and two candidate attempts plus one seed evaluation per run.
The native-session and evaluator timeouts remained 600 seconds each. Every
candidate completed generation and canonical evaluation successfully, and every
run exercised native Codex tools.

| Evidence | Search method | Valid candidates | Selected reward | Duration (s) |
| --- | --- | --- | --- | --- |
| C1 | Best-of-N | 2/2 | 0.998052390 | 338.2 |
| C2 | Beam Search | 2/2 | 1.000373086 | 684.8 |
| C3 | OpenEvolve Native | 2/2 | 1.000373086 | 340.9 |
| C4 | AdaEvolve | 2/2 | 1.000373087 | 301.8 |

These runs used the same source HEAD and implementation/test patch as T1–T4.
Their complete retained worktree patches also include the earlier Top-K
documentation update, with SHA-256
`d41035b7c28ff9e0ed8467728018436fb665470cd1d5efb433957f260b19957a`.
The implementation/test portions still have SHA-256
`c1873fc6866d2416f4d64653f6af49609709995ce45ed460be0a3b28be5bd375`.
This column required no further implementation fix.

The audits verify the configured method against the Workflow and Math journal,
sampled parent/context lineage, raw-diff application, actual evaluated program
hashes, no-network canonical execution, native tools, and the highest-scoring
final selection. C2 also retains the Beam expansion state; C3 retains the
OpenEvolve island/archive state; C4 retains adaptive iteration and best-score
state. The final two-candidate budgets were respected.

Qualifications:

- C1 retains pinned Best-of-N `best_of_n=5`; two attempts do not complete a full
  five-candidate parent cycle. C2 retains beam width five and does not exercise
  pruning beyond that width. C3 does not establish island migration behavior.
- C2 recovered from a network reconnection and WebSocket-to-HTTPS fallback.
  Both native sessions returned final candidates within their individual
  timeouts. The warnings remain in its audit and raw evidence.
- C4 keeps `use_paradigm_breakthrough=true` and explicitly sets
  `paradigm_window_size=2`, `paradigm_improvement_threshold=0.75`, and
  `paradigm_num_to_generate=1`. The seed and first candidate both improved the
  recorded best score, so the threshold was not met before the second attempt.
  No auxiliary model call occurred. Island seed copies are treated as migrations
  and excluded from improvement history. Enabling the feature does not validate
  its invocation, JSON response, or use in a later candidate.
- These bounded runs are integration evidence, not algorithm rankings or
  evidence of long-run convergence. They cover all five search methods when
  combined with T1; the full issue's remaining acceptance criteria still apply.

Local evidence roots under `runs/math-external/`:

| Evidence | Directory |
| --- | --- |
| C1 | `mac-best_of_n-codex-20260908T114848Z` |
| C2 | `mac-beam_search-codex-20260908T115454Z` |
| C3 | `mac-openevolve_native-codex-20260908T120657Z` |
| C4 | `mac-adaevolve-codex-20260908T121358Z` |

Each directory retains exact launch arguments, resolved configuration, source
patch, native trajectories, candidate programs, `audit.py`, and `audit.json`.
The local `codex-column-20260908` directory contains a consolidated summary.
These ignored artifacts have not been published to GitHub.

Offline coverage uses the actual pinned search implementations, registered
session argument builders/event parsers, Math diff materialization, canonical
geometry validator, Workflow executor, and artifact writer. Only the CLI process
and candidate subprocess are replaced by deterministic fixtures. All 20 cells
exercise two valid candidates and an invalid-first retry. Separate runtime
tests cover termination failures, cleanup, task payload boundaries, native
instructions, and auxiliary schema errors.

```bash
python -m pytest -q tests/workflows/memory/test_math_external.py \
  tests/workflows/memory/test_math_external_auxiliary.py \
  tests/reasoning/runtime/test_external_agent_runtime.py
```

Retain the complete per-cell output directory, exact launch command, resolved
configuration, and the non-secret environment settings used to resolve it.
Save that configuration with the run manifest: the ordinary Workflow report
contains a configuration digest, not a full configuration snapshot. Join the
generated artifacts by task/candidate ID:

| Artifact | Evidence |
| --- | --- |
| `report.json`, per-cell `result.json` | Configuration digest, model, run identity, status, timing and errors. Retain the matching resolved configuration separately. |
| `workflow-memory.jsonl` | Seed score, sampled parents/context, each valid/invalid observation, retries, auxiliary calls, selected candidate and budget termination. |
| `trajectories.jsonl` | Raw generation text, materialized `executed_action`, authoritative transitions/rewards, configured model, native events/usage, external termination and runtime duration. |
| `workflow_results.jsonl` | Retained canonical output and its selected step/branch. |
| Math checkpoints | Durable search state and canonical evaluated programs for resume/provenance. |

For each real cell, publish its status, source/CLI/provider versions, command,
resolved configuration, candidate budget, score, retained candidate ID, duration,
error (including failed cells), and a durable trace location. Sanitize private
paths and credentials before publishing artifacts. Update a matrix cell to
`supported` only after this evidence exists. #439 remains open until its real-run
acceptance criteria are satisfied.
