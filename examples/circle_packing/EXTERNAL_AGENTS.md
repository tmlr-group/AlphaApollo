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
Direct-runtime Math recipes retain their current behavior. In the new mode,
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
| Top-K | blocked C | blocked H | blocked H | blocked H |
| Best-of-N | blocked C | blocked H | blocked H | blocked H |
| Beam Search | blocked C | blocked H | blocked H | blocked H |
| OpenEvolve Native | blocked C | blocked H | blocked H | blocked H |
| AdaEvolve | blocked C | blocked H | blocked H | blocked H |

- **C:** Codex CLI 0.153.4 was found and its help inspected; no real run was
  performed. The canonical Podman evaluator and an approved model execution
  plan are still needed.
- **H:** No Claude/Pi CLI was found during the initial host inspection. Install
  and qualify that CLI, provide its model/provider access and the canonical
  Podman evaluator, then retain real-run evidence.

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
No real-run results are included here yet.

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
