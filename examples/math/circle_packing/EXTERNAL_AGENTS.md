# Math search with external Agent sessions

This integration lets the existing SkyDiscover-backed Math search methods use
AlphaApollo's registered external Agent sessions (Codex, Claude Code, Pi, and
Codex via Pi) to propose mutations. Every mutation is scored by the same
authoritative Circle Packing evaluator.

It adds no search algorithm, Agent harness, benchmark, training path, or
self-evolution mechanism.

## Run a bounded validation

Prerequisites:

1. Install `.[dev,math-evolve]`.
2. Authenticate the selected Agent CLI.
3. Build the evaluator image as described in the
   [Circle Packing instructions](README.md). Evaluation does not require a GPU.

From the repository root, set a model that is available to the selected Agent
and run Top-K with native Codex:

```bash
export ALPHAAPOLLO_MODEL='your-available-model-id'
python -m alphaapollo.workflows.main \
  --config examples/math/circle_packing/configs/external.yaml \
  --set runtimes.solver.options.agent=codex \
  --set runtimes.solver.options.session.sandbox=workspace-write \
  --workdir runs/math-external/topk-codex
```

Select another method by overriding the Workflow preset. For example, AdaEvolve
with native Codex:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/circle_packing/configs/external.yaml \
  --set workflow=../../../../alphaapollo/configs/domains/math/preset/adaevolve.yaml \
  --set runtimes.solver.options.agent=codex \
  --set runtimes.solver.options.session.sandbox=workspace-write \
  --workdir runs/math-external/adaevolve-codex
```

| Method | Workflow preset |
| --- | --- |
| Top-K | `alphaapollo/configs/domains/math/preset/topk.yaml` |
| Best-of-N | `alphaapollo/configs/domains/math/preset/best_of_n.yaml` |
| Beam Search | `alphaapollo/configs/domains/math/preset/beam_search.yaml` |
| OpenEvolve Native | `alphaapollo/configs/domains/math/preset/openevolve_native.yaml` |
| AdaEvolve | `alphaapollo/configs/domains/math/preset/adaevolve.yaml` |

The bounded configuration fixes the variables shared by every run:

- the same initial program and Circle Packing task;
- `random_seed=0`;
- two candidate attempts plus one seed evaluation;
- one input, one sample, and concurrency one;
- a 600-second timeout for each Agent session and candidate evaluation.

An invalid candidate consumes one candidate attempt. The candidate budget is not
a token or monetary cap, because one Agent session may make multiple model
calls.

## How the integration works

```text
workflow.name selects the MathMemory search method
    -> MathMemory selects a parent program and search context
    -> the external Agent returns SEARCH/REPLACE blocks
    -> MathDiffEnvironment applies the diff to the selected parent
    -> CirclePackingEnvironment executes and scores the complete program
    -> MathMemory records reward and lineage, advances the search, and selects a result
```

- **Final-response mode.** The recipe sets `environment_mode: final_response`
  (the runtime default is `tool_loop`). Each Agent keeps its native instructions
  and tools, but only its final `SEARCH/REPLACE` response enters the formal
  evaluation path. Tool activity, when present, is recorded separately and
  cannot provide candidate fitness.
- **Single source of reward.** The Agent produces the mutation, AlphaApollo
  materializes the full program, and the Circle Packing environment is the sole
  source of reward.
- **Fail-fast configuration.** Before any model call, the workflow rejects a
  missing MathMemory or Circle Packing environment, the `fake` Agent, native
  tool overrides, conflicting model declarations, and arbitrary CLI arguments
  (`session.extra_args`).
- **AdaEvolve auxiliary suggestions.** AdaEvolve can request paradigm
  suggestions through a fresh Agent session created from the same configured
  Agent and model. These are recorded separately and never evaluated as
  candidate programs.
- **Limits.** `environment.options.timeout_s` sets the candidate execution limit
  and the budget shown in the task, mutation, and AdaEvolve auxiliary prompts
  (default 600 seconds). The Agent session timeout is a separate limit. Set the
  candidate count with `memory.options.candidate_budget`.

## Apollo tools during evolution

Use `environment_mode: final_response_with_tools` to let Codex, Claude Code, or
Pi call selected Apollo tools while constructing a mutation. `codex_via_pi` is
not supported in this mode. The minimal recipe grants only `bash` and evaluates
two candidates. Set `ALPHAAPOLLO_MODEL` and install the prerequisites above,
then run:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/circle_packing/configs/external_tools.yaml \
  --workdir runs/math-external/topk-codex-tools
```

For Claude Code, replace the recipe's Codex session settings (the session
override replaces the whole mapping, removing Codex-only settings):

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/circle_packing/configs/external_tools.yaml \
  --set runtimes.solver.options.agent=claude_code \
  --set 'runtimes.solver.options.session={"timeout_s":180}' \
  --workdir runs/math-external/topk-claude-tools
```

For Pi, use `agent=pi` and a separate work directory.

### Granting tools

- Add exact tool IDs to `workflow.roles[].tools`, or use
  `runtimes.solver.options.tools` to add a `preset-math-*` selection (see
  [Math tools](../TOOLS.md)). All six Math IDs use the shared catalog and
  executor routing.
- Vendor runtimes must be installed separately; accepting a grant does not
  certify engine availability.

### Per-Agent tool isolation

| Agent | Behavior in `final_response_with_tools` |
| --- | --- |
| `codex` | Native Codex tools remain available, so this mode is not a tool-exclusive ablation. |
| `claude_code` | Built-in tools are disabled, MCP is enabled, and exact `mcp__alphaapollo__<tool>` approvals are added with `permission_mode: dontAsk` by default. |
| `pi` | `tool_mode: no_builtin`, so Pi's native `bash` cannot shadow Apollo's extension tool. |

Explicit settings that disable MCP or restore these built-ins are rejected. The
plain `final_response` mode keeps each Agent's native tool defaults.

### Tool ownership and state

- The Runtime owns tool resources outside the Agent/MCP process group and closes
  them before evaluating the final candidate.
- Tools return working observations, not candidate rewards. Only the final
  `SEARCH/REPLACE` response enters the Circle Packing evaluator. Retained records
  include the materialized evaluated program.
- `bash` and `python_execute` share a separate sandbox filesystem. CGAL, MATLAB,
  and Sage use the Agent workspace; Regina carries explicit state in its
  arguments. Do not assume sandbox files are visible to host tools.
- Each invocation, including an auxiliary paradigm request or a resumed Codex
  turn, gets a fresh tool owner.

### Test coverage for tool mode

- Offline coverage includes all three adapters, Top-K/AdaEvolve orchestration,
  all Math tool schemas and routes, and failure/cleanup paths.
- Opt-in container tests run two rounds through pinned SkyDiscover, actual MCP,
  Apollo `bash`, and the Circle Packing evaluator using script CLIs. Pi's test
  loads the bundled extension in a minimal Node host.
- These checks are not live Claude/Pi CLI or model acceptance, nor evidence for
  professional Math engines.

## Capability matrix

This matrix covers the plain `final_response` mode and its retained model runs.
It does not certify the Apollo tool mode above.

- `supported`: the combination has retained real Circle Packing generation and
  evaluation evidence.
- `blocked E`: the implementation path has offline coverage, but no real run was
  retained for that exact combination. `E` marks missing real-run evidence, not
  an implementation rejection.
- `unsupported` (not used below) would mean capability validation rejects the
  requested semantics.

| Search method | `codex` | `claude_code` | `pi` | `codex_via_pi` |
| --- | --- | --- | --- | --- |
| Top-K | supported T1 | supported T2 | supported T3 | supported T4 |
| Best-of-N | supported C1 | blocked E | blocked E | blocked E |
| Beam Search | supported C2 | blocked E | blocked E | blocked E |
| OpenEvolve Native | supported C3 | blocked E | blocked E | blocked E |
| AdaEvolve | supported C4 | blocked E | blocked E | blocked E |

Eight cells are supported and twelve are blocked.

| Session | Execution loop | Model and tool behavior |
| --- | --- | --- |
| `codex` | Native `codex exec` | Uses the configured Codex model and native Codex tools. |
| `claude_code` | Native `claude -p` | Uses an available Claude Code model and retains native Claude tools. |
| `pi` | Native Pi | Uses the configured model/provider and native Pi tools. |
| `codex_via_pi` | Pi compatibility entry | Uses Pi's native loop with the `openai-codex` provider; it is not a separate Codex harness. |

## Real-run validation

The eight live runs behind the `supported` cells ran on macOS arm64 with:

| Component | Validated version |
| --- | --- |
| SkyDiscover | `dc10ece02c55f49fd2f20cc1b5355fab4d8ba9e9` |
| Codex CLI | 0.153.4 |
| Claude Code | 2.1.263 |
| Pi | 0.85.1 |
| Podman | 6.1.0 |
| Evaluator image | `bf0eb0c9fc6b9f5f30aae61e58332b1bd888f408fe6cf6a1d9de0877b0e7a814` |

All eight runs used the same initial program, seed, candidate budget,
concurrency, and no-network evaluator. The table reports the selected normalized
reward, `sum(radii) / 2.635`, so a valid value may exceed 1. These values are
integration observations, not a performance ranking.

| ID | Search method | Session / model | Valid candidates | Selected reward | Native tools invoked | Duration |
| --- | --- | --- | ---: | ---: | --- | ---: |
| T1 | Top-K | Codex / `gpt-6-astra`, high | 2/2 | 0.999731461 | yes | 438.4 s |
| T2 | Top-K | Claude Code / `claude-sonnet-5` | 1/2 | 0.994163123 | no | 278.7 s |
| T3 | Top-K | Pi / `openai-codex`, `gpt-6-astra`, high | 2/2 | 1.000373077 | yes | 463.6 s |
| T4 | Top-K | Codex via Pi / `openai-codex`, `gpt-6-astra`, high | 2/2 | 0.997296518 | yes | 289.2 s |
| C1 | Best-of-N | Codex / `gpt-6-astra`, high | 2/2 | 0.998052390 | yes | 338.2 s |
| C2 | Beam Search | Codex / `gpt-6-astra`, high | 2/2 | 1.000373086 | yes | 684.8 s |
| C3 | OpenEvolve Native | Codex / `gpt-6-astra`, high | 2/2 | 1.000373086 | yes | 340.9 s |
| C4 | AdaEvolve | Codex / `gpt-6-astra`, high | 2/2 | 1.000373087 | yes | 301.8 s |

The runs produced 16 candidate attempts, 15 of which passed geometry validation.
T2's first mutation was materialized but contained overlapping circles, so the
authoritative evaluator assigned it zero reward; its second mutation was valid
and selected. Invalid Agent output therefore still passes through the canonical
validation path.

### Coverage limits

- The Claude Code run retained its native tool configuration but did not invoke
  a tool. Tool-event handling is covered by runtime tests rather than this live
  run.
- AdaEvolve auxiliary planning remained enabled but was not triggered during
  the two-candidate run.
- The two-candidate runs do not exercise a complete Best-of-N cycle, Beam
  pruning beyond width five, OpenEvolve island migration, or longer-running
  search behavior.
- The twelve `blocked E` cells have no retained real-run evidence.
- These runs validate method/session integration. They do not establish
  long-run stability, convergence, or comparative performance.

### Offline regression suite

The offline suite below skips only its explicitly gated live-CLI smoke tests;
the eight live runs above are the separate real-session evidence.

```bash
ALPHAAPOLLO_LIVE_CODEX=0 \
ALPHAAPOLLO_LIVE_CLAUDE=0 \
ALPHAAPOLLO_LIVE_PI=0 \
python -m pytest -q \
  tests/integration/workflows/test_main.py \
  tests/integration/workflows/memory \
  tests/integration/workflows/test_math_presets.py \
  tests/integration/workflows/test_external_runtime.py \
  tests/unit/reasoning/test_external_agent_runtime_layout.py \
  tests/unit/reasoning/runtime/test_external_cli.py \
  tests/unit/reasoning/runtime/test_external_codex.py \
  tests/unit/reasoning/runtime/test_external_claude_code.py \
  tests/unit/reasoning/runtime/test_external_pi.py \
  tests/unit/common/environment/test_circle_packing.py
```

## Generated outputs

Each run writes its reproducibility evidence under the `--workdir` directory
(`runs/math-external/` in the commands above, which is Git-ignored):

- the launch arguments, resolved configuration, component versions, budget,
  timing, status, and selected result;
- the sampled parent/context, candidate lineage, observations, and selection;
- the Agent response and events, materialized program, authoritative reward,
  and termination state;
- the retained workflow result and method-specific search checkpoint.

These outputs stay outside the repository because they can be large and may
contain machine-specific metadata. Do not commit credentials, private paths, or
full trajectory directories.
