# Multi-Agent Workflows (#160)

How the multi-agent capability works, how to run it, every parameter it accepts,
and worked examples. Covers the four workflow tiers (`preset: single` →
`preset: ensemble` → `custom` → `auto`) plus fleet routing, as landed on the
`#160` branch stack (A1 #161 · A2 #163 · A3/A4 #164/#168).

**The invariant, everywhere:** *the model proposes, code validates and executes.*
An LLM never mutates control flow directly. Every structural decision — how many
branches, which topology, when to retry — is made or capped by code, recorded as
an audit event before it takes effect, and bounded before the run starts.

---

## 1. Architecture

```
                 user YAML config
                        │
                        ▼
               WorkflowConfig  (versioned, fail-loud; workflow: block)
                        │
                        ▼
          ┌──────────── workflow.mode dispatch ────────────┐
          │                                                │
          │ preset: single    → one propose→verify→revise  │   structure: CODE
          │ preset: ensemble  → N branches + vote/synthesis│   structure: CODE
          │ custom            → author-written agent graph │   structure: AUTHOR (code-validated)
          │ auto              → model-proposed plan        │   structure: MODEL (code-capped)
          └──────────────────────┬─────────────────────────┘
                                 │ every branch/node runs through the same seam
                                 ▼
              build_role_runtime (composition root, build.py)
                                 │
                                 ▼
        AgentRuntime → Environment → ToolExecutor / sandbox   (MVP, unchanged)
                                 │
                                 ▼
                        GenerationBackend
              (OpenAICompatibleBackend, or FleetBackend for
               capability routing + replica balancing, §7)
```

File map (all under `alphaapollo/reasoning/workflows/` unless noted):

| File | Owns |
|---|---|
| `config.py` | `WorkflowConfig` and every block below; all validation |
| `build.py` | composition root: `build_vanilla_workflow` (single runs, both verifier kinds) and `build_role_runtime` (the per-role seam every topology reuses) |
| `vanilla.py` | the single propose→verify→revise workflow each branch/node is built from |
| `ensemble.py` | the `ensemble` preset: N branches, `majority_vote`, synthesis combine |
| `graph.py` | `custom`: `AgentNode`, `validate_graph`, `run_agent_graph`, bounded retry |
| `auto.py` | `auto`: `validate_plan`, one-repair loop, fallback, `run_auto_workflow` |
| `alphaapollo/common/generation/{fleet,routing}.py` | fleet registry + `FleetBackend` |
| `alphaapollo/reasoning/eval/batch.py` | the resumable `problems × conditions × k` matrix; mode-agnostic |

Every branch and every graph node is one solver-style (or verifier-style) agent
call assembled by `build_role_runtime` — the same backend / Environment / tool /
sandbox wiring as a vanilla run. Multi-agent is composition on top of the MVP
seams, not a second runtime.

---

## 2. The `workflow:` config block

Everything multi-agent is selected by one block in the standard versioned config
(`version: 1`, unknown keys/values rejected at load time, never coerced):

```yaml
workflow:
  mode: preset          # preset | custom | auto   (named by WHO WROTE the shape)
  preset: single        # single | ensemble        (mode: preset only)
  ensemble: {...}       # tuning for preset: ensemble        (§3)
  agents: [...]         # the written graph, mode: custom only (§4)
  max_agents: 8         # caps on a MODEL's proposal, mode: auto only (§5)
  max_depth: 2
```

| Field | Type / range | Default | Notes |
|---|---|---|---|
| `mode` | `preset` \| `custom` \| `auto` | `preset` | omit the whole block → identical to pre-#160 behaviour |
| `preset` | `single` \| `ensemble` | `single` | only read under `mode: preset` |
| `ensemble` | mapping | see §3 | only read under `preset: ensemble` |
| `agents` | list of nodes | `[]` | required non-empty under `custom`; **a config error under any other mode** |
| `max_agents` | 1..32 | 8 | `auto` proposal cap; over-cap ⇒ rejected, never trimmed |
| `max_depth` | 1..8 | 2 | `auto` dependency-chain cap |

Cross-mode keys are **load-time errors**, not inert: writing `agents:` under
`preset`, or `max_agents` under `custom`, is rejected — a knob that cannot take
effect is how a config and a run drift apart.

Three promises, one per tier:

1. Configure nothing → byte-identical to the current single-run MVP.
2. `preset: ensemble` / `custom` → multi-branch, structure owned by code/author.
3. `auto` → model-drafted structure, but code holds the caps and the model can
   never exceed them; the worst case is always one vanilla run, never a crash or
   a runaway swarm.

---

## 3. `preset: ensemble` — N branches + one combine step

N independent branch runs of the vanilla workflow, then one code-owned combine
step. Nothing a model emits can change how many branches run or how the answer
is chosen.

```yaml
workflow:
  mode: preset
  preset: ensemble
  ensemble:
    n: 5                # 1..32 branches; ignored (and dropped from the digest)
                        # when `angles` is set
    angles:             # optional; one branch per angle, then ONE synthesis step
      - direct computation
      - algebraic manipulation
      - verification by estimation
    combine: vote       # vote | synthesis
```

| Field | Type / range | Default | Semantics |
|---|---|---|---|
| `n` | int, 1..32 | 5 | branch count when `angles` is unset |
| `angles` | list[str], ≤32 | `()` | specializes each branch's *problem text* (system prompt untouched); branch count = `len(angles)` |
| `combine` | `vote` \| `synthesis` | `vote` | how the final answer is chosen |

- **`combine: vote`** — deterministic `majority_vote` over the branches' final
  answers. No LLM judge. Answers are grouped by the normalized form in
  `answers.py` (so `204`, `204.0`, `$204$`, `\frac{408}{2}` vote together);
  branches with no extractable answer **abstain** rather than forming a bloc;
  ties break to the **lowest branch index**, so the result is deterministic for
  a given result set regardless of completion order.
- **`combine: synthesis`** — exactly one extra solver-style step that reads all
  branch results and writes the final answer. One step, never a loop.

Seeding: branch *i* runs with `seed + i`; the synthesis step uses index `N`.
Set `solver.temperature > 0` — identical samples make a vote a rubber stamp.

Example: `examples/reasoning/workflow_preset.yaml`, `plan_modes.yaml`.

---

## 4. `mode: custom` — an author-written agent graph (A4)

You write the topology: which agents exist, what each may use, and who feeds
whom. A `verifier` is a real graph node with its own edges, not a step inside
every branch.

```yaml
workflow:
  mode: custom
  agents:
    - id: algebra                 # author's name; used for edges + audit only
      role: solver                # solver | verifier | synthesis
      depends_on: []              # roots read the problem statement only
      model: null                 # null → inherit config.solver.model
      system_prompt: "You are a careful algebraist."   # null → role default
      tools: null                 # null → inherit tools.solver; [] → refuse
      task: "Set up the equations and solve them symbolically."
    - id: check
      role: verifier
      depends_on: [algebra]
      task: "Is the reasoning sound? Name any error."
      on_fail:                    # optional bounded replay, verifier nodes only
        retry: [algebra]          # must be the verifier's OWN upstream
        max_iterations: 2         # 1..5 extra attempts
    - id: final
      role: synthesis             # at most one; must be a sink
      depends_on: [algebra, check]
      task: "Give the single final answer."
```

### 4.1 Node parameters (`AgentSpec`)

| Field | Type | Default | Semantics |
|---|---|---|---|
| `id` | non-empty str | required | for edges and the audit record only — executed branch ids are code-minted (`node-0`, `node-1`, … by topological position), so a hostile or colliding id can never reach a branch id or a filesystem path |
| `role` | `solver` \| `verifier` \| `synthesis` | required | `solver`/`synthesis` produce answer text; `verifier` produces a PASS/FAIL verdict that is recorded and can never become the run's answer |
| `depends_on` | list of node ids | `[]` | the REAL information flow: a node sees only its dependencies' outputs, framed into its prompt |
| `model` | str \| null | null | per-node override of `config.<role>.model` |
| `system_prompt` | str \| null | null | REPLACES the built-in role prompt. For verifier nodes, restate the output contract (`VERDICT: PASS/FAIL`, `FEEDBACK:` line) or every reply parses as FAIL |
| `tools` | list \| null | null | `null` inherits `tools.<role>`; `[]` is an **explicit refusal** (tool-free even under the `python_code` condition); allowed names: `python_code`, `read`, `bash`, `edit`, `write`, `grep`, `find`, `ls` |
| `task` | str | `""` | this node's instruction; empty → the role's generic prompt carries the job |
| `on_fail` | mapping \| null | null | bounded replay on FAIL (§4.3); verifier nodes only |

### 4.2 Validation (`validate_graph`) — all before anything runs

Checked in order, first coherent failure returned, never a partial accept:

1. non-empty node list;
2. node count ≤ **32** (`MAX_CUSTOM_NODES`) — checked on the raw entries before
   any interpretation;
3. per-node shape (ids, known roles, known tool names);
4. unique ids, no self-dependency, no dangling `depends_on`;
5. acyclicity via Kahn topological sort — the sort output is also the execution
   order (first-declared first among ready nodes), so runs are deterministic;
6. dependency depth ≤ **8** (`MAX_CUSTOM_DEPTH`);
7. **the answer rule**: a `verifier`/`synthesis` node must depend on something;
   a `synthesis` node is unique and a sink; and exactly ONE terminal
   answer-producing node exists. `solver → verifier` is valid (the answer is the
   solver's); two independent solvers with no synthesis is NOT (two candidate
   answers, no code-owned rule to pick one). A verifier may be a leaf that feeds
   nothing — its product is its recorded verdict.

The custom caps (32/8) are deliberately looser than the `auto` proposal caps: a
written graph is trusted input, still checked for structure but not held to a
proposal budget.

### 4.3 Bounded retry (`on_fail`)

`on_fail` is **not a graph edge** — the graph stays acyclic (the cycle check is
the ground every other safety property stands on). It is a replay instruction
for the executor:

- When the verifier returns FAIL, re-run the nodes named in `retry` — plus
  everything between them and the verifier (a fresh draft checked against a
  stale intermediate would compare mismatched work) — with the verdict's
  `FEEDBACK` injected into their prompts. At most `max_iterations` (1..5,
  `MAX_RETRY_ITERATIONS`) extra rounds; code holds the cap, not the verdict.
- `retry` may only name the verifier's **own upstream**: naming a node it does
  not depend on is a config error (that verdict never saw the work it would
  re-run). Downstream nodes are never replayed — they run once, after the
  retries settle, reading the surviving version.
- Each attempt keeps its own branch (`node-0`, `node-0~1`, `node-0~2`), so
  superseded work stays in the trajectory rather than being overwritten, and
  each replay emits its own audit event naming the verdict that caused it —
  recorded BEFORE the replay runs.
- A run that exhausts its retries **still answers**, and records
  `retries_exhausted`, so a solve-rate can never read four failed attempts as a
  clean solve.

Examples: `agent_graph.yaml` (short) · `agent_graph_full.yaml` (every key
annotated) · `agent_graph_retry.yaml` (retry shape) · `agent_graph_retry_hard.yaml`
(a retry that actually fires, live) · `agent_graph_loop.yaml` (the unrolled-DAG
alternative to a retry).

---

## 5. `mode: auto` — the model proposes, code disposes (A3)

The model emits a plan as JSON — a list of `{id, task, depends_on}` — and code
does everything else:

```yaml
workflow:
  mode: auto
  max_agents: 4     # hard cap; an over-cap proposal is rejected, not trimmed
  max_depth: 2
```

Flow (`run_auto_workflow`):

1. **Propose** — one planner call (branch id `planner`) asks for the JSON plan.
2. **Validate** (`validate_plan`) — JSON shape, unique ids, known references,
   cycle check, `max_agents` / `max_depth`. Same machinery as §4.2; a plan node
   is task-only (no roles, no per-node overrides — that is what `custom` adds).
3. **Repair once** — on failure the validation errors are fed back verbatim for
   exactly one corrected attempt (branch id `planner-repair`).
4. **Fallback** — a second failure means one plain vanilla run (branch id
   `fallback`). Zero partial execution: a rejected plan runs nothing.
5. **Execute** — the validated plan runs as vanilla branches in dependency
   order (code-minted branch ids `task-0`, `task-1`, …), then one synthesis.

The planning decision — proposal, verdict, repair, outcome
(`valid` / `repaired` / `fallback`) — is written to the trajectory as an audit
event before execution, so "why did this topology run" is answerable after the
fact. Worst case is always a vanilla run, never a crash.

Example: `examples/reasoning/workflow_auto.yaml`.

---

## 6. Tools and sandbox

Multi-agent runs use the MVP's tool path unchanged; the graph only decides *who*
gets *what*.

```yaml
tools:
  solver: [python_code]   # role-level grants (what a node inherits)
  verifier: []
  max_tool_calls: 4       # per Environment episode; over-budget calls are
                          # refused (a distinct non-failure event), never executed
  timeout_s: 30.0         # per tool execution, system-owned hard bound
```

Three gates decide whether a node's tool call actually executes:

1. **Condition** — grants are live only under the `python_code` condition
   (`evaluation.conditions`). Under `no_tool` a grant is recorded and inert.
   The interactive viewers run `conditions[0]`.
2. **Grant** — role-level `tools.<role>`, per-node `tools` override
   (`null` inherit / `[]` refuse / explicit list narrows or widens).
3. **Backend** — with the offline `fake` backend, tool calls execute against the
   self-contained reference Environment (`PythonToolEnvironment` +
   `FakeToolExecutor`, no sandbox) so CI needs no container. With a real backend
   (or an injected bridge), the **production stack** runs:
   `ToolGateway → GatewayToolBridge → DefaultEnvironment`, executing through
   `ExecutionRuntime`, which **only permits the isolated podman backend** —
   passing anything else raises. `timeout_s` rides in the `ExecutionContext` so
   a model-written infinite loop cannot pin a worker.

Available tools: the internal `<python_code>` tag path plus the public
structured tools `read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`.

Verifier kinds (from #125): `verifier.kind: llm_as_judge` (default) or `lean4`
(deterministic Lean 4 checking, sandboxed). The `lean4` kind applies to the
vanilla assembly path — i.e. `single` runs and ensemble branches. Graph
verifier **nodes** are always LLM judges; their per-node prompt/tools follow §4.

---

## 7. Fleet routing (A1, merged via #161)

`FleetBackend` implements the same `GenerationBackend` protocol every runtime
consumes: L1 capability→model selection, L2 replica balancing, 30s circuit
breakers, ≤3 attempts, per-endpoint latency stats.

```python
from alphaapollo.common.generation import FleetBackend
from alphaapollo.common.generation.fleet import load_registry

registry = load_registry("config/fleet.json")   # validates; unknown default_model raises
backend = FleetBackend(registry, balance_replicas=True)
workflow = build_vanilla_workflow(config, ..., solver_backend=backend)
```

Fleet JSON (one entry per model; `endpoint` is the L2 address a router already
load-balances, `replicas` are the raw per-server URLs used only when
`balance_replicas=True`):

```json
{
  "default_model": "qwen3-8b",
  "session_affinity": true,
  "failover": true,
  "models": [
    {
      "name": "qwen3-8b",
      "endpoint": "http://10.0.0.1:8000/v1",
      "capabilities": ["solver", "verifier"],
      "weight": 1,
      "replicas": ["http://10.0.0.1:8000/v1", "http://10.0.0.2:8000/v1"]
    }
  ]
}
```

Status: fleet is available at the backend **seam** (programmatic injection, plus
`scripts/loadtest_fleet.py` / `scripts/stress_generation_fleet.py` harnesses).
A config-file `backend: fleet` option for `RoleConfig` is not wired yet —
`solver.backend` accepts `fake | openai_compatible` today. Fleet unset ⇒ the
single-endpoint path is byte-identical.

---

## 8. Running it

### 8.1 One-shot with live topology view — `scripts/terminal_workflow.py`

```bash
PYTHONPATH=. python scripts/terminal_workflow.py \
    --config examples/reasoning/agent_graph.yaml            # offline, fakes

set -a; source /path/to/.env; set +a                        # OPENAI_BASE_URL / OPENAI_API_KEY
PYTHONPATH=. python scripts/terminal_workflow.py \
    --config examples/reasoning/agent_graph_retry_hard.yaml \
    --live --problem 63 --clip 300
```

| Flag | Meaning |
|---|---|
| `--config PATH` | WorkflowConfig YAML/JSON (required) |
| `--problem ID` | AIME problem id (default: first) |
| `--live` | real endpoint from `OPENAI_BASE_URL` / `OPENAI_API_KEY` env |
| `--model NAME` | model name for `--live` (default `deepseek-chat`) |
| `--preset single\|ensemble` | override `workflow.preset` |
| `--seed N` | base seed (default 0) |
| `--clip N` | truncate long model text at N chars; `0` = never |
| `--out PATH` | run directory (default: a fresh temp dir per invocation) |
| `--mermaid [PATH]` | also emit the executed topology as Mermaid (`-`/no value prints it) |
| `--no-colour` | plain output |

### 8.2 Interactive shell — `scripts/apollo.py`

```bash
PYTHONPATH=. python scripts/apollo.py --config examples/reasoning/agent_graph.yaml --live
```

Flags: `--config`, `--live`, `--model`, `--seed`. Inside the shell:

| Command | Does |
|---|---|
| `/mode <name>` | switch workflow mode (`preset` / `custom` / `auto`) |
| `/set k=v` | override any field, e.g. `/set workflow.ensemble.n=5` |
| `/config <path>` | load a different YAML |
| `/live [model]` | switch to the real endpoint |
| `/graph` | draw the topology **without running anything** (preview = executor, same validator) |
| `/last` | re-show the last run's topology + its Mermaid |
| `/help` · `/quit` | |

### 8.3 The evaluation batch matrix — `alphaapollo.reasoning.eval.main`

Mode-agnostic: a cell is one *run* under `config.workflow`, whatever its shape;
the matrix (`problems × conditions × k`), run ids, per-run layout, resume, and
the paired report are identical in every mode.

```bash
PYTHONPATH=. python -m alphaapollo.reasoning.eval.main \
    --config examples/reasoning/plan_modes.yaml \
    --set workflow.ensemble.n=5 --set evaluation.k=32
```

| Flag | Meaning |
|---|---|
| `--config PATH` | required |
| `--workdir PATH` | output dir (default: `config.output_dir`) |
| `--set a.b=c` | dotted override applied before validation (repeatable) |
| `--no-resume` | ignore existing per-run results |
| `--shard I/N` | run only cell shard I of N (multi-instance parallelism) |
| `--reverse` | process cells tail-first (cooperating helper instance) |
| `--quiet` | suppress per-run progress lines |

Outputs per cell: `<condition>/pNNNN/sample-SSS/{traj.jsonl, artifacts/, result.json}`
plus `report.json` / `report.md` (pass@1, pass@k, paired deltas, exact McNemar,
tool/token/time, provenance). `traj.jsonl` is the Learning/Evolving-facing
trajectory and is GT-free; `result.json` is the eval-side ledger.

---

## 9. What lands in the trajectory

- Every structural decision is a **plan event** carrying `workflow_mode`, the
  chosen topology (nodes, edges, depths, per-node `tools`/model/prompt-override
  facts), caps, and — for `auto` — the proposal, verdicts, and outcome. Recorded
  *before* execution.
- Branch ids are code-minted and mode-specific: `main` (single), branch index
  (ensemble), `node-N` / `node-N~attempt` (custom + retry), `task-N` +
  `planner` / `planner-repair` / `fallback` (auto). A hostile node id can never
  become a path.
- Each node/branch records its exact resolved prompt and config **before** the
  model call, so a crashed node still leaves what it was asked.
- The config snapshot names the workflow mode whenever it is not
  `preset: single`, so an ensemble branch and a plain run are distinguishable;
  a `single` snapshot stays byte-identical to pre-#160 runs.
- Retry replays emit their own audit events; exhausted retries record
  `retries_exhausted`.

## 10. Caps & safety summary

| Bound | Value | Where |
|---|---|---|
| ensemble branches (`n` / `angles`) | ≤ 32 | `config.py` `_MAX_ENSEMBLE_N` |
| custom graph nodes | ≤ 32 | `MAX_CUSTOM_NODES` |
| custom graph depth | ≤ 8 | `MAX_CUSTOM_DEPTH` |
| retry iterations per verifier | ≤ 5 | `MAX_RETRY_ITERATIONS` |
| auto proposal nodes / depth | `workflow.max_agents` (≤32) / `max_depth` (≤8) | config, code-held |
| auto repair attempts | exactly 1, then fallback | `auto.py` |
| tool calls per episode | `tools.max_tool_calls` | Environment |
| tool execution time | `tools.timeout_s` | `ExecutionContext`, fail-closed |
| sandbox | isolated podman only | `ExecutionRuntime` |

Failure floor: an invalid/cyclic/over-cap plan is rejected with zero side
effects and one audit event; the worst case of every mode is a single vanilla
run, never a crash and never a runaway swarm.
